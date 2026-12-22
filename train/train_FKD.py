"""Train a student on synthetic images with shifted-weight decoupled DKD.

Two coefficients define this recipe:
  alpha (--logits-shift): tail-logit shift used only for detached head/tail weights
  beta  (--dkd-beta):     weight of the tail uniform KL
"""
import os
import sys
import math
import time
import shutil
import argparse
import glob
import random
import pandas as pd
import numpy as np
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from torch.optim.lr_scheduler import LambdaLR

from utils import AverageMeter, accuracy, get_parameters
sys.path.append('..')
from relabel.utils_fkd import ImageFolder_FKD_MIX, ComposeWithCoords, RandomResizedCropWithCoords, RandomHorizontalFlipWithRes, mix_aug, load_weights_file

from torch.utils.data import Sampler
from utils import save_arguments
from models.factory import ModelFactory
from fkd_loader import install_fkd_fetcher, fkd_worker_init


class FKDSampler(Sampler):
    def __init__(self, epoch_orders):
        if not epoch_orders:
            raise ValueError("epoch_orders must not be empty.")
        self.epoch_orders = epoch_orders
        self.num_epochs = len(epoch_orders)
        self.num_samples = len(epoch_orders[0])
        self.current_epoch = 0

    def set_epoch(self, epoch):
        if epoch < 0 or epoch >= self.num_epochs:
            raise ValueError(f"Invalid FKD epoch index {epoch}.")
        self.current_epoch = epoch

    def __iter__(self):
        return iter(self.epoch_orders[self.current_epoch])

    def __len__(self):
        return self.num_samples


def _count_soft_label_epochs(fkd_root):
    if fkd_root is None:
        raise ValueError("--fkd-path must be provided to locate soft labels.")
    if not os.path.isdir(fkd_root):
        raise FileNotFoundError(f"FKD path '{fkd_root}' does not exist.")
    epoch_dirs = [d for d in os.listdir(fkd_root)
                  if d.startswith('epoch_') and os.path.isdir(os.path.join(fkd_root, d))]
    if not epoch_dirs:
        raise RuntimeError(f"No epoch_* folders found under {fkd_root}.")
    return len(epoch_dirs)


def _configure_soft_label_strategy(args):
    if args.soft_label_epochs is None:
        args.soft_label_epochs = _count_soft_label_epochs(args.fkd_path)

    if args.soft_label_mode == 'original':
        if args.soft_label_epochs < args.epochs:
            raise ValueError("In original mode, --soft-label-epochs must cover every training epoch.")
        args.reuse_phase_epochs = 0
        args.reuse_repeat = 1
        args.reuse_slot_count = args.epochs
        args.tail_start_idx = 0
        args.tail_epochs = args.epochs
        args.soft_label_required = args.epochs
        return

    # reuse_head mode
    if args.reuse_repeat < 1:
        raise ValueError("--reuse-repeat must be >= 1.")
    args.reuse_phase_epochs = max(0, min(args.reuse_phase_epochs, args.epochs))
    reuse_slot_count = math.ceil(args.reuse_phase_epochs / args.reuse_repeat) if args.reuse_phase_epochs > 0 else 0
    tail_epochs = max(args.epochs - args.reuse_phase_epochs, 0)
    required_slots = reuse_slot_count + tail_epochs
    if args.soft_label_epochs < required_slots:
        raise ValueError(
            f"Need at least {required_slots} soft-label epochs (have {args.soft_label_epochs}) for reuse_head mode."
        )
    args.reuse_slot_count = reuse_slot_count
    args.tail_epochs = tail_epochs
    args.tail_start_idx = reuse_slot_count
    args.soft_label_required = required_slots


def _resolve_soft_epoch(epoch, args):
    if args.soft_label_mode == 'original':
        return epoch
    if epoch < args.reuse_phase_epochs:
        if args.reuse_slot_count == 0:
            raise RuntimeError("Reuse phase configured with zero slots.")
        # 在复用阶段内按“选定的 soft-label 列表”循环遍历，保证先跑完所有 slot 再整体重复
        soft_epoch = epoch % args.reuse_slot_count
        return soft_epoch
    tail_epoch = epoch - args.reuse_phase_epochs
    return args.tail_start_idx + tail_epoch


def _configure_topk_schedule(args):
    schedule_starts = getattr(args, 'topk_schedule_starts', None)
    schedule_values = getattr(args, 'topk_schedule_values', None)

    if not schedule_starts and not schedule_values:
        args.topk_schedule_starts = [0]
        args.topk_schedule_values = [args.topk_k]
        return

    if not schedule_starts or not schedule_values:
        raise ValueError("Both --topk-schedule-starts and --topk-schedule-values must be provided together.")

    if len(schedule_starts) != len(schedule_values):
        raise ValueError("--topk-schedule-starts and --topk-schedule-values must have the same length.")

    if schedule_starts[0] != 0:
        raise ValueError("--topk-schedule-starts must start from epoch 0.")

    prev_start = -1
    normalized_starts = []
    normalized_values = []
    for start, value in zip(schedule_starts, schedule_values):
        if start < 0:
            raise ValueError("topk schedule start epochs must be >= 0.")
        if start <= prev_start:
            raise ValueError("--topk-schedule-starts must be strictly increasing.")
        if value <= 0:
            raise ValueError("topk schedule K values must be > 0.")
        normalized_starts.append(int(start))
        normalized_values.append(int(value))
        prev_start = start

    args.topk_schedule_starts = normalized_starts
    args.topk_schedule_values = normalized_values


def _resolve_topk_k(epoch, args):
    active_k = args.topk_schedule_values[0]
    for start, value in zip(args.topk_schedule_starts, args.topk_schedule_values):
        if epoch >= start:
            active_k = value
        else:
            break
    return active_k


def _candidate_vqae_presets(vqae_rate, dataset):
    if not vqae_rate:
        return []
    presets = [vqae_rate]
    if dataset == 'imagenet' and not vqae_rate.startswith('imagenet1k_'):
        presets.append(f'imagenet1k_{vqae_rate}')
    elif dataset == 'imagenet-21k' and not vqae_rate.startswith('imagenet21k_'):
        presets.append(f'imagenet21k_{vqae_rate}')
    seen = set()
    normalized = []
    for preset in presets:
        if preset not in seen:
            normalized.append(preset)
            seen.add(preset)
    return normalized


def _resolve_vqae_checkpoint(args):
    if args.vqae_checkpoint:
        if not os.path.isfile(args.vqae_checkpoint):
            raise FileNotFoundError(f"VQAE checkpoint '{args.vqae_checkpoint}' does not exist.")
        return args.vqae_checkpoint

    if not args.vqae_rate:
        raise ValueError("--vqae-rate must be provided when --distill-mode=vqae_kl.")

    if not os.path.isdir(args.vqae_root):
        raise FileNotFoundError(f"VQAE root '{args.vqae_root}' does not exist.")

    presets = _candidate_vqae_presets(args.vqae_rate, args.dataset)
    source_exp = os.path.basename(os.path.normpath(args.fkd_path))
    preferred_prefix = f"{args.dataset}_exp{source_exp}__"
    candidates = []
    for preset in presets:
        pattern = os.path.join(args.vqae_root, f"*__{preset}", "vqae_best.pt")
        for path in glob.glob(pattern):
            run_dir = os.path.basename(os.path.dirname(path))
            priority = 0 if run_dir.startswith(preferred_prefix) else 1
            candidates.append((priority, run_dir, path))

    if not candidates:
        raise FileNotFoundError(
            f"No VQAE checkpoint found under '{args.vqae_root}' for rate '{args.vqae_rate}'."
        )

    candidates.sort()
    best_priority = candidates[0][0]
    best = [item for item in candidates if item[0] == best_priority]
    unique_paths = sorted({item[2] for item in best})
    if len(unique_paths) > 1:
        raise RuntimeError(
            "Multiple VQAE checkpoints matched the requested rate. "
            f"Please pass --vqae-checkpoint explicitly. Matches: {unique_paths}"
        )
    return unique_paths[0]


def _load_vqae_model_if_needed(args):
    args.vqae_model = None
    args.vqae_checkpoint_path = None
    args.vqae_preset = None
    if args.distill_mode != 'vqae_kl':
        return

    from vqae.io import load_checkpoint as load_vqae_checkpoint
    checkpoint_path = _resolve_vqae_checkpoint(args)
    model, config, _ = load_vqae_checkpoint(checkpoint_path, map_location='cpu')
    if config.num_classes != args.num_classes:
        raise ValueError(
            f"VQAE checkpoint expects {config.num_classes} classes, but dataset '{args.dataset}' uses {args.num_classes}."
        )
    model = model.cuda()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    args.vqae_model = model
    args.vqae_checkpoint_path = checkpoint_path
    args.vqae_preset = getattr(config, 'preset_name', None)
    print(f"Loaded VQAE checkpoint: {checkpoint_path}")


@torch.no_grad()
def _vqae_reconstruct_teacher_probs(teacher_logits, temperature, args):
    teacher_probs = F.softmax(teacher_logits, dim=1)
    codes = args.vqae_model.compress(teacher_probs)
    reconstructed = args.vqae_model.decompress(codes)
    teacher_prob = reconstructed["reconstructed_probs"]
    if temperature != 1.0:
        teacher_prob = teacher_prob.clamp_min(args.vqae_model.config.epsilon).pow(1.0 / temperature)
        teacher_prob = teacher_prob / teacher_prob.sum(dim=1, keepdim=True)
    return teacher_prob

def get_args():
    parser = argparse.ArgumentParser("FKD Training on ImageNet-1K")
    parser.add_argument("--dataset", default="imagenet", type=str,
                        choices=["imagenet", "imagenet-21k", "tiny-imagenet", "imagenette"], help="dataset name")
    parser.add_argument('--batch-size', type=int,
                        default=1024, help='batch size')
    parser.add_argument('--input-size', default=224, type=int, metavar='S',
                        help='spatial size of input images')
    parser.add_argument('--gradient-accumulation-steps', type=int,
                        default=1, help='gradient accumulation steps for small gpu memory')
    parser.add_argument('--start-epoch', type=int,
                        default=0, help='start epoch')
    parser.add_argument('--epochs', type=int, default=300, help='total epoch')
    parser.add_argument('-j', '--workers', default=16, type=int,
                        help='number of data loading workers')

    parser.add_argument('--train-dir', type=str, default=None,
                        help='path to training dataset')
    parser.add_argument('--val-dir', type=str,
                        default='/path/to/imagenet/val', help='path to validation dataset')
    parser.add_argument('--output-dir', type=str,
                        default='./save/1024', help='path to output dir')
    parser.add_argument("--exp-name", default="99", type=str, help="name of the experiment")

    parser.add_argument('--cos', default=False,
                        action='store_true', help='cosine lr scheduler')
    parser.add_argument('--sgd', default=False,
                        action='store_true', help='sgd optimizer')
    parser.add_argument('-lr', '--learning-rate', type=float,
                        default=1.024, help='sgd init learning rate')  # checked
    parser.add_argument('--momentum', type=float,
                        default=0.875, help='sgd momentum')  # checked
    parser.add_argument('--weight-decay', type=float,
                        default=3e-5, help='sgd weight decay')  # checked
    parser.add_argument('--adamw-lr', type=float,
                        default=0.001, help='adamw learning rate')
    parser.add_argument('--adamw-weight-decay', type=float,
                        default=0.01, help='adamw weight decay')

    parser.add_argument('--model', type=str,
                        default='resnet18', help='student model name')

    parser.add_argument('--keep-topk', type=int, default=1000,
                        help='keep topk logits for kd loss')
    parser.add_argument('-T', '--temperature', type=float,
                        default=3.0, help='temperature for distillation loss')
    parser.add_argument('--fkd-path', type=str,
                        default=None, help='path to fkd label')
    parser.add_argument('--mix-type', default=None, type=str,
                        choices=['mixup', 'cutmix', None], help='mixup or cutmix or None')
    parser.add_argument('--fkd_seed', default=42, type=int,
                        help='seed for batch loading sampler')
    parser.add_argument('--seed', default=42, type=int,
                        help='global seed for student initialization and downstream training')
    parser.add_argument('--soft-label-mode', default='reuse_head', choices=['original', 'reuse_head'],
                        help='original uses 1:1 soft labels, reuse_head reuses early labels multiple epochs')
    parser.add_argument('--soft-label-epochs', type=int, default=None,
                        help='number of soft-label epochs available (auto-detected if omitted)')
    parser.add_argument('--reuse-phase-epochs', type=int, default=0,
                        help='number of initial training epochs that can reuse soft labels')
    parser.add_argument('--reuse-repeat', type=int, default=1,
                        help='how many training epochs share a single soft-label epoch during the reuse phase')
    parser.add_argument('--distill-mode', default='dkd', choices=['kl', 'vqae_kl', 'ours', 'dkd', 'slpq', 'fkd_ms', 'ours_dkd','fkd_mr', 'topk', 'topkv1'],
                        help='dkd is shifted-weight decoupled distillation; alpha is --logits-shift and beta is --dkd-beta')
    parser.add_argument('--topk-k', type=int, default=100,
                        help='number of teacher logits retained for head matching when distill-mode=topk')
    parser.add_argument('--vqae-rate', type=str, default=None,
                        help='VQAE compression preset or rate suffix, e.g. imagenet1k_10x or 10x')
    parser.add_argument('--vqae-root', type=str, default='../vqae_runs',
                        help='root directory that stores trained VQAE checkpoints')
    parser.add_argument('--vqae-checkpoint', type=str, default=None,
                        help='optional explicit VQAE checkpoint path; overrides --vqae-rate lookup')
    parser.add_argument('--topk-schedule-starts', type=int, nargs='+', default=None,
                        help='epoch start indices for staged top-k schedule, e.g. 0 100 200')
    parser.add_argument('--topk-schedule-values', type=int, nargs='+', default=None,
                        help='top-k values for each staged interval, e.g. 50 100 200')
    parser.add_argument('--floor-value', type=float, default=-25.0,
                        help='baseline logit used for non-topk entries when distill-mode=topk')
    parser.add_argument('--head-alpha', type=float, default=1.0,
                        help='weight of the head MSE term when distill-mode=topk')
    parser.add_argument('--head-beta', type=float, default=1.0,
                        help='weight of the global KL term when distill-mode=topk')
    parser.add_argument('--logits-shift', type=float, default=0.9,
                        help='alpha. Tail-logit shift ratio used only to form detached '
                             'head/tail weights in distill-mode=dkd. 0 keeps the recovered '
                             'masses; 1 pushes the tail fill down to the minimum teacher logit.')
    parser.add_argument('--dkd-eta', type=float, default=2.0,
                        help='weight of the head conditional KL in distill-mode=dkd')
    parser.add_argument('--dkd-beta', type=float, default=0.1,
                        help='beta. Weight of the tail uniform KL in distill-mode=dkd.')
    parser.add_argument('--checkpoint-epochs', type=int, nargs='+', default=[30, 150, 290],
                        help='completed epoch numbers at which checkpoints are saved (1-based)')

    args = parser.parse_args()

    args.mode = 'fkd_load'
    return args

def main():
    args = get_args()
    if not torch.cuda.is_available():
        raise Exception("need gpu to train!")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args.checkpoint_epochs = sorted(set(args.checkpoint_epochs))
    invalid_checkpoint_epochs = [
        value for value in args.checkpoint_epochs
        if value < 1 or value > args.epochs
    ]
    if invalid_checkpoint_epochs:
        raise ValueError(
            "--checkpoint-epochs must be within [1, --epochs]. "
            f"Invalid values: {invalid_checkpoint_epochs}"
        )


    assert os.path.exists(args.train_dir)
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    install_fkd_fetcher()

    _configure_soft_label_strategy(args)
    _configure_topk_schedule(args)
    script_name = os.path.basename(__file__)
    save_arguments(script_name, args)

    # Data loading
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    # load the weights of barycenters
    bary_weights_map = load_weights_file(args.train_dir, os.path.join(args.train_dir, 'sample_weights.txt'))

    train_dataset = ImageFolder_FKD_MIX(
        fkd_path=args.fkd_path,
        mode=args.mode,
        weights_map=bary_weights_map,
        args_epoch=args.soft_label_epochs,
        args_bs=args.batch_size,
        args_seed=args.fkd_seed,
        root=args.train_dir,
        transform=ComposeWithCoords(transforms=[
            RandomResizedCropWithCoords(size=args.input_size,
                                        scale=(0.08, 1),
                                        interpolation=InterpolationMode.BILINEAR),
            RandomHorizontalFlipWithRes(),
            transforms.ToTensor(),
            normalize,
        ]))

    train_sampler = FKDSampler(train_dataset.epoch_orders)

    # only main process, no worker process
    # train_loader = torch.utils.data.DataLoader(
    #     train_dataset, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
    #     num_workers=0, pin_memory=True,
    #     prefetch_factor=None)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, sampler=train_sampler,
        num_workers=args.workers, pin_memory=True,
        worker_init_fn=fkd_worker_init)

    # load validation data
    if args.input_size == 224:
        val_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(args.val_dir, transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ])),
            batch_size=int(args.batch_size/4), shuffle=False,
            num_workers=args.workers, pin_memory=True)
    else:
        val_loader = torch.utils.data.DataLoader(
            datasets.ImageFolder(args.val_dir, transforms.Compose([
                transforms.ToTensor(),
                normalize,
            ])),
            batch_size=int(args.batch_size / 4), shuffle=False,
            num_workers=args.workers, pin_memory=True)
    print('load data successfully')


    # load student model
    print("=> loading student model '{}'".format(args.model))

    num_class_map = {"imagenet": 1000, "imagenet-21k": 21841, "tiny-imagenet": 200, "imagenette": 10}
    assert args.dataset in num_class_map
    args.num_classes = num_class_map[args.dataset]
    _load_vqae_model_if_needed(args)

    # model = torchvision.models.__dict__[args.model](pretrained=False, num_classes=args.num_classes)
    # model = resnet18(args, num_classes=args.num_classes)
    model = ModelFactory.create(args.model, args, args.num_classes)
    if args.dataset == 'tiny-imagenet' and args.model.startswith("resnet"):
        model.conv1 = nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(2, 2), padding=(3, 3), bias=False)
        model.maxpool = nn.Identity()
    model = nn.DataParallel(model).cuda()
    model.train()

    if args.sgd:
        optimizer = torch.optim.SGD(get_parameters(model),
                                    lr=args.learning_rate,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(get_parameters(model),
                                      lr=args.adamw_lr,
                                      weight_decay=args.adamw_weight_decay)

    if args.cos == True:
        scheduler = LambdaLR(optimizer,
                             lambda step: 0.5 * (1. + math.cos(math.pi * step / args.epochs)) if step <= args.epochs else 0, last_epoch=-1)
    else:
        scheduler = LambdaLR(optimizer,
                             lambda step: (1.0-step/args.epochs) if step <= args.epochs else 0, last_epoch=-1)


    args.best_acc1=0
    args.optimizer = optimizer
    args.scheduler = scheduler
    args.train_loader = train_loader
    args.train_sampler = train_sampler
    args.val_loader = val_loader
    training_history = []
    log_file_path = os.path.join(args.output_dir, f"{args.exp_name}_{args.topk_k}_{args.reuse_repeat}history.csv")
    for epoch in range(args.start_epoch, args.epochs):
        epoch_start_time = time.time()  # --- 新增：记录开始时间 ---
        
        # 接收训练集的 loss 和 acc
        train_loss, train_acc = train(model, args, epoch)

        epoch_end_time = time.time()    # --- 新增：记录结束时间 ---
        epoch_duration = epoch_end_time - epoch_start_time
        #print(f"[*] Epoch [{epoch}] total time: {epoch_duration:.2f}s") # --- 新增：实时打印 ---

        # 按照你的需求，每10个epoch或者最后一个epoch做一次验证和记录
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            val_acc, val_loss, val_entropy = validate(model, args, epoch)
            
            epoch_stats = {
                'epoch': epoch,
                'train_loss': round(train_loss, 6),
                'train_acc': round(train_acc, 6),
                'val_loss': round(val_loss, 6),
                'val_acc': round(val_acc, 6),
                'val_entropy': round(val_entropy, 6),
                'epoch_duration': round(epoch_duration, 2) # --- 新增：存入 CSV ---
            }
            training_history.append(epoch_stats)
            
            # 实时保存到 CSV 文件中（使用 pandas 方便后续直接画图）
            df_history = pd.DataFrame(training_history)
            df_history.to_csv(log_file_path, index=False)
            #print(f"[*] Saved metrics to {log_file_path}")
            
        else:
            val_acc = 0

        scheduler.step()

        # remember best acc@1 and save checkpoint
        is_best = val_acc > args.best_acc1
        args.best_acc1 = max(val_acc, args.best_acc1)
        completed_epoch = epoch + 1
        if completed_epoch in args.checkpoint_epochs:
            checkpoint_path = save_epoch_checkpoint(
                {
                    'epoch': completed_epoch,
                    'model': model.module.state_dict(),
                    'best_acc1': args.best_acc1,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'seed': args.seed,
                    'fkd_seed': args.fkd_seed,
                    'topk_k': _resolve_topk_k(epoch, args),
                    'topk_schedule_starts': args.topk_schedule_starts,
                    'topk_schedule_values': args.topk_schedule_values,
                    'training_config': {
                        'dataset': args.dataset,
                        'model': args.model,
                        'epochs': args.epochs,
                        'batch_size': args.batch_size,
                        'temperature': args.temperature,
                        'distill_mode': args.distill_mode,
                        'dkd_eta': args.dkd_eta,
                        'dkd_beta': args.dkd_beta,
                        'logits_shift': args.logits_shift,
                        'head_mse_enabled': False if args.distill_mode == 'dkd' else None,
                        'soft_label_mode': args.soft_label_mode,
                        'soft_label_epochs': args.soft_label_epochs,
                        'reuse_phase_epochs': args.reuse_phase_epochs,
                        'reuse_repeat': args.reuse_repeat,
                        'fkd_path': os.path.abspath(args.fkd_path),
                        'optimizer': 'sgd' if args.sgd else 'adamw',
                        'learning_rate': args.learning_rate if args.sgd else args.adamw_lr,
                        'weight_decay': args.weight_decay if args.sgd else args.adamw_weight_decay,
                        'scheduler': 'cosine' if args.cos else 'linear',
                        'mix_type': args.mix_type,
                    },
                },
                output_dir=args.output_dir,
                completed_epoch=completed_epoch,
            )
            print(f"Saved checkpoint: {checkpoint_path}")

def adjust_bn_momentum(model, iters):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 1 / iters


def _topk_head_adaptive_loss(student_logits, teacher_logits, temperature, topk_k, alpha, beta, shift_ratio=0.0):
    """
    带 Shift 敏感度分析的解析重构 Loss
    功能：
    1. 正常计算 Loss 用于反向传播。
    2. 打印不同 shift_ratio 下，Teacher 保留类别(Top-K)的概率总和变化。
    """
    B, C = student_logits.shape
    k = max(1, min(topk_k, C))
    N_tail = C - k

    t_vals_raw, t_indices = torch.topk(teacher_logits, k=k, dim=1)
    student_head = torch.gather(student_logits, 1, t_indices)
    loss_mse = F.mse_loss(student_head, t_vals_raw, reduction='none').mean(dim=1)
    t_logits_scaled = teacher_logits / temperature
    t_vals_scaled = torch.gather(t_logits_scaled, 1, t_indices)
    
    # 学生 Logits (用于最后的 KL)
    student_log = F.log_softmax(student_logits / temperature, dim=1)

    # ==========================================
    # 2. 计算 Pre-Shift (基准 MaxEnt 解)
    # ==========================================
    # 计算 Teacher 原始的 Total LSE 和 Head LSE
    total_lse = torch.logsumexp(t_logits_scaled, dim=1, keepdim=True) # log Z_total
    head_lse = torch.logsumexp(t_vals_scaled, dim=1, keepdim=True)   # log Z_head
    diff = head_lse - total_lse # always <= 0
    sum_tail_prob = torch.clamp(1.0 - torch.exp(diff), min=1e-7)
    log_sum_tail_exp = torch.log(sum_tail_prob) + total_lse
    val_fill_scaled_pre = log_sum_tail_exp - math.log(N_tail) # 这是未偏移的 z_tail

    # ==========================================
    # [新增] 3. Shift 敏感度分析模块
    # ==========================================
    # 定义你要观察的 Ratio 列表
    analyze_ratios = [0.0, 0.1, 0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0]
    
    # 预计算 Gap (用于 Shift)
    t_min_scaled, _ = torch.min(t_logits_scaled, dim=1, keepdim=True)
    gap = val_fill_scaled_pre - t_min_scaled
    gap = torch.relu(gap) # 确保非负

    # 随机打印防止刷屏 (例如 1% 的概率打印，或者你可以手动控制)
    if torch.rand(1) < 0.1: 
        print(f"\n[Shift Analysis] Top-{k} Probability Mass (Teacher):")
        print(f"{'Ratio':<8} | {'Head Prob':<12} | {'Tail Prob':<12} | {'Delta Logit'}")
        print("-" * 50)
        
        with torch.no_grad():
            for r in analyze_ratios:
                # 计算当前 Ratio 下的 Tail Logit
                delta = r * gap
                current_tail_val = val_fill_scaled_pre - delta
                
                # 计算新的归一化因子 Z_new
                # Z_new = sum(exp(Head)) + N_tail * exp(Tail_new)
                # log(Z_new) = LogSumExp( log(sum(exp(Head))), log(N_tail) + Tail_new )
                
                # head_lse 已经是 (B, 1) 的 log(sum(exp(Head)))
                current_tail_part_lse = current_tail_val + math.log(N_tail)
                
                # 使用 logaddexp 在数值稳定下合并 Head 和 Tail
                new_total_lse = torch.logaddexp(head_lse, current_tail_part_lse)
                
                # 计算 Head 的新概率总和: P_head = exp(head_lse - new_total_lse)
                new_head_prob = torch.exp(head_lse - new_total_lse)
                
                avg_head = new_head_prob.mean().item()
                avg_tail = 1.0 - avg_head
                avg_delta = delta.mean().item()
                
                # 标记当前使用的 Ratio
                marker = " <--" if r == shift_ratio else ""
                print(f"{r:<8.1f} | {avg_head:<12.4f} | {avg_tail:<12.4f} | -{avg_delta:.2f}{marker}")
        print("-" * 50 + "\n")

    # ==========================================
    # 4. 计算实际用于反传的 Loss (基于参数传入的 shift_ratio)
    # ==========================================
    # 使用实际的 shift_ratio 计算最终的 tail value
    real_delta = shift_ratio * gap
    val_fill_scaled_final = val_fill_scaled_pre - real_delta
    
    # 构建最终 Teacher (用于 KL)
    # 这里必须完整构建 (B, C) 张量，因为 F.kl_div 需要完整分布
    teacher_recon_scaled = torch.ones_like(t_logits_scaled) * val_fill_scaled_final
    teacher_recon_scaled.scatter_(1, t_indices, t_vals_scaled)
    
    teacher_prob = F.softmax(teacher_recon_scaled, dim=1)
    
    # 计算 KL Loss
    loss_kl = F.kl_div(student_log, teacher_prob, reduction='none').sum(dim=1) * (temperature ** 2)

    return alpha * loss_mse + beta * loss_kl

def _exact_prob_recon_loss(student_logits, teacher_logits, temperature, topk_k, alpha, beta, 
                           shift_ratio=0.5, method='ours'):
    """
    通用稀疏蒸馏 Loss 函数，支持 Ours, FKD-MS, FKD-MR 三种模式。
    
    Args:
        method (str): 'ours' (默认), 'fkd_ms' (Marginal Smoothing), 'fkd_mr' (Marginal Re-Norm)
    """
    B, C = student_logits.shape
    k = max(1, min(topk_k, C))
    device = student_logits.device
    N_tail = C - k

    # ==========================
    # Part 1: Head MSE (所有方法都保留 Head MSE 以公平对比，或者你可以根据需要去掉)
    # FKD 原文没有 MSE，但为了更公平地对比 "重构策略" 的好坏，保留 MSE 是合理的。
    # ==========================
    t_vals_raw, t_indices = torch.topk(teacher_logits, k=k, dim=1)
    student_head = torch.gather(student_logits, 1, t_indices)
    loss_mse = F.mse_loss(student_head, t_vals_raw, reduction='none').mean(dim=1)
    t_logits_scaled = teacher_logits / temperature
    t_vals_scaled = torch.gather(t_logits_scaled, 1, t_indices)
    
    if method == 'slpq':
        # --- SLPQ / LPQLD: 教师端进行 Top-k 量化 ---
        # 对应论文 Eq. 8: 仅保留 Top-k 的概率，其余为 0
        teacher_prob_head = F.softmax(t_vals_scaled, dim=1)
        teacher_prob = torch.zeros_like(t_logits_scaled)
        teacher_prob.scatter_(1, t_indices, teacher_prob_head)
        teacher_prob = torch.clamp(teacher_prob, min=1e-10) # 稳定性

        # --- SLPQ: 内部网格搜索校准学生温度 ---
        # 论文核心：寻找最佳缩放系数 s，使得学生温度 hat_tau = temperature * s
        # 这里我们搜索缩放比例 s 从 0.1 到 1.0
        scales = torch.linspace(0.1, 1.0, 10).to(device) 
        best_loss_kl = torch.full((B,), float('inf')).to(device)
        best_s = torch.ones((B, 1)).to(device)

        # 为了性能，这里使用循环寻找每个样本的最佳缩放（若 Batch 大可优化为张量并行）
        for s in scales:
            curr_s_temp = temperature * s
            curr_student_log = F.log_softmax(student_logits / curr_s_temp, dim=1)
            # 计算当前缩放下的 KL 散度 (不带 temperature^2 修正的原始散度用于比较)
            curr_kl = F.kl_div(curr_student_log, teacher_prob, reduction='none').sum(dim=1)
            
            # 更新每个样本的最优缩放系数
            mask = curr_kl < best_loss_kl
            best_loss_kl[mask] = curr_kl[mask]
            best_s[mask] = s

        # 使用找到的最佳缩放系数重新计算最终的学生 Logits
        final_student_temp = temperature * best_s
        student_log = F.log_softmax(student_logits / final_student_temp, dim=1)
        # 最终 KL Loss 需要乘回对应的 (学生温度)^2
        loss_kl = best_loss_kl * (final_student_temp.squeeze() ** 2)
            
    elif method == 'ours':
        # --- Ours: Analytic Reconstruction + Tail Shift ---
        total_lse = torch.logsumexp(t_logits_scaled, dim=1, keepdim=True)
        head_lse = torch.logsumexp(t_vals_scaled, dim=1, keepdim=True)
        diff = head_lse - total_lse
        sum_tail_prob = torch.clamp(1.0 - torch.exp(diff), min=1e-7)
        log_sum_tail = torch.log(sum_tail_prob) + total_lse
        val_fill_scaled = log_sum_tail - math.log(N_tail) 

        if shift_ratio > 0.0:
            t_min_scaled, _ = torch.min(t_logits_scaled, dim=1, keepdim=True)
            gap = val_fill_scaled - t_min_scaled
            gap = torch.relu(gap)
            delta = shift_ratio * gap
            val_fill_scaled = val_fill_scaled - delta
            
        teacher_recon_scaled = torch.ones_like(t_logits_scaled) * val_fill_scaled
        teacher_recon_scaled.scatter_(1, t_indices, t_vals_scaled)
        
        # Softmax 生成最终概率
        teacher_prob = F.softmax(teacher_recon_scaled, dim=1)
        student_log = F.log_softmax(student_logits / temperature, dim=1)
        loss_kl = F.kl_div(student_log, teacher_prob, reduction='none').sum(dim=1) * (temperature ** 2)

    elif method == 'fkd_ms':
        # --- FKD Marginal Smoothing (MS) ---
        # 逻辑: 计算剩余概率 mass，然后平均分给尾部
        # 注意: FKD 通常是在 Prob 空间操作，但为了兼容 KL Loss，我们构建等效的 Logits
        
        # 1. 先计算真实的 Head Prob
        t_prob_full = F.softmax(t_logits_scaled, dim=1)
        t_prob_head = torch.gather(t_prob_full, 1, t_indices) # (B, K)
        
        # 2. 计算剩余概率 mass
        mass_tail = 1.0 - t_prob_head.sum(dim=1, keepdim=True) # (B, 1)
        mass_tail = torch.clamp(mass_tail, min=1e-7)
        
        # 3. 平均分给尾部
        prob_tail_uniform = mass_tail / N_tail # (B, 1)
        
        # 4. 构建完整的 Probability 分布
        teacher_prob = torch.ones_like(t_logits_scaled) * prob_tail_uniform
        teacher_prob.scatter_(1, t_indices, t_prob_head)
        student_log = F.log_softmax(student_logits / temperature, dim=1)
        loss_kl = F.kl_div(student_log, teacher_prob, reduction='none').sum(dim=1) * (temperature ** 2)        
        # FKD-MS 的特点：Head 概率保持原样，Tail 是均匀的
    elif method == 'ours_dkd':
        # --- Ours-DKD: Shifted KL with recovered head-vs-tail mass correction ---
        # Start from KL(p_shift || q), subtract the biased group-level KL from p_shift,
        # then add back the recovered group-level KL from p_recover.

        eps = 1e-8
        student_prob = F.softmax(student_logits / temperature, dim=1)
        student_log = F.log_softmax(student_logits / temperature, dim=1)

        if N_tail > 0:
            # 1. Build recovered distribution p_recover.
            total_lse = torch.logsumexp(t_logits_scaled, dim=1, keepdim=True)
            head_lse = torch.logsumexp(t_vals_scaled, dim=1, keepdim=True)

            diff = head_lse - total_lse
            sum_tail_prob = torch.clamp(1.0 - torch.exp(diff), min=1e-7)

            log_sum_tail = torch.log(sum_tail_prob) + total_lse
            val_fill_recover_scaled = log_sum_tail - math.log(N_tail)

            teacher_recover_scaled = torch.ones_like(t_logits_scaled) * val_fill_recover_scaled
            teacher_recover_scaled.scatter_(1, t_indices, t_vals_scaled)
            p_recover = F.softmax(teacher_recover_scaled, dim=1)

            # 2. Build shifted distribution p_shift.
            val_fill_shift_scaled = val_fill_recover_scaled

            if shift_ratio > 0.0:
                t_min_scaled, _ = torch.min(t_logits_scaled, dim=1, keepdim=True)
                gap = torch.relu(val_fill_recover_scaled - t_min_scaled)
                val_fill_shift_scaled = val_fill_recover_scaled - shift_ratio * gap

            teacher_shift_scaled = torch.ones_like(t_logits_scaled) * val_fill_shift_scaled
            teacher_shift_scaled.scatter_(1, t_indices, t_vals_scaled)
            p_shift = F.softmax(teacher_shift_scaled, dim=1)

        else:
            # Degenerate case: all classes are selected as head.
            p_recover = F.softmax(t_logits_scaled, dim=1)
            p_shift = p_recover

        p_recover = p_recover / p_recover.sum(dim=1, keepdim=True).clamp_min(eps)
        p_shift = p_shift / p_shift.sum(dim=1, keepdim=True).clamp_min(eps)

        # 3. Full shifted KL: KL(p_shift || q).
        loss_shift_kl = F.kl_div(
            student_log,
            p_shift,
            reduction='none'
        ).sum(dim=1)

        # 4. Build head/tail masks.
        head_mask = torch.zeros_like(p_shift, dtype=torch.bool)
        head_mask.scatter_(1, t_indices, True)
        tail_mask = ~head_mask

        head = head_mask.to(p_shift.dtype)
        tail = tail_mask.to(p_shift.dtype)

        # 5. Group masses under p_shift, p_recover, and student q.
        p_shift_head = (p_shift * head).sum(dim=1, keepdim=True).clamp_min(eps)
        p_shift_tail = (p_shift * tail).sum(dim=1, keepdim=True).clamp_min(eps)

        p_recover_head = (p_recover * head).sum(dim=1, keepdim=True).clamp_min(eps)
        p_recover_tail = (p_recover * tail).sum(dim=1, keepdim=True).clamp_min(eps)

        q_head = (student_prob * head).sum(dim=1, keepdim=True).clamp_min(eps)
        q_tail = (student_prob * tail).sum(dim=1, keepdim=True).clamp_min(eps)

        shift_mass = torch.cat([p_shift_head, p_shift_tail], dim=1)
        recover_mass = torch.cat([p_recover_head, p_recover_tail], dim=1)
        student_mass = torch.cat([q_head, q_tail], dim=1)

        # 6. Subtract shifted group-level KL and add recovered group-level KL.
        loss_shift_mass = (
            shift_mass *
            (torch.log(shift_mass) - torch.log(student_mass))
        ).sum(dim=1)

        loss_recover_mass = (
            recover_mass *
            (torch.log(recover_mass) - torch.log(student_mass))
        ).sum(dim=1)

        loss_kl = (
            loss_shift_kl
            - loss_shift_mass
            + loss_recover_mass
        ) * (temperature ** 2)
        
    elif method == 'fkd_mr':
        # --- FKD Marginal Re-Norm (MR) ---
        # 逻辑: 丢弃尾部，只对 Head 进行 Re-Normalize (Sum=1)
        
        # 1. 直接在 Head 上做 Softmax
        # 这等价于尾部 Logits = -inf
        t_prob_head_renorm = F.softmax(t_vals_scaled, dim=1) # (B, K)
        
        # 2. 构建完整分布 (尾部为 0)
        teacher_prob = torch.zeros_like(t_logits_scaled)
        teacher_prob.scatter_(1, t_indices, t_prob_head_renorm)
        
        # 加一个极小值防止 log(0) 报错 (虽然 KL 算 P*log(P/Q)，P=0 时该项为0，但为了安全)
        teacher_prob = torch.clamp(teacher_prob, min=1e-10)
        student_log = F.log_softmax(student_logits / temperature, dim=1)
        loss_kl = F.kl_div(student_log, teacher_prob, reduction='none').sum(dim=1) * (temperature ** 2)
    else:
        raise ValueError(f"Unknown method: {method}")

    return alpha * loss_mse + beta * loss_kl


def _dkd_prob_recon_loss(student_logits, teacher_logits, temperature, topk_k, eta,
                         beta, shift_ratio=0.5):
    """
    Shifted-weight decoupled DKD on reconstructed teacher distribution.

    Target / weight decoupling:
      - p_rec is used as the distillation target.
      - p_shift is only used to produce adaptive head/tail weights.

    L =
      KL([P_H^rec, P_R^rec] || [Q_H, Q_R])
      + eta  * W_H * KL(p_H^rec / P_H^rec || q_H / Q_H)
      + beta * W_R * KL(u_R || q_R / Q_R)

    where:
      P_H^rec = sum_{c in H} p_rec_c
      P_R^rec = sum_{c in R} p_rec_c

      Q_H = sum_{c in H} q_c
      Q_R = sum_{c in R} q_c

      W_H = stopgrad(sum_{c in H} p_shift_c)
      W_R = stopgrad(sum_{c in R} p_shift_c)

    Here p_rec is the reconstructed teacher distribution before tail shift,
    while p_shift is the shifted reconstructed distribution after applying
    the tail bias. Therefore, the shifted distribution only controls the
    learning strength of head/tail knowledge, instead of becoming the target.
    """

    eps = 1e-8
    _, C = student_logits.shape
    k = max(1, min(topk_k, C))
    n_tail = C - k

    # ------------------------------------------------------------
    # 1. Select head classes by teacher top-k.
    # ------------------------------------------------------------
    t_logits_scaled = teacher_logits / temperature
    _, t_indices = torch.topk(teacher_logits, k=k, dim=1)
    t_vals_scaled = torch.gather(t_logits_scaled, 1, t_indices)

    student_prob = F.softmax(student_logits / temperature, dim=1)

    # ------------------------------------------------------------
    # 2. Build reconstructed teacher distribution p_rec.
    #    p_rec is the real distillation target.
    # ------------------------------------------------------------
    if n_tail > 0:
        total_lse = torch.logsumexp(t_logits_scaled, dim=1, keepdim=True)
        head_lse = torch.logsumexp(t_vals_scaled, dim=1, keepdim=True)

        # tail mass under original teacher distribution
        diff = head_lse - total_lse
        sum_tail_prob = torch.clamp(1.0 - torch.exp(diff), min=1e-7)

        # equivalent logit value for uniformly reconstructed tail
        log_sum_tail = torch.log(sum_tail_prob) + total_lse
        val_fill_rec_scaled = log_sum_tail - math.log(n_tail)

        # reconstructed distribution before shift: p_rec
        teacher_rec_scaled = torch.ones_like(t_logits_scaled) * val_fill_rec_scaled
        teacher_rec_scaled.scatter_(1, t_indices, t_vals_scaled)
        p_rec = F.softmax(teacher_rec_scaled, dim=1)

        # --------------------------------------------------------
        # 3. Build shifted distribution p_shift.
        #    p_shift is only used to compute W_H and W_R.
        # --------------------------------------------------------
        val_fill_shift_scaled = val_fill_rec_scaled

        if shift_ratio > 0.0:
            t_min_scaled, _ = torch.min(t_logits_scaled, dim=1, keepdim=True)
            gap = torch.relu(val_fill_rec_scaled - t_min_scaled)
            val_fill_shift_scaled = val_fill_rec_scaled - shift_ratio * gap

        teacher_shift_scaled = torch.ones_like(t_logits_scaled) * val_fill_shift_scaled
        teacher_shift_scaled.scatter_(1, t_indices, t_vals_scaled)
        p_shift = F.softmax(teacher_shift_scaled, dim=1)

    else:
        # If all classes are selected as head, there is no tail.
        teacher_rec_scaled = torch.zeros_like(student_prob)
        teacher_rec_scaled.scatter_(1, t_indices, t_vals_scaled)

        p_rec = F.softmax(teacher_rec_scaled, dim=1)
        p_shift = p_rec

    # Numerical normalization, just in case.
    p_rec = p_rec / p_rec.sum(dim=1, keepdim=True).clamp_min(eps)
    p_shift = p_shift / p_shift.sum(dim=1, keepdim=True).clamp_min(eps)

    # ------------------------------------------------------------
    # 4. Build head/tail masks.
    # ------------------------------------------------------------
    head_mask = torch.zeros_like(p_rec, dtype=torch.bool)
    head_mask.scatter_(1, t_indices, True)
    tail_mask = ~head_mask

    head = head_mask.to(p_rec.dtype)
    tail = tail_mask.to(p_rec.dtype)

    # ------------------------------------------------------------
    # 5. Split p_rec and q into head/tail parts.
    # ------------------------------------------------------------
    teacher_head = p_rec * head
    teacher_tail = p_rec * tail

    student_head = student_prob * head
    student_tail = student_prob * tail

    p_head_mass = teacher_head.sum(dim=1, keepdim=True).clamp_min(eps)
    p_tail_mass = teacher_tail.sum(dim=1, keepdim=True).clamp_min(eps)

    q_head_mass = student_head.sum(dim=1, keepdim=True).clamp_min(eps)
    q_tail_mass = student_tail.sum(dim=1, keepdim=True).clamp_min(eps)

    # ------------------------------------------------------------
    # 6. Adaptive head/tail weights from shifted distribution.
    #    These weights are detached and do not serve as targets.
    # ------------------------------------------------------------
    w_head = (p_shift * head).sum(dim=1, keepdim=True).detach()
    w_tail = (p_shift * tail).sum(dim=1, keepdim=True).detach()

    # ------------------------------------------------------------
    # 7. Group-level KL:
    #    KL([P_H^rec, P_R^rec] || [Q_H, Q_R])
    # ------------------------------------------------------------
    teacher_mass = torch.cat([p_head_mass, p_tail_mass], dim=1).clamp_min(eps)
    student_mass = torch.cat([q_head_mass, q_tail_mass], dim=1).clamp_min(eps)

    loss_mass = (
        teacher_mass *
        (torch.log(teacher_mass) - torch.log(student_mass))
    ).sum(dim=1)

    # ------------------------------------------------------------
    # 8. Head internal KL:
    #    KL(p_H^rec / P_H^rec || q_H / Q_H)
    # ------------------------------------------------------------
    teacher_head_cond = teacher_head / p_head_mass
    student_head_cond = student_head / q_head_mass

    loss_head = (
        teacher_head_cond *
        (
            torch.log(teacher_head_cond.clamp_min(eps)) -
            torch.log(student_head_cond.clamp_min(eps))
        )
    ).sum(dim=1)

    # ------------------------------------------------------------
    # 9. Tail internal regularization:
    #    KL(u_R || q_R / Q_R)
    # ------------------------------------------------------------
    if n_tail > 0:
        student_tail_cond = student_tail / q_tail_mass

        tail_count = tail.sum(dim=1, keepdim=True).clamp_min(1.0)
        uniform_tail = tail / tail_count

        loss_tail = (
            uniform_tail *
            (
                torch.log(uniform_tail.clamp_min(eps)) -
                torch.log(student_tail_cond.clamp_min(eps))
            )
        ).sum(dim=1)
    else:
        loss_tail = torch.zeros_like(loss_mass)

    # ------------------------------------------------------------
    # 10. Final shifted-weight decoupled DKD loss.
    # ------------------------------------------------------------
    loss = (
        loss_mass
        + eta * w_head.squeeze(1) * loss_head
        + beta * w_tail.squeeze(1) * loss_tail
    )

    return loss * (temperature ** 2)


def _decode_fixed_topk_cache(packed_teacher, topk_k):
    """Decode the compact fixed-TopK teacher payload.

    Layout (all stored as fp16):
      [top-k raw logits, top-k indices,
       total_lse_hi, total_lse_lo, min_scaled_hi, min_scaled_lo]

    The high/low pairs preserve float32 recovery statistics while retaining
    the nominal 2K-value cache footprint. ImageNet-1K indices are represented
    exactly in fp16 because every integer in [0, 999] is exactly representable.
    """
    expected_width = 2 * topk_k + 4
    if packed_teacher.ndim != 2 or packed_teacher.size(1) != expected_width:
        raise ValueError(
            f"Expected fixed-TopK payload [B, {expected_width}], got "
            f"{tuple(packed_teacher.shape)}."
        )

    topk_values = packed_teacher[:, :topk_k].float()
    topk_indices_f = packed_teacher[:, topk_k:2 * topk_k].float()
    topk_indices = topk_indices_f.round().long()
    if not torch.equal(topk_indices_f, topk_indices.to(topk_indices_f.dtype)):
        raise ValueError("Fixed-TopK cache contains non-integral class indices.")

    stats = packed_teacher[:, 2 * topk_k:]
    total_lse = stats[:, 0:1].float() + stats[:, 1:2].float()
    min_scaled = stats[:, 2:3].float() + stats[:, 3:4].float()
    return topk_values, topk_indices, total_lse, min_scaled


def _dkd_prob_recon_loss_sparse(student_logits, packed_teacher, temperature,
                                topk_k, eta, beta, shift_ratio=0.5):
    """Grouped Re-KL from a fixed-TopK cache without dense teacher logits.

    This is algebraically the same objective as _dkd_prob_recon_loss. The
    recovered distribution remains the supervision target; the shifted
    distribution is used only for detached head/tail weights.
    """
    eps = 1e-8
    batch_size, num_classes = student_logits.shape
    k = max(1, min(topk_k, num_classes))
    if k != topk_k:
        raise ValueError("Sparse cache K must be smaller than the class count.")
    n_tail = num_classes - k
    if n_tail <= 0:
        raise ValueError("Sparse fixed-TopK cache requires K < num_classes.")

    topk_values, topk_indices, total_lse, min_scaled = \
        _decode_fixed_topk_cache(packed_teacher, k)
    if topk_indices.min().item() < 0 or topk_indices.max().item() >= num_classes:
        raise ValueError("Fixed-TopK cache contains an out-of-range class index.")

    topk_scaled = topk_values / temperature
    head_lse = torch.logsumexp(topk_scaled, dim=1, keepdim=True)
    p_head_mass = torch.exp(head_lse - total_lse).clamp(max=1.0 - 1e-7)
    p_tail_mass = (1.0 - p_head_mass).clamp_min(1e-7)

    # Recovered target: original Top-K probabilities plus a uniform tail.
    teacher_head_cond = F.softmax(topk_scaled, dim=1)

    # Shift is deliberately confined to the detached auxiliary weights.
    fill_rec_scaled = torch.log(p_tail_mass) + total_lse - math.log(n_tail)
    fill_shift_scaled = fill_rec_scaled
    if shift_ratio > 0.0:
        fill_shift_scaled = fill_rec_scaled - shift_ratio * torch.relu(
            fill_rec_scaled - min_scaled
        )
    shift_head_mass = torch.exp(head_lse)
    shift_tail_mass = n_tail * torch.exp(fill_shift_scaled)
    shift_total = (shift_head_mass + shift_tail_mass).clamp_min(eps)
    w_head = (shift_head_mass / shift_total).detach()
    w_tail = (shift_tail_mass / shift_total).detach()

    student_prob = F.softmax(student_logits / temperature, dim=1)
    student_head_values = torch.gather(student_prob, 1, topk_indices)
    q_head_mass = student_head_values.sum(dim=1, keepdim=True).clamp_min(eps)
    q_tail_mass = (1.0 - q_head_mass).clamp_min(eps)

    teacher_mass = torch.cat([p_head_mass, p_tail_mass], dim=1).clamp_min(eps)
    student_mass = torch.cat([q_head_mass, q_tail_mass], dim=1).clamp_min(eps)
    loss_mass = (
        teacher_mass * (torch.log(teacher_mass) - torch.log(student_mass))
    ).sum(dim=1)

    student_head_cond = student_head_values / q_head_mass
    loss_head = (
        teacher_head_cond * (
            torch.log(teacher_head_cond.clamp_min(eps))
            - torch.log(student_head_cond.clamp_min(eps))
        )
    ).sum(dim=1)

    # KL(u_R || q_R / Q_R), computed over the complement of Top-K.
    head_mask = torch.zeros(
        (batch_size, num_classes), dtype=torch.bool, device=student_logits.device
    )
    head_mask.scatter_(1, topk_indices, True)
    tail_mask = ~head_mask
    student_tail_cond = student_prob.masked_fill(head_mask, 0.0) / q_tail_mass
    uniform_log_prob = -math.log(n_tail)
    loss_tail = (
        (uniform_log_prob - torch.log(student_tail_cond.clamp_min(eps)))
        .masked_fill(~tail_mask, 0.0)
        .sum(dim=1) / n_tail
    )

    loss = (
        loss_mass
        + eta * w_head.squeeze(1) * loss_head
        + beta * w_tail.squeeze(1) * loss_tail
    )
    return loss * (temperature ** 2)

def get_heuristic_recon(teacher_logits, topk_k, floor_value):
    """
    对应 Loss 2: 启发式 Top-K 重构
    返回: 重构后的 Logits, 填充的 Fill Value
    """
    num_classes = teacher_logits.size(1)
    k = max(1, min(topk_k, num_classes))
    
    # 1. 取 Top-K
    t_vals, t_indices = torch.topk(teacher_logits, k=k, dim=1)
    
    # 2. 计算填充值 (Heuristic Fill Value)
    teacher_min_vals, _ = torch.min(t_vals, dim=1, keepdim=True)
    fill_values = 0.5 * teacher_min_vals + 0.5 * floor_value # (B, 1)
    
    # 3. 重构
    teacher_recon = torch.ones_like(teacher_logits) * fill_values
    teacher_recon.scatter_(1, t_indices, t_vals)
    
    return teacher_recon, fill_values

def get_exact_recon_at_temperature(teacher_logits, topk_k, temperature):
    """
    修正版：针对特定 Temperature 进行精确重构。
    保证 Softmax(recon / T) 的概率分布在 Top-K 部分与 Softmax(teacher / T) 完全一致。
    """
    B, C = teacher_logits.shape
    k = max(1, min(topk_k, C))
    N_tail = C - k

    # 1. 关键步骤：直接在 Temperature 空间进行计算
    # 所有的计算都基于 scaled_logits
    scaled_logits = teacher_logits / temperature
    
    # 2. 取 Top-K (索引不变，因为除以正数不改变大小关系)
    # s_ 代表 scaled (经过温度缩放的)
    s_vals, t_indices = torch.topk(scaled_logits, k=k, dim=1)
    
    # 3. 计算在当前温度下的 Total Sum Exp (配分函数 Z)
    # 使用 LogSumExp 技巧避免溢出，计算 log(Sum(e^zi))
    # total_log_sum_exp shape: (B, 1)
    total_log_sum_exp = torch.logsumexp(scaled_logits, dim=1, keepdim=True)
    
    # 4. 计算 Top-K 部分的 Sum Exp
    # 同样使用 LogSumExp 技巧: log(Sum(e^head))
    head_log_sum_exp = torch.logsumexp(s_vals, dim=1, keepdim=True)
    
    # 5. 计算 Tail 部分的目标 Sum Exp
    # 我们需要 Sum_Tail = Sum_Total - Sum_Head
    # 在 log 域计算：log(Sum_Tail) = log(exp(total) - exp(head))
    # 这一步需要转回线性域做减法，因为 log 域无法做减法
    # 为了数值稳定性，我们提取公因子 max_val
    max_val = total_log_sum_exp
    sum_tail = torch.exp(total_log_sum_exp - max_val) - torch.exp(head_log_sum_exp - max_val)
    sum_tail = torch.clamp(sum_tail, min=1e-7) # 避免负数或0
    
    # Log(Sum_Tail) = log(sum_tail) + max_val
    log_sum_tail = torch.log(sum_tail) + max_val
    
    # 6. 求解 z_tail (scaled)
    # N_tail * e^{z_tail} = Sum_Tail
    # log(N_tail) + z_tail = log(Sum_Tail)
    # z_tail = log(Sum_Tail) - log(N_tail)
    s_z_tail = log_sum_tail - math.log(N_tail)
    
    # 7. 还原回 Logits 空间 (乘回 T)
    # 因为我们在 loss 里会再次除以 T，所以这里要乘回去
    final_z_tail = s_z_tail * temperature
    
    # 8. 构造重构矩阵
    teacher_recon = torch.ones_like(teacher_logits) * final_z_tail
    teacher_recon.scatter_(1, t_indices, teacher_logits.gather(1, t_indices)) # 填回原始的 Top-K Logits
    
    return teacher_recon, final_z_tail

def save_comparison_snapshot(teacher_logits, recon_heuristic, recon_exact, 
                             fill_val_heuristic, fill_val_exact, 
                             temperature, epoch, batch_idx, save_dir='debug_logs'):
    """
    保存一个样本的详细对比数据到 CSV
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 只取 Batch 中的第一个样本进行分析
    idx = 0 
    
    # 1. 计算 Softmax (带 Temperature) -> 这是学生真正看到的分布
    # 如果你想看原始概率，把 temperature 设为 1.0 即可
    T = temperature
    prob_orig = F.softmax(teacher_logits[idx] / T, dim=0).detach().cpu().numpy()
    prob_heu = F.softmax(recon_heuristic[idx] / T, dim=0).detach().cpu().numpy()
    prob_exact = F.softmax(recon_exact[idx] / T, dim=0).detach().cpu().numpy()
    
    logit_orig = teacher_logits[idx].detach().cpu().numpy()
    logit_heu = recon_heuristic[idx].detach().cpu().numpy()
    logit_exact = recon_exact[idx].detach().cpu().numpy()
    
    # 2. 获取填充值 (Logit层面)
    val_fill_heu = fill_val_heuristic[idx].item()
    val_fill_exact = fill_val_exact[idx].item()
    
    # 3. 创建 DataFrame
    classes = range(len(prob_orig))
    df = pd.DataFrame({
        'Class_ID': classes,
        'Logit_Original': logit_orig,
        'Prob_Original': prob_orig,
        'Logit_Heuristic': logit_heu,
        'Prob_Heuristic': prob_heu,
        'Logit_Exact': logit_exact,
        'Prob_Exact': prob_exact
    })
    
    # 4. 按原始概率从大到小排序
    df = df.sort_values(by='Prob_Original', ascending=False).reset_index(drop=True)
    
    # 5. 添加 Meta 信息 (填充值)
    # 将填充值作为两列添加到头部，方便查看，后续行重复即可
    df['Fill_Value_Heuristic'] = val_fill_heu
    df['Fill_Value_Exact'] = val_fill_exact
    
    # 6. 保存
    filename = f"{save_dir}/epoch_{epoch}_batch_{batch_idx}_sample_0.csv"
    df.to_csv(filename, index=True)
    print(f"[*] Comparison snapshot saved to {filename}")
    print(f"    Heuristic Fill Logit: {val_fill_heu:.4f}")
    print(f"    Exact Fill Logit:     {val_fill_exact:.4f}")
def train(model, args, epoch=None):
    objs = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    optimizer = args.optimizer
    scheduler = args.scheduler
    loss_function_kl = nn.KLDivLoss(reduction='none')

    model.train()
    t1 = time.time() 
    soft_epoch = _resolve_soft_epoch(epoch, args)
    args.train_loader.dataset.set_epoch(soft_epoch)
    args.train_sampler.set_epoch(soft_epoch)
    if epoch == 0 or epoch == args.reuse_phase_epochs or epoch == args.epochs - 1:
        print(f"Using soft-label epoch {soft_epoch} for training epoch {epoch} (mode={args.soft_label_mode}).")
    
    temperature = args.temperature
    distill_mode = getattr(args, 'distill_mode', 'topk')
    current_topk_k = _resolve_topk_k(epoch, args)
    if distill_mode != 'vqae_kl' and (
        epoch == 0 or epoch == args.reuse_phase_epochs or epoch == args.epochs - 1 or (
            epoch > 0 and epoch in args.topk_schedule_starts
        )
    ):
        print(f"Using top-k K={current_topk_k} for training epoch {epoch}.")
    if distill_mode == 'vqae_kl' and (epoch == 0 or epoch == args.reuse_phase_epochs or epoch == args.epochs - 1):
        print(f"Using VQAE teacher reconstruction from {args.vqae_checkpoint_path} for training epoch {epoch}.")
    for batch_idx, batch_data in enumerate(args.train_loader):
        images, target, flip_status, coords_status, _ = batch_data[0]
        mix_index, mix_lam, mix_bbox, soft_label, weights = batch_data[1:]

        images = images.cuda()
        target = target.cuda()
        soft_label = soft_label.cuda().float() # 教师的原始 Logits
        weights = weights.cuda()
        images, _, _, _ = mix_aug(images, args, mix_index, mix_lam, mix_bbox)

        optimizer.zero_grad()
        #with torch.no_grad():
        #    # 1. 启发式重构 (Loss 2)
        #    recon_heuristic, fill_val_heu = get_heuristic_recon(soft_label, getattr(args, 'topk_k', 250), getattr(args, 'floor_value', -30.0))
        #    # 2. Exact重构 (Loss 3)
        #    recon_exact, fill_val_exact = get_exact_recon_at_temperature(soft_label, getattr(args, 'topk_k', 250), temperature)
        #    
        #    # --- [保存逻辑] 比如每个 Epoch 的第 0 个 Batch 保存一次 ---
        #    if batch_idx == 0: 
        #        save_comparison_snapshot(
        #            teacher_logits=soft_label,
        #            recon_heuristic=recon_heuristic,
        #            recon_exact=recon_exact,
        #            fill_val_heuristic=fill_val_heu,
        #            fill_val_exact=fill_val_exact,
        #            temperature=temperature,
        #            epoch=epoch,
        #            batch_idx=batch_idx
        #        )
        small_bs = args.batch_size // args.gradient_accumulation_steps
        if batch_idx == len(args.train_loader) - 1:
            accum_step = math.ceil(images.shape[0] / small_bs)
        else:
            accum_step = args.gradient_accumulation_steps

        for accum_id in range(accum_step):
            idx_start = accum_id * small_bs
            idx_end = (accum_id + 1) * small_bs

            partial_images = images[idx_start: idx_end]
            partial_target = target[idx_start: idx_end]
            partial_logits_t = soft_label[idx_start: idx_end] # 教师 Logits
            partial_weights = weights[idx_start: idx_end]
            logits_s = model(partial_images) # 学生 Logits
            prec1, prec5 = accuracy(logits_s, partial_target, topk=(1, 5))
            if distill_mode == 'vqae_kl':
                teacher_prob = _vqae_reconstruct_teacher_probs(partial_logits_t, temperature, args)
                student_log = F.log_softmax(logits_s / temperature, dim=1)
                loss = F.kl_div(student_log, teacher_prob, reduction='none').sum(dim=1)
                loss = loss * (temperature ** 2)
            elif distill_mode == 'kl':
                student_log = F.log_softmax(logits_s / temperature, dim=1)
                teacher_prob = F.softmax(partial_logits_t / temperature, dim=1)
                #loss = F.kl_div(student_log, teacher_prob, reduction='none').sum(dim=1)
                #max_probs, max_indices = torch.max(teacher_prob, dim=1)
#
                ## 3. 打印查看
                #print(f"Max probs per sample: {max_probs}")
                #print(f"Average confidence: {max_probs.mean().item()}") # 查看平均置信度
                loss = F.mse_loss(logits_s, partial_logits_t, reduction='none').mean(dim=1)
                loss = loss * (temperature ** 2)
            elif distill_mode in ['ours', 'fkd_ms', 'fkd_mr', 'slpq', 'ours_dkd']:
                loss = _exact_prob_recon_loss(
                    student_logits=logits_s,
                    teacher_logits=partial_logits_t,  # 传入完整的 Teacher Logits
                    temperature=temperature,
                    topk_k=current_topk_k,
                    alpha=getattr(args, 'head_alpha', 1.0),
                    beta=getattr(args, 'head_beta', 1.0),
                    shift_ratio=getattr(args, 'logits_shift', 0.9),  # <--- 传入这个值
                    method=distill_mode
                )
            elif distill_mode == 'dkd':
                sparse_width = 2 * current_topk_k + 4
                if partial_logits_t.ndim == 2 and partial_logits_t.size(1) == sparse_width:
                    loss = _dkd_prob_recon_loss_sparse(
                        student_logits=logits_s,
                        packed_teacher=partial_logits_t,
                        temperature=temperature,
                        topk_k=current_topk_k,
                        eta=getattr(args, 'dkd_eta', 2.0),
                        beta=getattr(args, 'dkd_beta', 0.1),
                        shift_ratio=getattr(args, 'logits_shift', 0.9)
                    )
                else:
                    loss = _dkd_prob_recon_loss(
                        student_logits=logits_s,
                        teacher_logits=partial_logits_t,
                        temperature=temperature,
                        topk_k=current_topk_k,
                        eta=getattr(args, 'dkd_eta', 2.0),
                        beta=getattr(args, 'dkd_beta', 0.1),
                        shift_ratio=getattr(args, 'logits_shift', 0.9)
                    )
            else:
                loss = _topk_head_adaptive_loss(
                    logits_s,
                    partial_logits_t,
                    temperature,
                    current_topk_k,
                    getattr(args, 'head_alpha', 1.0),
                    getattr(args, 'head_beta', 1.0),
                    getattr(args, 'logits_shift', 0.9)
                )
            partial_weights = partial_weights / torch.mean(partial_weights)
            loss = (loss * partial_weights).mean()

            loss = loss / args.gradient_accumulation_steps
            loss.backward()

            n = partial_images.size(0)
            objs.update(loss.item() * args.gradient_accumulation_steps, n)
            top1.update(prec1.item(), n)
            top5.update(prec5.item(), n)

        optimizer.step()



        # output = model(images)
        # prec1, prec5 = accuracy(output, target, topk=(1, 5))
        # output = F.log_softmax(output/args.temperature, dim=1)
        # soft_label = F.softmax(soft_label/args.temperature, dim=1)

        # loss = loss_function_kl(output, soft_label)
        # # loss = loss * args.temperature * args.temperature

        # n = images.size(0)
        # objs.update(loss.item(), n)
        # top1.update(prec1.item(), n)
        # top5.update(prec5.item(), n)

        # if batch_idx == 0:
        #     optimizer.zero_grad()

        # # do not support accumulate gradient, batch_size is fixed to 1024
        # assert args.gradient_accumulation_steps == 1
        # if args.gradient_accumulation_steps > 1:
        #     loss = loss / args.gradient_accumulation_steps

        # loss.backward()

        # if (batch_idx + 1) % args.gradient_accumulation_steps == 0 or batch_idx == len(args.train_loader) - 1:
        #     optimizer.step()
        #     optimizer.zero_grad()

    printInfo = 'TRAIN Iter {}: lr = {:.6f},\tloss = {:.6f},\t'.format(epoch, scheduler.get_last_lr()[0], objs.avg) + \
                'Top-1 acc = {:.6f},\t'.format(top1.avg) + \
                'Top-5 acc = {:.6f},\t'.format(top5.avg) + \
                'train_time = {:.2f}s'.format((time.time() - t1)) # 修改了格式化

    # 将原来的 if epoch % 10 == 0: 移除，或者改为每个 epoch 都打印
    print(printInfo)
    #if epoch % 10 == 0:
    #    print(printInfo)
    t1 = time.time()
    return objs.avg, top1.avg

def validate(model, args, epoch=None):
    objs = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    entropy_meter = AverageMeter() # 新增：用于记录平均熵
    loss_function = nn.CrossEntropyLoss()

    model.eval()
    t1  = time.time()
    with torch.no_grad():
        for data, target in args.val_loader:
            target = target.type(torch.LongTensor)
            data, target = data.cuda(), target.cuda()

            output = model(data)
            loss = loss_function(output, target)
            
            # --- 新增：计算输出概率的熵 ---
            probs = F.softmax(output, dim=1)
            log_probs = F.log_softmax(output, dim=1)
            # 计算熵 H(p) = - sum(p * log(p))
            entropy = -(probs * log_probs).sum(dim=1).mean()
            
            prec1, prec5 = accuracy(output, target, topk=(1, 5))
            n = data.size(0)
            
            objs.update(loss.item(), n)
            top1.update(prec1.item(), n)
            top5.update(prec5.item(), n)
            entropy_meter.update(entropy.item(), n) # 更新熵

    logInfo = 'TEST Iter {}: loss = {:.6f},\t'.format(epoch, objs.avg) + \
              'Top-1 acc = {:.6f},\t'.format(top1.avg) + \
              'Top-5 acc = {:.6f},\t'.format(top5.avg) + \
              'Mean Entropy = {:.6f},\t'.format(entropy_meter.avg)
    print(logInfo)

    # 返回验证集的准确率、Loss和熵，方便主函数记录
    return top1.avg, objs.avg, entropy_meter.avg

def save_checkpoint(state, is_best, output_dir=None,epoch=None):
    if epoch is None:
        path = output_dir + '/' + 'checkpoint.pth.tar'
    else:
        path = output_dir + f'/checkpoint_{epoch}.pth.tar'
    torch.save(state, path)

    if is_best:
        path_best = output_dir + '/' + 'model_best.pth.tar'
        shutil.copyfile(path, path_best)


def save_epoch_checkpoint(state, output_dir, completed_epoch):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'checkpoint_epoch_{completed_epoch}.pth')
    torch.save(state, path)
    return path



if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method('spawn')
    main()

