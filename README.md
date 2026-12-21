# NSSD

**NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation**

Train an ImageNet student on synthetic images and CutMix soft labels generated from those images. The main settings are `--logits-shift 1.0` and `--dkd-beta 0.1`.

![Method](assets/method.png)

## Quick start

Use Python 3.8 and CUDA-enabled PyTorch. The checked environment is PyTorch 2.0.1 and torchvision 0.15.2. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Datasets

The commands below use ImageNet-1K. Arrange both splits as ImageFolder directories. The official validation archive is a flat list of images and has to be sorted into class folders.

| Dataset | Link | Used for |
| --- | --- | --- |
| ImageNet-1K | [image-net.org download](https://www.image-net.org/download.php), [ILSVRC 2012](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) | Teacher pretraining, synthesis, and student validation |
| Tiny-ImageNet | [tiny-imagenet-200.zip](http://cs231n.stanford.edu/tiny-imagenet-200.zip) | Accepted by `--dataset tiny-imagenet` |
| ImageNette | [full-size archive](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz), [project page](https://github.com/fastai/imagenette) | Accepted by `--dataset imagenette` |
| CIFAR-100 | [CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html), [python archive](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) | Accepted by pretraining with `--dataset cifar100` |
| ImageNet-21K | [image-net.org download](https://www.image-net.org/download.php) | Accepted by pretraining with `--dataset imagenet-21k` |
| Synthetic ImageNet images | TBD | Student training and soft-label generation |

ImageNet-1K and ImageNet-21K require an ImageNet account. After download, the ImageNet-1K layout is:

```text
/path/to/imagenet/train/n01440764/*.JPEG
/path/to/imagenet/val/n01440764/*.JPEG
```

After the synthetic-image archive is available, extract it from the repository root:

```bash
mkdir -p recover/syn_data
tar -xzf nssd_syn_imagenet.tar.gz -C recover/syn_data
```

The extracted layout is:

```text
recover/syn_data/imagenet/2/
  sample_weights.txt
  new000/class000_id000.jpg
  ...
  new999/class999_id049.jpg
```

Soft labels are not included. Pretrain the teacher, generate the labels, and train the student:

```bash
bash run.sh -p -l -r /path/to/imagenet -u 0
```

`-r` is the ImageNet root, or its parent. `-u` is the GPU index. `-p` pretrains the ResNet-18 teacher for 100 epochs and keeps `model_49.pth`. `-l` writes 300 epochs of CutMix soft labels under `relabel/FKD_cutmix_fp16/imagenet/2/`. Training then runs for 300 epochs and reuses labels with `--reuse-repeat 5`. Change `--logits-shift` with `-S` and `--dkd-beta` with `-B`.

The same steps can be run separately. First pretrain the teacher:

```bash
cd pretrain
CUDA_VISIBLE_DEVICES=0 python pretrain.py \
  --dataset imagenet \
  --model resnet18 \
  --data-path /path/to/imagenet \
  --train-dir /path/to/imagenet/train \
  --val-dir /path/to/imagenet/val \
  --exp-name 2 \
  --opt sgd \
  --lr 0.025 \
  --wd 1e-4 \
  --batch-size 512 \
  --workers 16 \
  --lr-scheduler cosine \
  --epochs 100 \
  --augmix-severity 0 \
  --ra-magnitude 0 \
  --amp
cd ..
```

Then generate the soft labels:

```bash
cd relabel
CUDA_VISIBLE_DEVICES=0 python generate_soft_label.py \
  --dataset imagenet \
  --model resnet18 \
  --exp-name 2 \
  --ckpt-path ../pretrain/output/imagenet_resnet18/2/model_49.pth \
  --batch-size 100 \
  --epochs 300 \
  --workers 8 \
  --seed 42 \
  --fkd-seed 42 \
  --input-size 224 \
  --min-scale-crops 0.08 \
  --max-scale-crops 1 \
  --use-fp16 \
  --fkd-path ./FKD_cutmix_fp16 \
  --mode fkd_save \
  --mix-type cutmix \
  --data ../recover/syn_data/imagenet/2
cd ..
```

Then train the student:

```bash
cd train
CUDA_VISIBLE_DEVICES=0 python train_FKD.py \
  --dataset imagenet \
  --model resnet18 \
  --input-size 224 \
  --batch-size 100 \
  --epochs 300 \
  --workers 8 \
  --gradient-accumulation-steps 1 \
  --exp-name reproduce_E2_B01_T20_S1_K250 \
  --cos \
  --adamw-lr 0.001 \
  --adamw-weight-decay 0.01 \
  --temperature 20 \
  --train-dir ../recover/syn_data/imagenet/2 \
  --val-dir /path/to/imagenet/val \
  --fkd-path ../relabel/FKD_cutmix_fp16/imagenet/2 \
  --fkd_seed 42 \
  --seed 42 \
  --mix-type cutmix \
  --soft-label-mode reuse_head \
  --soft-label-epochs 300 \
  --reuse-phase-epochs 300 \
  --reuse-repeat 5 \
  --topk-k 250 \
  --topk-schedule-starts 0 100 200 \
  --topk-schedule-values 400 250 100 \
  --floor-value -25 \
  --head-alpha 1.0 \
  --head-beta 1.0 \
  --logits-shift 1.0 \
  --distill-mode dkd \
  --dkd-eta 2.0 \
  --dkd-beta 0.1 \
  --output-dir ./save/reproduce_E2_B01_T20_S1_K250 \
  --checkpoint-epochs 30 150 290
```

`--batch-size` must stay 100, matching the generated labels. Checkpoints are written to `train/save/reproduce_E2_B01_T20_S1_K250/`.

## Full pipeline

To also synthesize the images instead of downloading them:

```bash
bash run.sh -p -f -l -r /path/to/imagenet -u 0
```

The synthesis step downloads the torchvision MobileNetV2 weights on first use.
