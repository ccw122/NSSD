# NSSD

**NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation**

Train an ImageNet student on synthetic images and cached CutMix soft labels. The main settings are `--logits-shift 1.0` and `--dkd-beta 0.1`.

![Method](assets/method.png)

## Quick start

Use Python 3.8 and CUDA-enabled PyTorch. The checked environment is PyTorch 2.0.1 and torchvision 0.15.2. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

Prepare the ImageNet-1K validation set as an ImageFolder:

```text
/path/to/imagenet/val/n01440764/*.JPEG
```

Download link for the synthetic images and soft labels: TBD

After downloading, extract both archives from the repository root:

```bash
mkdir -p recover/syn_data relabel/FKD_cutmix_fp16
tar -xzf nssd_syn_imagenet.tar.gz -C recover/syn_data
tar -xzf nssd_fkd_imagenet.tar.gz -C relabel/FKD_cutmix_fp16
```

The extracted layout is:

```text
recover/syn_data/imagenet/2/
  sample_weights.txt
  new000/class000_id000.jpg
  ...
  new999/class999_id049.jpg

relabel/FKD_cutmix_fp16/imagenet/2/
  epoch_0/batch_0.tar ... batch_499.tar
  ...
  epoch_59/
```

The label archive contains `epoch_0` through `epoch_59`. Training runs for 300 epochs and reuses each label file 5 times, so `--soft-label-epochs` is 60. `--batch-size` must stay 100.

Train the student:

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
  --soft-label-epochs 60 \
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

The same student training can be started from the repository root:

```bash
bash run.sh -r /path/to/imagenet -u 0
```

`-r` is the ImageNet root, or its parent. Student-only training uses `val/`. `-u` is the GPU index. Change `--logits-shift` with `-S` and `--dkd-beta` with `-B`.

Checkpoints are written to `train/save/reproduce_E2_B01_T20_S1_K250/`.

## Full pipeline

To pretrain the teacher, synthesize images, cache soft labels, and train the student, provide an ImageNet root with both `train/` and `val/`:

```bash
bash run.sh -p -f -l -r /path/to/imagenet -u 0
```

The synthesis step downloads the torchvision MobileNetV2 weights on first use.
