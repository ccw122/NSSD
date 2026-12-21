# NSSD

**NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation**

Train an ImageNet student on synthetic images and CutMix soft labels generated from those images. The main settings are `--logits-shift 1.0` and `--dkd-beta 0.1`.

![Method](assets/method.png)

## Experiment environment

Use Python 3.8 and CUDA-enabled PyTorch. The checked environment is PyTorch 2.0.1 and torchvision 0.15.2. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Datasets

The commands below use ImageNet-1K. Arrange both splits as ImageFolder directories. The official validation archive is a flat list of images and has to be sorted into class folders.

| Dataset | Link |
| --- | --- |
| ImageNet-1K | [image-net.org download](https://www.image-net.org/download.php), [ILSVRC 2012](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) |
| Tiny-ImageNet | [tiny-imagenet-200.zip](http://cs231n.stanford.edu/tiny-imagenet-200.zip) |

ImageNet-1K requires an ImageNet account. After download, the ImageNet-1K layout is:

```text
/path/to/imagenet/train/n01440764/*.JPEG
/path/to/imagenet/val/n01440764/*.JPEG
```

Soft labels are not included. Download the synthetic images in [Quick start](#quick-start), then pretrain, relabel, and train. `-r` is the ImageNet root, or its parent. `-u` is the GPU index.

## Pretrain

Pretrain the ResNet-18 teacher for 100 epochs. The later stages use `pretrain/output/imagenet_resnet18/2/model_49.pth`.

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

The same step can be started with `bash run.sh -p -r /path/to/imagenet -u 0`. Training still runs afterward, so the synthetic images and soft labels must already exist for that command.

## Synthesize

Synthesize 50 images per class. Skip this section if the released archive is already extracted to `recover/syn_data/imagenet/2/`.

```bash
cd recover
CUDA_VISIBLE_DEVICES=0 python data_synthesis_new.py \
  --dataset imagenet \
  --model resnet18 \
  --ckpt-path ../pretrain/output/imagenet_resnet18/2/model_49.pth \
  --real-data-path /path/to/imagenet \
  --syn-data-path ./syn_data \
  --exp-name 2 \
  --wb true \
  --ipc 50 \
  --batch-size 100 \
  --lr 0.25 \
  --iteration 2000 \
  --l2-scale 0 \
  --tv-l2 0 \
  --r-bn 0.01 \
  --verifier \
  --store-best-images \
  --cda false \
  --per-class-bn true \
  --weight-wb false \
  --r-wb 1
cd ..
```

The first run downloads the torchvision MobileNetV2 weights.

## Relabel

Generate 300 epochs of CutMix soft labels under `relabel/FKD_cutmix_fp16/imagenet/2/`.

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

## Train

Train the student for 300 epochs. Training reuses the generated labels with `--reuse-repeat 5`. `--batch-size` must stay 100, matching the generated labels. Checkpoints are written to `train/save/reproduce_E2_B01_T20_S1_K250/`.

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

Change `--logits-shift` with `-S` and `--dkd-beta` with `-B` when using `run.sh`.

## Quick start

Synthetic ImageNet images: [Hugging Face dataset](https://huggingface.co/datasets/chenweicui/NSSD)

Download the archive and extract it from the repository root:

```bash
wget -O nssd_syn_imagenet.tar.gz https://huggingface.co/datasets/chenweicui/NSSD/resolve/main/nssd_syn_imagenet.tar.gz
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

After the synthetic images are in place, pretrain the teacher, generate the labels, and train the student:

```bash
bash run.sh -p -l -r /path/to/imagenet -u 0
```

Run the full pipeline, including image synthesis:

```bash
bash run.sh -p -f -l -r /path/to/imagenet -u 0
```
