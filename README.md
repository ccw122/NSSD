# NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation

![方法图](assets/method.png)

在合成图和缓存的 CutMix soft label 上训练 ImageNet 学生模型。主超参是 `--logits-shift 1.0` 和 `--dkd-beta 0.1`。

## 安装

```bash
pip install -r requirements.txt
```

当前验证过的环境是 Python 3.8、PyTorch 2.0.1、torchvision 0.15.2。

## 数据

ImageNet-1K 验证集需要自己准备，目录为 ImageFolder：

```text
/path/to/imagenet/val/n01440764/*.JPEG
```

合成图和 soft label 的下载链接：待补充

下载后在仓库根目录解压：

```bash
mkdir -p recover/syn_data relabel/FKD_cutmix_fp16
tar -xzf nssd_syn_imagenet.tar.gz -C recover/syn_data
tar -xzf nssd_fkd_imagenet.tar.gz -C relabel/FKD_cutmix_fp16
```

解压后的目录：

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

标签包里是 `epoch_0` 到 `epoch_59`。训练 300 个 epoch，每份标签重复使用 5 次，所以 `--soft-label-epochs` 用 60。`--batch-size` 必须是 100。

如果要从真实 ImageNet 重新做合成图和标签，准备同时包含 `train/` 和 `val/` 的 ImageNet 根目录，然后运行下面的完整流程。

## 运行

下载并解压数据后，只训练学生模型：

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

也可以在仓库根目录运行：

```bash
bash run.sh -r /path/to/imagenet -u 0
```

`-r` 指向 ImageNet 根目录，或它的上一级。只训练学生时，这里用到的是 `val/`。`-u` 是 GPU 编号。改 `--logits-shift` 用 `-S`，改 `--dkd-beta` 用 `-B`。

从预训练、合成、打标签到学生训练，一次跑完：

```bash
bash run.sh -p -f -l -r /path/to/imagenet -u 0
```

完整流程需要 ImageNet 的 `train/` 和 `val/`。合成阶段第一次运行会下载 torchvision 的 MobileNetV2 权重。

训练结果写在 `train/save/reproduce_E2_B01_T20_S1_K250/`。
