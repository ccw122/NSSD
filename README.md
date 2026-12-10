# NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation

在合成图上训练 ImageNet 学生模型。教师信号来自预先缓存的 CutMix soft label。蒸馏目标始终是**重构后的教师分布**；α 和 β 只决定头部、尾部各自学多强。

`run.sh` 把四步串在一起：在真实 ImageNet 上预训练教师、按类合成图像、缓存 CutMix soft label、再按下面的 α / β 训练学生。ImageNet 需要自己准备，脚本不负责下载。

## 两个主超参

| 符号 | 命令行 | 本配方 | 作用 |
| --- | --- | --- | --- |
| **α** | `--logits-shift` | **1.0** | 尾部 logit 向下偏移的比例。只用来计算 detach 之后的头/尾权重，不改蒸馏目标 |
| **β** | `--dkd-beta` | **0.1** | 尾部均匀分布 KL 的系数 |

头部条件 KL 的系数是 `--dkd-eta`，本配方固定为 **2.0**。`--head-alpha` 和 `--head-beta` 属于其它 `distill-mode`，`dkd` 模式不读取它们。

α 和 β 作用在损失的不同位置：

```text
L = T^2 * (
      KL([P_H, P_R] || [Q_H, Q_R])
    + eta * W_H * KL(p_H / P_H || q_H / Q_H)
    + beta * W_R * KL(uniform_R || q_R / Q_R)
)
```

- `H` 是教师 logit 的 Top-K 类，`R` 是其余类。
- `P_H, P_R` 和条件分布 `p_H` 来自重构分布 `p_rec`：Top-K logit 原样保留，尾部用一个均匀填充 logit 补上，并保持原始尾部概率质量。
- `Q_H, Q_R` 和 `q_H, q_R` 是学生在同一组类上的概率。
- `W_H, W_R` 来自另一份分布 `p_shift`，计算后 `detach`。它们只缩放后两项，不作为回归目标。

`p_shift` 与 `p_rec` 的差别只有尾部填充值：

```text
fill_shift = fill_rec - alpha * relu(fill_rec - min(teacher_logit / T))
```

- **α = 0**：不偏移，`W_H, W_R` 就是重构分布自己的头/尾质量。
- **α = 1**：尾部填充被压到当前样本教师 logit 的最小值，头部权重变大，尾部权重变小。
- **β = 0.1**：尾部“拉向均匀”的力度较小。α 已经把 `W_R` 缩小之后，实际尾部梯度还会再乘上这个 0.1。

温度 `T` 是 `--temperature`，本配方为 20。Top-K 随 epoch 变化，见下一节。

## 复现命令对应的训练设置

脚本 [`scripts/train_imagenet_resnet18.sh`](scripts/train_imagenet_resnet18.sh) 等价于下面这组参数。

| 项目 | 值 |
| --- | --- |
| 数据 | ImageNet-1K，1000 类 |
| 学生 | ResNet-18，输入 224 |
| 优化器 | AdamW，lr `0.001`，weight decay `0.01`，cosine |
| batch size | 100，与 soft-label 缓存一致；`--gradient-accumulation-steps 1` |
| epoch | 300 |
| 温度 | 20 |
| α `--logits-shift` | 1.0 |
| β `--dkd-beta` | 0.1 |
| `--dkd-eta` | 2.0 |
| Top-K | epoch 0–99 为 400，100–199 为 250，200–299 为 100 |
| soft label | `reuse_head`：300 个训练 epoch 按 `epoch_0`–`epoch_59` 循环，整轮重复 5 次 |
| 混合 | 使用缓存里的 CutMix |
| 种子 | `--seed 42`，`--fkd_seed 42` |
| 存档 | 第 30、150、290 个 epoch 结束后保存 checkpoint |

`reuse_repeat = 5` 且 `reuse_phase_epochs = 300` 时，训练按 `epoch % 60` 取 soft label，所以实际用到的是 `epoch_0` 到 `epoch_59`，每份在 300 个 epoch 里出现 5 次。`--soft-label-epochs 300` 表示缓存里一共有 300 个 `epoch_*` 目录；这个数不能大于目录个数。

验证集每 10 个 epoch 以及最后一个 epoch 评估一次，Top-1 写在屏幕上，也写入 csv。

## 环境

与当前训练环境一致的版本是 Python 3.8、PyTorch 2.0.1、torchvision 0.15.2。ResNet-18 不需要 `timm`；只有 `--model vit` / `vits` / `vitb` 才需要。

```bash
pip install -r requirements.txt
```

训练脚本在启动时给 DataLoader 装上 soft-label 读取钩子，包括 `spawn` 出来的 worker。不需要修改 PyTorch 安装目录里的 `fetch.py`。

## 一条命令跑完全程

ImageNet 根目录下要有 `train/` 和 `val/`，都是 ImageFolder。下面这行会预训练、合成、打标签，再训练学生。学生阶段的参数就是 `logits-shift 1.0`、`dkd-beta 0.1`、温度 20、Top-K 日程 `400/250/100`、soft label 循环 5 次。

```bash
pip install -r requirements.txt
bash run.sh -p -f -l -r /path/to/imagenet -u 0
```

`-u` 是 GPU 编号。`-S` 改 α，`-B` 改 β，例如 `-S 0 -B 0.1`。已经有教师、合成图和标签时，去掉 `-p -f -l`，只跑学生训练：

```bash
bash run.sh -r /path/to/imagenet -u 0
```

四步的产物：

| 步骤 | 代码 | 默认产物 |
| --- | --- | --- |
| 预训练 | `pretrain/pretrain.py` | `pretrain/output/imagenet_resnet18/2/model_49.pth` |
| 合成 | `recover/data_synthesis_new.py` | `recover/syn_data/imagenet/2`，每类 50 张 |
| 打标签 | `relabel/generate_soft_label.py` | `relabel/FKD_cutmix_fp16/imagenet/2`，300 个 epoch，batch 100，fp16，CutMix |
| 学生训练 | `train/train_FKD.py` | `train/save/reproduce_E2_B01_T20_S1_K250` |

教师训 100 个 epoch，合成和打标签都读取第 49 个 epoch 的权重，和这组 ImageNet 标签所用的 checkpoint 一致。合成打开了逐类 BatchNorm 和 Wasserstein barycenter，学习率 0.25，BN 正则 0.01，迭代 2000 次。预训练默认 batch 512、AMP；显存不够时改 `run.sh` 里的 `PRETRAIN_BATCH_SIZE`。

## 数据

整条流程只要求一份真实 ImageNet。合成图和 soft label 由 `run.sh -f -l` 写到仓库里。若单独准备这三份输入，目录如下。

```text
/path/to/imagenet/
  train/n01440764/*.JPEG
  val/n01440764/*.JPEG

recover/syn_data/imagenet/2/
  sample_weights.txt                # 1000 行，每行 50 个权重，同一行加总为 1
  new000/class000_id000.jpg
  ...
  new999/class999_id049.jpg

relabel/FKD_cutmix_fp16/imagenet/2/
  epoch_0/batch_0.tar ... batch_499.tar
  ...
  epoch_299/
```

合成图目录名以 `new` 开头。文件名必须能解析出类别和样本编号：`class{类别}_id{编号}.jpg`。`sample_weights.txt` 的第 `c` 行、第 `i` 个数就是 `class{c}_id{i}` 的样本权重，训练时会按 batch 均值归一化后乘到损失上。

每个 `batch_*.tar` 是一个长度为 7 的 list，batch 维必须等于 `--batch-size`（这里是 100）：

| 下标 | 内容 | 形状 |
| --- | --- | --- |
| 0 | crop 坐标 | `[100, 4]` |
| 1 | 是否水平翻转 | `[100]` bool |
| 2 | CutMix 配对下标 | `[100]` int64 |
| 3 | CutMix λ | 标量 |
| 4 | CutMix 框 | 4 个整数 |
| 5 | 教师 logit | `[100, 1000]` float16 |
| 6 | 样本权重 | `[100]` |

`--batch-size` 必须和缓存里的 batch 一致。显存不够时保持 `--batch-size 100`，把 `--gradient-accumulation-steps` 调大，让单次前向变小。

## 学生训练参数

`run.sh` 最后一步调用的就是最初那组学生训练参数：AdamW `0.001` / `0.01`、cosine、300 epoch、batch 100、CutMix、`reuse_repeat 5`。α 用 `-S`，β 用 `-B`。α 取 `0` 时头尾权重等于重构分布自身的质量；α 取 `1` 时尾部填充被压到教师最小 logit。本配方是 α=`1.0`、β=`0.1`。

## 输出

| 路径 | 内容 |
| --- | --- |
| `train/save/reproduce_E2_B01_T20_S1_K250/checkpoint_epoch_{30,150,290}.pth` | 模型、优化器、调度器，以及 α、β、温度、Top-K 日程 |
| `train/save/.../reproduce_E2_B01_T20_S1_K250_250_5history.csv` | 每 10 个 epoch 的 train/val loss 和 Top-1 |
| `logs/reproduce_E2_B01_T20_S1_K250/{pretrain,synthesis,relabel,train}.log` | 各阶段标准输出 |
| `dynamic/log/reproduce_E2_B01_T20_S1_K250.json` | 学生训练启动参数 |

checkpoint 里的 `training_config.logits_shift` 是 α，`training_config.dkd_beta` 是 β。

## 目录

```text
run.sh                         预训练、合成、打标签、学生训练
pretrain/pretrain.py           在真实 ImageNet 上训练教师
recover/data_synthesis_new.py  逐类 BatchNorm + Wasserstein 合成
relabel/generate_soft_label.py 把合成图打成 CutMix soft label
train/train_FKD.py             DKD 学生训练
models/                        教师和学生共用的网络
```

合成阶段的 verifier 会加载 torchvision 的 ImageNet MobileNetV2。第一次运行需要能下载该权重。
