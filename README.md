# NSSD

**NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation**

Train an ImageNet student on synthetic images and CutMix soft labels generated from those images.

![Method](assets/method.png)

## Distilled Data
Our distilled datasets and teacher model checkpoints are publicly available on [Hugging Face](https://huggingface.co/datasets/chenweicui/NSSD). You can directly use them to skip the recovery stage and evaluate with the provided scripts.

## Setup

Use Python 3.8 and CUDA-enabled PyTorch. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -U huggingface_hub
```

Prepare ImageNet-1K in ImageFolder format. `-r` can point to the dataset root, or to its parent folder:

```text
/path/to/imagenet/train/n01440764/*.JPEG
/path/to/imagenet/val/n01440764/*.JPEG
```

Download the released synthetic images from [Hugging Face](https://huggingface.co/datasets/chenweicui/NSSD) and extract them to `recover/syn_data/`. IPC=50 extracts to `recover/syn_data/imagenet/2/`. IPC=10 extracts to `recover/syn_data/imagenet/4/`.

```bash
hf download chenweicui/NSSD --repo-type dataset --include "imagenet/IPC_50/*" --local-dir ./nssd_hf
cat nssd_hf/imagenet/IPC_50/nssd_syn_imagenet.tar.gz.part* > nssd_syn_imagenet.tar.gz
echo "fe6811cf90e57ce6400f159fbdce6b865c3e84853c00aa61cbf5a04b65839b29  nssd_syn_imagenet.tar.gz" | sha256sum -c
mkdir -p recover/syn_data
tar -xzf nssd_syn_imagenet.tar.gz -C recover/syn_data
```

## Run all

After the synthetic images are in the matching `recover/syn_data/imagenet/<exp>/` folder, run pretrain, relabel, and student training with one script:

```bash
bash run.sh -x 2 -y 2 -d imagenet -u 0 -c 50 -r /path/to/imagenet
```

#### Tips:
- Prepare the real dataset in ImageFolder format. `-r` is the dataset root, or the parent folder that contains `imagenet/`.
- `-x` is the experiment ID. It selects `recover/syn_data/<dataset>/<x>/` and the matching soft-label folder. Use a different `-x` for each run. The released IPC=50 images use `-x 2`. The released IPC=10 images use `-x 4`.
- `-y` is the teacher ID. The checkpoint is saved as `pretrain/output/<dataset>_<model>/<y>/model_99.pth`.
- If that teacher checkpoint is missing, `run.sh` pretrains it from scratch for 100 epochs with batch size 32. If the checkpoint already exists, it is reused.
- `-d` is the dataset name. The default is `imagenet`.
- `-c` is IPC. The default is 50. `-c` is used when synthesizing images with `-f`.
- `-u` is the GPU index. The default is 0. This script uses one GPU.
- `-f` synthesizes images before relabeling. Omit it to reuse the released synthetic images.
- `-S` is alpha / `--logits-shift`. The default is 1.0.
- `-B` is beta / `--dkd-beta`. The default is 0.1.
- `-L` is `--reuse-repeat`. The default is 5.
- `-z` is the number of soft-label and student-training epochs. The default is 300.
- `-b` is the per-class BN regularization coefficient used during synthesis. The default is 0.01.
- `-s` is the random seed. The default is 42.
