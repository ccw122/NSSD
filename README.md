# NSSD

**NSSD: Noise Suppression for Sparse Soft-labels in Large-Scale Dataset Distillation**

Train an ImageNet student on synthetic images and CutMix soft labels generated from those images.

![Method](assets/method.png)

## Setup

Use Python 3.8 and CUDA-enabled PyTorch. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python -m pip install -U huggingface_hub
```

ImageNet-1K is required for teacher pretraining and student evaluation. Arrange both splits as ImageFolder directories:

```text
/path/to/imagenet/train/n01440764/*.JPEG
/path/to/imagenet/val/n01440764/*.JPEG
```

## Download the synthetic images

Download the released synthetic ImageNet images from [Hugging Face](https://huggingface.co/datasets/chenweicui/NSSD) and extract them into `recover/syn_data/`.

IPC=50, default run:

```bash
hf download chenweicui/NSSD --repo-type dataset --include "imagenet/IPC_50/*" --local-dir ./nssd_hf
cat nssd_hf/imagenet/IPC_50/nssd_syn_imagenet.tar.gz.part* > nssd_syn_imagenet.tar.gz
echo "fe6811cf90e57ce6400f159fbdce6b865c3e84853c00aa61cbf5a04b65839b29  nssd_syn_imagenet.tar.gz" | sha256sum -c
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

IPC=10 uses `imagenet/IPC_10/` and extracts to `recover/syn_data/imagenet/4/`.

## Run

After the synthetic images are in place:

```bash
bash run.sh -r /path/to/imagenet -u 0
```

`-r` is the ImageNet root, or its parent. `-u` is the GPU index.

If `pretrain/output/imagenet_resnet18/2/model_99.pth` is missing, the script pretrains the ResNet-18 teacher for 100 epochs with batch size 32. It then generates 300 epochs of CutMix soft labels and trains the student.

IPC=10:

```bash
bash run.sh -x 4 -r /path/to/imagenet -u 0
```
