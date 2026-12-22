# NSSD: Noise Suppression for Sparse Soft-Labels in Large-Scale Dataset Distillation

Official PyTorch implementation of the AAAI 2027 paper:
>__"NSSD: Noise Suppression for Sparse Soft-Labels in Large-Scale Dataset Distillation"__<br>
>Chenwei Cui, Yunxuan Xue, Qi She, Bo Xin, Gui-Song Xia, Yuan Gao<br>
>Wuhan University, C2Flow

[`[Code]`](https://github.com/ccw122/NSSD)  [`[Distilled Data]`](https://huggingface.co/datasets/chenweicui/NSSD)

<div align=center>
<img width=100% src="./assets/method.png"/>
</div>

***Abstract.***
> Large-scale dataset distillation heavily relies on auxiliary soft labels, whose massive storage footprint creates a severe bottleneck. While prior works retain only Top-K logits to reduce this cost, performance can degrade not only because tail information is lost, but also because reconstructed tail supervision can dominate useful head supervision. Existing sparse-label compression also fixes K throughout training, ignoring the changing marginal utility of fine-grained teacher information.
>
> To address these limitations, we propose a simple but effective framework: Noise Suppression for Sparse Soft-labels Distillation (NSSD). Beyond efficient Top-K storage, NSSD uses storage-compatible uniform-tail recovery, a Re-weighted KL divergence loss, and Dynamic Top-K Scheduling. The resulting design allocates denser labels to early epochs and stronger compression to later epochs while emphasizing informative dimensions. On ImageNet-1K, the final K=100 stage reduces per-batch label storage by 5× relative to dense labels under our cost model ρ(·). Within a 1GB storage cap in our reproduced setting, NSSD outperforms the reproduced LPQLD baseline by 3.6 percentage points at 10 images per class (IPC) and 30× compression. These results support trading dimensional redundancy for sample diversity and adapting label density across training stages.

## Distilled Data
Our distilled datasets and teacher model checkpoints are publicly available on [Hugging Face](https://huggingface.co/datasets/chenweicui/NSSD). You can directly use them to skip the recovery stage and evaluate with the provided scripts.

- ImageNet: [https://huggingface.co/datasets/chenweicui/NSSD/tree/main/imagenet](https://huggingface.co/datasets/chenweicui/NSSD/tree/main/imagenet)
- Tiny-ImageNet: [https://huggingface.co/datasets/chenweicui/NSSD/tree/main/tiny_imagenet](https://huggingface.co/datasets/chenweicui/NSSD/tree/main/tiny_imagenet)

## Environment Setup

Use Python 3.8 and CUDA-enabled PyTorch. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

Download the original datasets and arrange them in ImageFolder format. `-r` can point to the dataset root, or to its parent folder.

| Dataset | Link |
| --- | --- |
| ImageNet-1K | [https://www.image-net.org/download.php](https://www.image-net.org/download.php), [https://image-net.org/challenges/LSVRC/2012/2012-downloads.php](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) |
| Tiny-ImageNet | [http://cs231n.stanford.edu/tiny-imagenet-200.zip](http://cs231n.stanford.edu/tiny-imagenet-200.zip) |

```text
/path/to/imagenet/train/n01440764/*.JPEG
/path/to/imagenet/val/n01440764/*.JPEG
```

## Run all

After the synthetic images are in the matching `recover/syn_data/imagenet/<exp>/` folder, you can run the pretrain, relabel, and student-training stages with one script `run.sh`:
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
- `-L` is the sample compression ratio. The default is 6.
- `-z` is the number of soft-label and student-training epochs. The default is 300.
- `-b` is the per-class BN regularization coefficient used during synthesis. The default is 0.01.
- `-s` is the random seed. The default is 42.

## Citation

If you find our code useful for your research, please cite our paper.

```bibtex
@inproceedings{cui2027nssd,
      title={NSSD: Noise Suppression for Sparse Soft-Labels in Large-Scale Dataset Distillation},
      author={Chenwei Cui and Yunxuan Xue and Qi She and Bo Xin and Gui-Song Xia and Yuan Gao},
      booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
      year={2027}
}
```
