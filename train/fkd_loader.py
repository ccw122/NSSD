"""Load cached CutMix soft labels inside DataLoader workers.

The training set stores one CutMix configuration per batch. That configuration
has to be read before the images in the batch are decoded. This module installs
that hook on PyTorch's map-style fetcher at runtime, including inside spawned
workers, so the environment does not need a modified PyTorch install.
"""

def install_fkd_fetcher():
    from torch.utils.data._utils import fetch as fetch_module

    def fetch(self, possibly_batched_index):
        extra = None
        if getattr(self.dataset, "mode", None) == "fkd_load":
            mix_index, mix_lam, mix_bbox, soft_label, weight = self.dataset.load_batch_config(
                possibly_batched_index[0]
            )
            extra = (
                mix_index.cpu(),
                mix_lam,
                mix_bbox,
                soft_label.cpu(),
                weight.cpu(),
            )

        if self.auto_collation:
            if hasattr(self.dataset, "__getitems__") and self.dataset.__getitems__:
                data = self.dataset.__getitems__(possibly_batched_index)
            else:
                data = [self.dataset[idx] for idx in possibly_batched_index]
        else:
            data = self.dataset[possibly_batched_index]

        collated = self.collate_fn(data)
        if extra is None:
            return collated
        return (collated,) + extra

    fetch_module._MapDatasetFetcher.fetch = fetch


def fkd_worker_init(_worker_id):
    install_fkd_fetcher()
