import numpy as np
import torch
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback
import time
import json
from pathlib import Path

def get_img_preprocessor(source: str, target: str, img_size: int = 224):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source=source, target=target)

class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        try:
            from stable_worldmodel.wm.utils import save_pretrained

            save_pretrained(
                model,
                run_name=self.run_name,
                config=self.cfg,
                filename=f'weights_epoch_{epoch}.pt',
            )
        except ModuleNotFoundError:
            # stable-worldmodel 0.0.x has no wm.utils module.  Keep the
            # checkpoint naming expected by AutoCostModel for later MPC eval.
            from stable_worldmodel.data.utils import get_cache_dir

            output = get_cache_dir() / f"{self.run_name}_object.ckpt"
            torch.save(model, output)


class Phase4ResourceCallback(Callback):
    """Persist GPU-memory and model-throughput metrics alongside training losses."""

    def __init__(self, metrics_path: str | Path):
        self._batch_started_at = None
        self.metrics_path = Path(metrics_path)

    def _append(self, payload):
        with self.metrics_path.open("a") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def on_fit_start(self, trainer, pl_module):
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text("")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._batch_started_at = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._batch_started_at is None:
            return
        duration = max(time.perf_counter() - self._batch_started_at, 1e-9)
        batch_size = int(batch["pixels"].shape[0])
        metrics = {
            "phase4/compute_samples_per_second": batch_size / duration,
        }
        if torch.cuda.is_available():
            metrics["phase4/gpu_memory_allocated_gib"] = (
                torch.cuda.memory_allocated() / 2**30
            )
            metrics["phase4/gpu_memory_peak_gib"] = (
                torch.cuda.max_memory_allocated() / 2**30
            )
        pl_module.log_dict(metrics, on_step=True, on_epoch=False, logger=True)
        payload = {
            "stage": "train",
            "epoch": trainer.current_epoch,
            "step": trainer.global_step,
            **metrics,
        }
        for key in ("loss", "pred_loss", "sigreg_loss"):
            value = outputs.get(key) if isinstance(outputs, dict) else None
            if torch.is_tensor(value):
                payload[f"phase4/{key}"] = float(value.detach().cpu())
        self._append(payload)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        if batch_idx != 0 or not isinstance(outputs, dict):
            return
        payload = {
            "stage": "validation",
            "epoch": trainer.current_epoch,
            "step": trainer.global_step,
        }
        for key in ("loss", "pred_loss", "sigreg_loss"):
            value = outputs.get(key)
            if torch.is_tensor(value):
                payload[f"phase4/{key}"] = float(value.detach().cpu())
        self._append(payload)
