"""Score full-resolution validation points and save the best Stem IoU model."""

import json
from pathlib import Path

import numpy as np
import torch
from pointcept.engines.hooks.builder import HOOKS
from pointcept.engines.hooks.default import HookBase
from pointcept.engines.train import AMP_DTYPE

from .metrics import confusion, scores


@HOOKS.register_module()
class PumpkinNetValidation(HookBase):
    @torch.no_grad()
    def after_epoch(self):
        trainer = self.trainer
        cfg = trainer.cfg
        trainer.model.eval()
        matrix = np.zeros((3, 3), dtype=np.int64)
        voxel_matrix = matrix.copy()
        scene_scores = []
        for batch in trainer.val_loader:
            inverse = batch.pop("inverse").numpy().reshape(-1)
            target = batch.pop("origin_segment").numpy().reshape(-1)
            scene = batch.pop("name")[0]
            voxel_target = batch["segment"].numpy()
            inputs = {key: value.cuda(non_blocking=True) for key, value in batch.items()}
            with torch.autocast("cuda", dtype=AMP_DTYPE[cfg.amp_dtype], enabled=cfg.enable_amp):
                logits = trainer.model(inputs)["seg_logits"]
            if logits.ndim != 2 or logits.shape[1] != 3 or not torch.isfinite(logits).all():
                raise ValueError(f"{scene}: invalid segmentation logits")
            pred = logits.argmax(dim=1).cpu().numpy()
            voxel_cm = confusion(pred, voxel_target)
            point_cm = confusion(pred[inverse], target)
            matrix += point_cm
            voxel_matrix += voxel_cm
            scene_scores.append({"scene": scene, "full_resolution": scores(point_cm),
                                 "voxel": scores(voxel_cm)})

        epoch = trainer.epoch + 1
        report = {"split": "val", "epoch": epoch, "class_names": list(cfg.data.names),
                  "full_resolution": scores(matrix), "voxel": scores(voxel_matrix),
                  "scenes": scene_scores}
        run = Path(cfg.save_path)
        with (run / "val_history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report) + "\n")
        result = report["full_resolution"]
        metric = result["StemIoU"]
        trainer.logger.info("VAL epoch %d | Stem IoU %.5f | mIoU %.5f",
                            epoch, metric, result["macro"]["mIoU"])
        if metric > trainer.best_metric_value:
            trainer.best_metric_value = metric
            best = run / "model/model_best.pth"
            temporary = best.with_suffix(".tmp")
            torch.save({"epoch": epoch, "state_dict": trainer.model.state_dict(),
                        "best_metric_value": metric, "selection_split": "val",
                        "class_names": list(cfg.data.names), "num_classes": 3,
                        "input_feature_protocol": cfg.input_feature_protocol}, temporary)
            temporary.replace(best)
