import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf

from src.models.detector import BEVFusionDetector
from src.utils.geometry import CLASSES, IDX_TO_CLASS


class DetectorModule(pl.LightningModule):
    """Lightning wrapper for BEVFusionDetector."""

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.model = BEVFusionDetector(cfg)

        self._val_predictions = []
        self._val_gt_boxes = []
        self._val_gt_labels = []
        self._val_frame_ids = []

    def forward(self, batch, mode="loss"):
        points = batch["points"]
        images = batch.get("images")
        proj_mats = batch.get("proj_mats")

        if images is not None:
            images = images.to(points.device)
            proj_mats = proj_mats.to(points.device)

        if mode == "loss":
            return self.model(
                points,
                images=images,
                proj_mats=proj_mats,
                gt_boxes=[b.to(points.device) for b in batch["gt_boxes"]],
                gt_labels=[l.to(points.device) for l in batch["gt_labels"]],
                mode="loss",
            )
        else:
            return self.model(points, images=images, proj_mats=proj_mats, mode="predict")

    def training_step(self, batch, batch_idx):
        losses = self.forward(batch, mode="loss")
        bs = batch["batch_size"]
        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            print(f"\nWARN: non-finite loss at step {self.global_step} — skipping")
            return total_loss * 0.0

        for k, v in losses.items():
            self.log(f"train/{k}", v, on_step=True, on_epoch=True,
                     prog_bar=(k == "total_loss"), sync_dist=True, batch_size=bs)
        return total_loss

    def validation_step(self, batch, batch_idx):
        bs = batch["batch_size"]
        with torch.no_grad():
            losses = self.forward(batch, mode="loss")
            for k, v in losses.items():
                self.log(f"val/{k}", v, on_step=False, on_epoch=True,
                         sync_dist=True, batch_size=bs)
            predictions = self.forward(batch, mode="predict")

        for i, (pred, frame_id) in enumerate(zip(predictions, batch["frame_ids"])):
            self._val_predictions.append({
                "boxes": pred["boxes"].cpu().numpy(),
                "scores": pred["scores"].cpu().numpy(),
                "labels": pred["labels"].cpu().numpy(),
            })
            self._val_gt_boxes.append(batch["gt_boxes"][i].cpu().numpy())
            self._val_gt_labels.append(batch["gt_labels"][i].cpu().numpy())
            self._val_frame_ids.append(frame_id)

    def on_validation_epoch_end(self):
        if not self._val_predictions:
            return
        try:
            mAP, per_class_ap = self._compute_map(
                self._val_predictions, self._val_gt_boxes, self._val_gt_labels
            )
            self.log("val/mAP", mAP, prog_bar=True, sync_dist=True)
            for cls_name, ap in per_class_ap.items():
                self.log(f"val/AP_{cls_name}", ap, sync_dist=True)
        except Exception as e:
            print(f"Warning: mAP computation failed: {e}")
            self.log("val/mAP", 0.0, sync_dist=True)

        # Always log Codabench prec*rec metric too — it is the leaderboard score.
        try:
            cb_mAP, cb_per_class = self._compute_codabench_map(
                self._val_predictions, self._val_gt_boxes, self._val_gt_labels
            )
            self.log("val/codabench_3d_map", cb_mAP, prog_bar=True, sync_dist=True)
            for cls_name, info in cb_per_class.items():
                self.log(f"val/cb_AP_{cls_name}", info["AP"], sync_dist=True)
                self.log(f"val/cb_prec_{cls_name}", info["precision"], sync_dist=True)
                self.log(f"val/cb_rec_{cls_name}", info["recall"], sync_dist=True)
        except Exception as e:
            print(f"Warning: codabench metric failed: {e}")
            self.log("val/codabench_3d_map", 0.0, sync_dist=True)

        self._val_predictions.clear()
        self._val_gt_boxes.clear()
        self._val_gt_labels.clear()
        self._val_frame_ids.clear()

    def _compute_codabench_map(self, predictions, gt_boxes, gt_labels):
        """Mirrors the official Codabench scorer (AABB IoU @ 0.1, prec*rec).

        Applies the same per-class score thresholds and excluded-class filter
        we use at submission time, so the metric tracks the leaderboard score
        rather than raw model output (which is dominated by low-conf FPs).
        """
        from src.scoring.codabench_metric import codabench_map, lwh_passthrough_size

        sub_cfg = self.cfg.get("submission", {}) or {}
        per_cls_thr = dict(sub_cfg.get("per_class_thresholds", {}) or {})
        excluded = set(sub_cfg.get("excluded_classes", []) or [])
        default_thr = float(self.cfg.inference.get("score_threshold", 0.0)) \
            if "inference" in self.cfg else 0.0

        pred_boxes_l, pred_scores_l, pred_classes_l = [], [], []
        gt_boxes_l, gt_classes_l = [], []
        for pred, gt_b, gt_l in zip(predictions, gt_boxes, gt_labels):
            if len(pred["boxes"]) > 0:
                cls_names = [IDX_TO_CLASS[int(i)] for i in pred["labels"]]
                # Per-class thresholding + excluded-class drop
                keep = np.zeros(len(cls_names), dtype=bool)
                for k, cn in enumerate(cls_names):
                    if cn in excluded:
                        continue
                    thr = per_cls_thr.get(cn, default_thr)
                    if pred["scores"][k] >= thr:
                        keep[k] = True
                pred_boxes_l.append(lwh_passthrough_size(pred["boxes"][keep]))
                pred_scores_l.append(pred["scores"][keep])
                pred_classes_l.append([cls_names[k] for k in range(len(cls_names)) if keep[k]])
            else:
                pred_boxes_l.append(np.zeros((0, 6), dtype=np.float32))
                pred_scores_l.append(np.zeros(0, dtype=np.float32))
                pred_classes_l.append([])
            if len(gt_b) > 0:
                gt_cls_names = [IDX_TO_CLASS[int(i)] for i in gt_l]
                gt_keep = np.array([c not in excluded for c in gt_cls_names], dtype=bool)
                gt_boxes_l.append(lwh_passthrough_size(gt_b[gt_keep]))
                gt_classes_l.append([gt_cls_names[k] for k in range(len(gt_cls_names)) if gt_keep[k]])
            else:
                gt_boxes_l.append(np.zeros((0, 6), dtype=np.float32))
                gt_classes_l.append([])

        return codabench_map(
            pred_boxes_l, pred_scores_l, pred_classes_l,
            gt_boxes_l, gt_classes_l,
        )

    def _compute_map(self, predictions, gt_boxes, gt_labels,
                     iou_threshold=0.1, dist_threshold=64.0):
        from src.utils.geometry import iou_3d_single
        aps = []
        per_class_ap = {}

        for cls_idx, cls_name in enumerate(CLASSES):
            all_scores, all_tp, num_gt = [], [], 0

            for pred, gt_b, gt_l in zip(predictions, gt_boxes, gt_labels):
                pred_boxes = pred["boxes"]
                pred_scores = pred["scores"]
                pred_labels = pred["labels"]

                if len(pred_boxes) > 0:
                    cls_mask = pred_labels == cls_idx
                    dist_mask = np.sqrt(
                        pred_boxes[:, 0]**2 + pred_boxes[:, 1]**2 + pred_boxes[:, 2]**2
                    ) < dist_threshold
                    pm = cls_mask & dist_mask
                    cls_pred_boxes = pred_boxes[pm]
                    cls_pred_scores = pred_scores[pm]
                else:
                    cls_pred_boxes = np.zeros((0, 7))
                    cls_pred_scores = np.zeros(0)

                if len(gt_b) > 0:
                    gt_cls = gt_b[gt_l == cls_idx]
                    if len(gt_cls) > 0:
                        d = np.sqrt(gt_cls[:, 0]**2 + gt_cls[:, 1]**2 + gt_cls[:, 2]**2)
                        gt_cls = gt_cls[d < dist_threshold]
                else:
                    gt_cls = np.zeros((0, 7))

                num_gt += len(gt_cls)
                if len(cls_pred_boxes) == 0:
                    continue

                gt_matched = np.zeros(len(gt_cls), dtype=bool)
                order = np.argsort(-cls_pred_scores)
                cls_pred_boxes = cls_pred_boxes[order]
                cls_pred_scores = cls_pred_scores[order]

                for pred_box, score in zip(cls_pred_boxes, cls_pred_scores):
                    all_scores.append(score)
                    if len(gt_cls) == 0:
                        all_tp.append(0)
                        continue
                    best_iou, best_idx = 0.0, -1
                    for gi, gt_box in enumerate(gt_cls):
                        if gt_matched[gi]:
                            continue
                        iou = iou_3d_single(pred_box, gt_box)
                        if iou > best_iou:
                            best_iou, best_idx = iou, gi
                    if best_iou >= iou_threshold and best_idx >= 0:
                        gt_matched[best_idx] = True
                        all_tp.append(1)
                    else:
                        all_tp.append(0)

            if num_gt == 0:
                continue

            all_scores = np.array(all_scores)
            all_tp = np.array(all_tp)[np.argsort(-all_scores)]
            cum_tp = np.cumsum(all_tp)
            cum_fp = np.cumsum(1 - all_tp)
            precision = cum_tp / (cum_tp + cum_fp + 1e-6)
            recall = cum_tp / num_gt

            ap = sum(
                precision[recall >= thr].max() / 11.0 if (recall >= thr).any() else 0.0
                for thr in np.linspace(0, 1, 11)
            )
            aps.append(ap)
            per_class_ap[cls_name] = ap

        return float(np.mean(aps)) if aps else 0.0, per_class_ap

    def configure_optimizers(self):
        train_cfg = self.cfg.training
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            betas=list(train_cfg.betas),
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=train_cfg.lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=0.05,
            div_factor=25.0,
            final_div_factor=1e4,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
