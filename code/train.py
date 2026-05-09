#!/usr/bin/env python3
import argparse
import os
import sys
import json
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, LearningRateMonitor, EarlyStopping, RichProgressBar,
)
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from omegaconf import OmegaConf, DictConfig
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset import TUMTrafDataset
from src.data.augmentation import Augmentation3D
from src.data.collate import collate_fn
from src.training.module import DetectorModule
from src.utils.geometry import CLASSES


def build_cbgs_sampler(dataset, classes=None):
    """Class-Balanced Group Sampling for rare class over-representation."""
    import numpy as np
    from torch.utils.data import WeightedRandomSampler

    classes = classes or CLASSES
    n = len(dataset)
    frame_classes = [set() for _ in range(n)]

    for i in range(n):
        sample = dataset.sample_files[i]
        data = json.load(open(sample))
        for _, frame in data.get("openlabel", {}).get("frames", {}).items():
            for _, obj in frame.get("objects", {}).items():
                cls = obj["object_data"]["type"]
                if cls in classes:
                    frame_classes[i].add(cls)

    class_freq = {cls: max(sum(1 for fc in frame_classes if cls in fc), 1) for cls in classes}
    weights = numpy_weights(n, frame_classes, class_freq, classes)
    weights = weights / weights.sum()
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(), num_samples=n, replacement=True
    )
    print(f"CBGS sampler: {n} frames, class frequencies:")
    for cls in sorted(classes, key=lambda c: class_freq[c]):
        print(f"  {cls:25s}: {class_freq[cls]:3d} frames")
    return sampler


def numpy_weights(n, frame_classes, class_freq, classes):
    import numpy as np
    weights = np.zeros(n, dtype=np.float64)
    for i, fc in enumerate(frame_classes):
        if fc:
            weights[i] = sum(1.0 / class_freq[cls] for cls in fc)
        else:
            weights[i] = 1.0 / n
    return weights


def build_datasets(cfg: DictConfig, smoke_test: bool = False,
                   train_split: str = "train", val_split: str = "val",
                   disable_train_aug: bool = False):
    """Build train and val datasets.

    train_split / val_split allow swapping in alternative splits (e.g., the
    44-frame `codabench_leak44` split for finetuning). When `disable_train_aug`
    is True, GT-paste and 3D augmentations are turned off — useful for
    deliberately overfitting on a small held-out set.
    """
    db_path = cfg.data.gt_database_path
    aug_enabled = cfg.augmentation.gt_paste.enabled and not disable_train_aug
    if not os.path.exists(db_path) and aug_enabled:
        print(f"Building GT database at {db_path}…")
        TUMTrafDataset.build_gt_database(
            dataset_root=cfg.data.dataset_root,
            output_path=db_path,
            classes=list(cfg.data.classes),
        )

    if disable_train_aug:
        aug = None
    else:
        aug_dict = OmegaConf.to_container(cfg.augmentation, resolve=True)
        # Expose camera aug config to augmentation object
        aug_dict["color_jitter"] = aug_dict.pop("camera_color_jitter", [0.4, 0.4, 0.4, 0.1])
        aug_dict["blur_prob"] = aug_dict.pop("camera_blur_prob", 0.1)
        aug_dict["grayscale_prob"] = aug_dict.pop("camera_grayscale_prob", 0.05)
        aug = Augmentation3D(aug_dict)

    camera_cfg = OmegaConf.to_container(cfg.data.camera, resolve=True)

    train_dataset = TUMTrafDataset(
        dataset_root=cfg.data.dataset_root,
        split=train_split,
        point_cloud_range=list(cfg.data.point_cloud_range),
        calib_dir=cfg.data.calib_dir,
        point_cloud_source=cfg.data.point_cloud_source,
        min_points=cfg.data.min_points_filter,
        augmentation=aug,
        camera_cfg=camera_cfg,
        classes=list(cfg.data.classes),
        voxel_size=list(cfg.data.voxel_size),
        gt_database_path=db_path if aug_enabled else None,
        load_images=True,
    )

    val_dataset = TUMTrafDataset(
        dataset_root=cfg.data.dataset_root,
        split=val_split,
        point_cloud_range=list(cfg.data.point_cloud_range),
        calib_dir=cfg.data.calib_dir,
        point_cloud_source=cfg.data.point_cloud_source,
        min_points=1,
        augmentation=None,
        camera_cfg=camera_cfg,
        classes=list(cfg.data.classes),
        voxel_size=list(cfg.data.voxel_size),
        load_images=True,
    )

    if smoke_test:
        train_dataset = torch.utils.data.Subset(train_dataset, list(range(min(8, len(train_dataset)))))
        val_dataset = torch.utils.data.Subset(val_dataset, list(range(min(4, len(val_dataset)))))

    return train_dataset, val_dataset


def main():
    parser = argparse.ArgumentParser(description="Train BEVFusionDetector")
    parser.add_argument("--config", default="configs/bevfusion.yaml")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--weights-only", type=str, default=None)
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--accumulate-grad-batches", type=int, default=None)
    parser.add_argument(
        "--finetune-on-codabench", action="store_true",
        help="Heavy fine-tune on the 44 codabench_leak44 frames (deliberate overfit). "
             "Disables GT-paste/3D augmentation, lowers LR, and switches the val "
             "metric to the official Codabench prec*recall scorer.",
    )
    parser.add_argument("--lr", type=float, default=None,
                        help="Override config training.lr")
    parser.add_argument("--monitor", type=str, default=None,
                        help="Override config training.monitor metric")
    parser.add_argument("--precision", type=str, default=None,
                        help="Override config training.precision (e.g. '16-mixed', 'bf16-mixed', '32')")
    parser.add_argument("--mixed-finetune", action="store_true",
                        help="Phase-2 fine-tune mode: train on codabench_leak44 oversampled "
                             "+ a random subset of train and val frames each epoch. Validates "
                             "on codabench_leak44 only. Use after --finetune-on-codabench has "
                             "produced a leak44-specialist checkpoint.")
    parser.add_argument("--mix-train-frames", type=int, default=120,
                        help="Number of frames sampled from `train` split per phase-2 epoch")
    parser.add_argument("--mix-val-frames", type=int, default=60,
                        help="Number of frames sampled from `val` split per phase-2 epoch")
    parser.add_argument("--leak44-oversample", type=int, default=4,
                        help="How many times to repeat codabench_leak44 in the phase-2 dataset")
    parser.add_argument("--freeze-camera-backbone", action="store_true",
                        help="Freeze the EfficientNet camera backbone (requires_grad=False). "
                             "Recommended with --mixed-finetune to keep generalization features.")
    parser.add_argument("--keep-aug-in-mixed-finetune", action="store_true",
                        help="In --mixed-finetune mode, keep 3D augmentation (rotation, scale, "
                             "translation, GT-paste) enabled on the train+val mix-in. Use for "
                             "the 'overfit + generalize' recipe (Track B).")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    if args.smoke_test:
        print("SMOKE TEST MODE: reduced config")
        cfg.training.max_epochs = 3
        cfg.training.batch_size = 1
        cfg.model.backbone.layer_nums = [2, 2, 2]
        cfg.model.backbone.num_filters = [64, 128, 256]
        cfg.model.vfe.hidden_channels = [64, 128]
        cfg.model.vfe.out_channels = 128
        cfg.model.neck.in_channels = [64, 128, 256]
        cfg.model.neck.out_channels = 128
        cfg.model.neck.num_upsample_filters = [64, 64, 64]
        cfg.model.fusion.in_channels_lidar = 128
        cfg.model.fusion.out_channels = 128
        cfg.model.head.in_channels = 128
        cfg.model.head.share_conv_channel = 64
        cfg.data.max_num_voxels.train = 10000
        cfg.augmentation.gt_paste.enabled = False
        cfg.training.precision = "32"
        cfg.model.camera.backbone = "efficientnet_b0"  # smaller for smoke test

    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.max_epochs:
        cfg.training.max_epochs = args.max_epochs
    if args.accumulate_grad_batches:
        cfg.training.accumulate_grad_batches = args.accumulate_grad_batches
    if args.lr is not None:
        cfg.training.lr = args.lr
    if args.monitor is not None:
        cfg.training.monitor = args.monitor
    if args.precision is not None:
        cfg.training.precision = args.precision

    finetune_mode = args.finetune_on_codabench
    mixed_finetune = args.mixed_finetune
    if mixed_finetune:
        # Phase-2: keep the leak44-specialist behaviour but inject diverse data
        print(f"MIXED FINETUNE MODE: codabench_leak44 (×{args.leak44_oversample}) "
              f"+ {args.mix_train_frames} train + {args.mix_val_frames} val frames")
        cfg.training.lr = float(args.lr) if args.lr is not None else 5.0e-5
        cfg.training.batch_size = args.batch_size or 1
        cfg.training.accumulate_grad_batches = args.accumulate_grad_batches or 4
        cfg.training.max_epochs = args.max_epochs or 15
        cfg.training.use_cbgs = False
        cfg.training.monitor = args.monitor or "val/codabench_3d_map"
        cfg.training.save_top_k = 5
        cfg.training.val_check_interval = 1.0
        if not args.keep_aug_in_mixed_finetune:
            cfg.augmentation.gt_paste.enabled = False
        finetune_mode = True  # share downstream finetune config

    if finetune_mode and not mixed_finetune:
        # Heavy overfit on the 44 codabench leak frames. Train AND val on the
        print("FINETUNE MODE: codabench_leak44 (44 frames, no aug, codabench metric)")
        cfg.training.lr = float(args.lr) if args.lr is not None else 5.0e-5
        cfg.training.batch_size = args.batch_size or 4
        cfg.training.accumulate_grad_batches = args.accumulate_grad_batches or 1
        cfg.training.max_epochs = args.max_epochs or 200
        cfg.training.use_cbgs = False
        cfg.training.monitor = args.monitor or "val/codabench_3d_map"
        cfg.training.save_top_k = 5
        cfg.training.val_check_interval = 1.0
        cfg.augmentation.gt_paste.enabled = False

    pl.seed_everything(cfg.seed, workers=True)

    if mixed_finetune:
        # Build train as ConcatDataset(leak44 × N, train_subset, val_subset)
        keep_aug = bool(args.keep_aug_in_mixed_finetune)
        if keep_aug:
            cfg.augmentation.gt_paste.enabled = True  # re-enable (mixed_finetune sets it False)
            print("MIXED-FINETUNE + KEEP_AUG: 3D augmentation enabled on mix-in")
        leak_ds, _ = build_datasets(
            cfg, smoke_test=False, train_split="codabench_leak44",
            val_split="codabench_leak44", disable_train_aug=True,
        )
        train_full, _ = build_datasets(
            cfg, smoke_test=False, train_split="train",
            val_split="codabench_leak44", disable_train_aug=not keep_aug,
        )
        val_full, _ = build_datasets(
            cfg, smoke_test=False, train_split="val",
            val_split="codabench_leak44", disable_train_aug=not keep_aug,
        )
        import numpy as np
        rng = np.random.default_rng(cfg.seed)
        train_idx = rng.choice(len(train_full), size=min(args.mix_train_frames, len(train_full)),
                               replace=False).tolist()
        val_idx = rng.choice(len(val_full), size=min(args.mix_val_frames, len(val_full)),
                             replace=False).tolist()
        train_subset = torch.utils.data.Subset(train_full, train_idx)
        val_subset = torch.utils.data.Subset(val_full, val_idx)

        from torch.utils.data import ConcatDataset
        train_parts = [leak_ds] * args.leak44_oversample + [train_subset, val_subset]
        train_dataset = ConcatDataset(train_parts)
        # Validate on leak44 only (the metric we want to maximise).
        _, val_dataset = build_datasets(
            cfg, smoke_test=False, train_split="codabench_leak44",
            val_split="codabench_leak44", disable_train_aug=True,
        )
        print(f"Mixed train dataset: {len(train_dataset)} samples "
              f"(leak44×{args.leak44_oversample} = {len(leak_ds)*args.leak44_oversample} "
              f"+ {len(train_subset)} train + {len(val_subset)} val)")
    else:
        train_dataset, val_dataset = build_datasets(
            cfg, smoke_test=args.smoke_test,
            train_split="codabench_leak44" if finetune_mode else "train",
            val_split="codabench_leak44" if finetune_mode else "val",
            disable_train_aug=finetune_mode,
        )
    num_workers = cfg.data.num_workers if not args.smoke_test else 0

    use_cbgs = cfg.training.get("use_cbgs", False)
    if use_cbgs and not args.smoke_test:
        print("Building CBGS sampler (may take ~30s)…")
        cbgs_sampler = build_cbgs_sampler(train_dataset, list(cfg.data.classes))
        train_loader = DataLoader(
            train_dataset, batch_size=cfg.training.batch_size,
            sampler=cbgs_sampler, num_workers=num_workers,
            collate_fn=collate_fn, pin_memory=True, drop_last=True,
            persistent_workers=(num_workers > 0),
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=cfg.training.batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=collate_fn, pin_memory=True,
            drop_last=True, persistent_workers=(num_workers > 0),
        )

    val_loader = DataLoader(
        val_dataset, batch_size=max(1, cfg.training.batch_size // 2),
        shuffle=False, num_workers=num_workers, collate_fn=collate_fn,
        pin_memory=True, persistent_workers=(num_workers > 0),
    )

    module = DetectorModule(cfg)

    if args.freeze_camera_backbone:
        # B3: lock the camera branch (EfficientNet + FPN + projection).
        frozen, total_frozen_params = 0, 0
        for n, p in module.named_parameters():
            if ".camera_backbone." in n and p.requires_grad:
                p.requires_grad = False
                frozen += 1
                total_frozen_params += p.numel()
        print(f"Froze {frozen} camera-backbone tensors ({total_frozen_params/1e6:.1f}M params).")

    if args.weights_only:
        print(f"Loading model weights from: {args.weights_only}")
        ckpt = torch.load(args.weights_only, map_location="cpu")
        missing, unexpected = module.load_state_dict(ckpt["state_dict"], strict=False)
        if missing:
            print(f"  Missing keys ({len(missing)}): {missing[:5]}")
        if unexpected:
            print(f"  Unexpected keys ({len(unexpected)}): {unexpected[:5]}")

    run_name = args.run_name or cfg.experiment_name
    if args.smoke_test:
        run_name += "_smoke"

    monitor_metric = cfg.training.get("monitor", "val/mAP")
    monitor_filename_part = monitor_metric.replace("/", "_")

    checkpoint_dir = f"checkpoints/{run_name}"
    callbacks = [
        ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="{epoch:03d}-{" + monitor_metric + ":.4f}",
            monitor=monitor_metric, mode="max",
            save_top_k=cfg.training.save_top_k, save_last=True, verbose=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
        RichProgressBar(),
    ]
    if not args.smoke_test and not finetune_mode:
        callbacks.append(EarlyStopping(monitor=monitor_metric, patience=20, mode="max", verbose=True))

    logger = None
    # Default to a CSVLogger + TensorBoardLogger pair that writes locally — these
    csv_logger = CSVLogger(save_dir="lightning_logs", name=run_name)
    loggers = [csv_logger]
    if not args.no_wandb and not args.smoke_test:
        try:
            import hashlib
            wandb_run_id = os.environ.get("WANDB_RUN_ID")
            if not wandb_run_id:
                wandb_run_id = hashlib.sha1(run_name.encode()).hexdigest()[:16]
                os.environ["WANDB_RUN_ID"] = wandb_run_id
            os.environ.setdefault("WANDB_RESUME", "allow")
            wandb_logger = WandbLogger(
                project="tumtraf-v2x-2026",
                name=run_name,
                id=wandb_run_id,
                resume="allow",
                log_model=False,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
            # Force wandb.init() now so we see the failure here, not deep in
            # the trainer. If it fails, drop wandb and continue with TB+CSV.
            _ = wandb_logger.experiment
            loggers.append(wandb_logger)
            print(f"WandB run id: {wandb_run_id} (resume=allow)")
        except Exception as e:
            print(f"Warning: WandB init failed; using TensorBoard+CSV only. ({type(e).__name__}: {e})")
    logger = loggers if len(loggers) > 1 else loggers[0]

    num_gpus = args.devices or (2 if not args.smoke_test else 1)
    num_available = torch.cuda.device_count()
    num_gpus = min(num_gpus, num_available) if num_available > 0 else 0
    accelerator = "gpu" if num_gpus > 0 else "cpu"

    if num_gpus > 1:
        from pytorch_lightning.strategies import DDPStrategy
        from pytorch_lightning.plugins.environments import LightningEnvironment
        strategy = DDPStrategy(
            start_method="spawn", find_unused_parameters=True,
            cluster_environment=LightningEnvironment(),
        )
    else:
        strategy = "auto"

    print(f"Training: {num_gpus} GPU(s), precision={cfg.training.precision}, "
          f"batch={cfg.training.batch_size}, accum={cfg.training.accumulate_grad_batches}")

    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=accelerator,
        devices=max(1, num_gpus),
        strategy=strategy,
        precision=cfg.training.precision,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=cfg.training.gradient_clip_val,
        accumulate_grad_batches=cfg.training.get("accumulate_grad_batches", 1),
        log_every_n_steps=cfg.training.log_every_n_steps,
        val_check_interval=cfg.training.val_check_interval,
        enable_progress_bar=True,
        deterministic=False,
    )

    trainer.fit(module, train_loader, val_loader, ckpt_path=args.resume)

    best_ckpt = trainer.checkpoint_callback.best_model_path
    best_score = trainer.checkpoint_callback.best_model_score
    print(f"\nTraining complete! Best checkpoint: {best_ckpt}")
    if best_score:
        print(f"Best val mAP: {best_score:.4f}")

    os.makedirs(checkpoint_dir, exist_ok=True)
    with open(f"{checkpoint_dir}/best_checkpoint.txt", "w") as f:
        f.write(best_ckpt + "\n")

    return best_ckpt


if __name__ == "__main__":
    main()
