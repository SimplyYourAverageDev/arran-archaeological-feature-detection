"""
Research-backed YOLO26 training entrypoint for the ARRAN benchmark.

The presets follow current Ultralytics guidance for small datasets:
- start from pretrained weights
- reduce augmentation strength
- lower the learning rate
- use fewer epochs with patience
- optionally freeze early backbone layers
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


PRESETS = {
    "smoke": {
        "model": "yolo26n.pt",
        "epochs": 1,
        "imgsz": 640,
        "batch": 16,
        "fraction": 0.10,
        "freeze": 10,
        "patience": 3,
        "name_suffix": "smoke",
    },
    "quick": {
        "model": "yolo26n.pt",
        "epochs": 5,
        "imgsz": 1024,
        "batch": 16,
        "fraction": 0.25,
        "freeze": 10,
        "patience": 5,
        "name_suffix": "quick",
    },
    "full": {
        "model": "yolo26l.pt",
        "epochs": 60,
        "imgsz": 1280,
        "batch": 8,
        "fraction": 1.0,
        "freeze": 10,
        "patience": 20,
        "name_suffix": "full",
    },
    "benchmark": {
        "model": "yolo26l.pt",
        "epochs": 60,
        "imgsz": 1280,
        "batch": 8,
        "fraction": 1.0,
        "freeze": 10,
        "patience": 20,
        "name_suffix": "benchmark",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO26 on the ARRAN benchmark")
    bundle_root = Path(__file__).resolve().parents[1]
    default_data = bundle_root / "data" / "arran_yolo_open_positive" / "arran.yaml"
    default_project = bundle_root / "runs" / "detect"
    parser.add_argument("--preset", choices=PRESETS, default="full")
    parser.add_argument("--data", default=str(default_data))
    parser.add_argument("--model", default=None, help="Override model weights")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None, help="Use -1 for Ultralytics auto batch")
    parser.add_argument("--fraction", type=float, default=None)
    parser.add_argument("--freeze", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cache", choices=["ram", "disk", "none"], default="ram")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--name", default=None)
    parser.add_argument("--project", default=str(default_project))
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def merged_config(args: argparse.Namespace) -> dict:
    preset = PRESETS[args.preset].copy()
    config = {
        "model": args.model or preset["model"],
        "epochs": args.epochs or preset["epochs"],
        "imgsz": args.imgsz or preset["imgsz"],
        "batch": args.batch if args.batch is not None else preset["batch"],
        "fraction": args.fraction if args.fraction is not None else preset["fraction"],
        "freeze": args.freeze if args.freeze is not None else preset["freeze"],
        "patience": args.patience if args.patience is not None else preset["patience"],
        "name": args.name or f"arran_{preset['name_suffix']}",
    }
    return config


def cache_setting(cache: str):
    if cache == "ram":
        return True
    if cache == "disk":
        return "disk"
    return False


def print_environment(device: str) -> None:
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"VRAM: {total_mem_gb:.1f} GB")
    print(f"Device arg: {device}")


def main() -> None:
    args = parse_args()
    cfg = merged_config(args)
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    print_environment(args.device)
    print("\nTraining configuration")
    for key in ("model", "epochs", "imgsz", "batch", "fraction", "freeze", "patience", "name"):
        print(f"  {key}: {cfg[key]}")
    print(f"  data: {data_path}")
    print(f"  cache: {args.cache}")
    print(f"  lr0: {args.lr0}")

    model = YOLO(cfg["model"])
    results = model.train(
        data=str(data_path),
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        fraction=cfg["fraction"],
        freeze=cfg["freeze"],
        patience=cfg["patience"],
        project=args.project,
        name=cfg["name"],
        device=args.device,
        workers=args.workers,
        cache=cache_setting(args.cache),
        seed=args.seed,
        deterministic=True,
        amp=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=args.lr0,
        close_mosaic=args.close_mosaic,
        verbose=True,
        plots=True,
        save=True,
        save_period=-1,
        # Small dataset guidance from current Ultralytics docs.
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        translate=0.10,
        scale=0.50,
        degrees=0.0,
        shear=0.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )

    run_dir = Path(results.save_dir)
    best_model = run_dir / "weights" / "best.pt"
    print(f"\nTraining artifacts: {run_dir}")
    print(f"Best checkpoint:   {best_model}")

    metrics = model.val(data=str(data_path), imgsz=cfg["imgsz"], device=args.device)
    print("\nValidation metrics")
    print(f"  mAP50:    {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
