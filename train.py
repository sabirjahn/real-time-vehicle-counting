"""
Hardware-adaptive YOLO trainer.

Probes whatever machine it runs on (GPU count + VRAM, CPU cores, RAM) and picks
batch size, dataloader workers, caching strategy, AMP and multi-GPU layout to use
the full power of that PC. No hand-tuning needed when you move to a stronger box.

Usage on the training PC:
    pip install ultralytics
    python train.py
    # override anything:
    python train.py --model yolo26n.pt --epochs 200 --imgsz 640 --batch -1
"""

import argparse
import os
import sys

import psutil
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "cars cars cars.yolo26", "data.yaml")


def detect_hardware():
    info = {
        "cpu_logical": os.cpu_count() or 1,
        "cpu_physical": psutil.cpu_count(logical=False) or (os.cpu_count() or 1),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "cuda": torch.cuda.is_available(),
        "n_gpu": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "mps": getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available(),
        "gpus": [],
    }
    for i in range(info["n_gpu"]):
        p = torch.cuda.get_device_properties(i)
        info["gpus"].append({"name": p.name, "vram_gb": round(p.total_memory / 1e9, 1)})
    return info


def pick_device(hw):
    if hw["n_gpu"] >= 1:
        return ",".join(str(i) for i in range(hw["n_gpu"]))  # "0" or "0,1,2,3"
    if hw["mps"]:
        return "mps"
    return "cpu"


def pick_workers(hw):
    # ~all logical cores feeding the GPUs, but leave 1 for the main process.
    # Ultralytics treats workers as per-GPU, so divide across GPUs.
    n_gpu = max(hw["n_gpu"], 1)
    per = max(2, (hw["cpu_logical"] - 1) // n_gpu)
    return min(per, 16)  # diminishing returns past ~16/worker group


def pick_batch(hw, args):
    if args.batch is not None:
        return args.batch
    if hw["n_gpu"] >= 1:
        return -1  # Ultralytics AutoBatch -> fills ~60% VRAM automatically
    return 16  # sane CPU/MPS default


def pick_cache(hw):
    # RAM-cache the dataset if there's clearly enough headroom, else disk-cache.
    # ~608 train imgs is small; RAM cache is a big speedup when memory allows.
    if hw["ram_gb"] >= 16:
        return "ram"
    if hw["ram_gb"] >= 8:
        return "disk"
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=None, help="override; -1 = auto")
    ap.add_argument("--name", default="cars_yolo26n")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        sys.exit(f"data.yaml not found: {args.data}")

    hw = detect_hardware()
    device = pick_device(hw)
    workers = pick_workers(hw)
    batch = pick_batch(hw, args)
    cache = pick_cache(hw)

    # Speed knobs that are safe on modern hardware.
    if hw["cuda"]:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print("=" * 60)
    print(f"CPU: {hw['cpu_physical']} cores / {hw['cpu_logical']} threads | RAM: {hw['ram_gb']} GB")
    if hw["gpus"]:
        for i, g in enumerate(hw["gpus"]):
            print(f"GPU {i}: {g['name']} ({g['vram_gb']} GB)")
    else:
        print("GPU: none (using {})".format(device))
    print(f"-> device={device}  batch={batch}  workers={workers}  cache={cache}")
    print("=" * 60)

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=workers,
        cache=cache,
        amp=True,                 # mixed precision: ~2x throughput on GPU
        cos_lr=True,              # cosine LR schedule
        patience=30,              # early stop if val stops improving
        optimizer="auto",         # ultralytics picks SGD/AdamW + lr for you
        close_mosaic=10,          # disable mosaic last 10 epochs for clean convergence
        plots=True,
        name=args.name,
        resume=args.resume,
        # Built-in online augmentation (runs every epoch on top of your offline aug):
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.5,
        fliplr=0.5, mosaic=1.0, mixup=0.1,
    )

    # Final validation + export.
    metrics = model.val(data=args.data, device=device)
    print(f"\nmAP50-95: {metrics.box.map:.4f} | mAP50: {metrics.box.map50:.4f}")
    print(f"Best weights: runs/detect/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
