"""Colab experiment entry point.

Run order:
  1. train the detector per seed
  2. generate XAI attribution maps for eligible test samples
  3. compute FEP / RAME-F metrics against the reference masks
  4. produce deletion/insertion perturbation curves

Outputs are written to --out (default: ./outputs) so existing CSVs in
02_raw_data are never modified.
"""
from __future__ import annotations
import argparse
import json
import csv
import time
from pathlib import Path
import numpy as np
import torch

from src import config
from src.data import read_manifest, eligible_manipulated, load_mask, asset_path
from src.model import train_one_seed, infer, ManipulationDataset
from src.xai import generate
from src.metrics import score_map, resize_map_and_mask
from src.perturbation import perturbation_curve
from torch.utils.data import DataLoader
from torchvision import transforms as T
from PIL import Image


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _save_arrays(out: Path, arrays: dict):
    (out / "arrays").mkdir(parents=True, exist_ok=True)
    for name, arr in arrays.items():
        np.save(out / "arrays" / f"{name}.npy", np.asarray(arr, dtype=np.float32), allow_pickle=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=config.DATA_DIR)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seeds", nargs="*", type=int, default=config.SEEDS)
    ap.add_argument("--limit", type=int, default=None, help="cap eligible test samples")
    ap.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    ap.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=config.USE_AMP)
    args = ap.parse_args()

    device = _device(args.device)
    amp = args.amp and device.type == "cuda"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device} amp={amp} workers={args.workers} out={out}")

    rows = read_manifest(args.data)
    eligible = eligible_manipulated(rows)
    # Keep only test samples for attribution/metrics (train/val are for training).
    test_eligible = [r for r in eligible if r.get("split") == "test"]
    if args.limit:
        test_eligible = test_eligible[: args.limit]
    print(f"manifest rows={len(rows)} eligible={len(eligible)} test_eligible={len(test_eligible)}")

    metric_rows, map_rows, curve_rows, run_rows = [], [], [], []
    saved = {"metric": 0, "map": 0, "curve": 0, "run": 0}
    for seed in args.seeds:
        t0 = time.perf_counter()
        rec = train_one_seed(rows, args.data, device, seed, out, epochs=args.epochs,
                             amp=amp, workers=args.workers)
        model = rec["model"]
        print(f"[{seed}] trained: best_auc={rec['best_validation_auc']:.4f} "
              f"epoch={rec['selected_epoch']} ({time.perf_counter()-t0:.1f}s)")
        run_rows.append({k: rec[k] for k in ("run_id", "seed", "checkpoint_path",
                                              "selected_epoch", "best_validation_auc")})

        # Predictions + attribution on the test split.
        ds = ManipulationDataset(rows, args.data, "test")
        loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=args.workers, pin_memory=(device.type == "cuda"),
                            persistent_workers=args.workers > 0)
        for xb, yb, ids in loader:
            xb = xb.to(device)
            probs = infer(model, xb, amp=amp)
            for i, sid in enumerate(ids):
                meta = next(r for r in rows if r["sample_id"] == sid)
                if meta.get("fef_eligible") != "1":
                    continue
                x = xb[i: i + 1]
                for j, method in enumerate(config.METHODS):
                    mid = f"{rec['run_id']}_{sid[:20]}_M{j}"
                    try:
                        m = generate(model, x, method)
                        pos = m["positive"]
                    except Exception as e:  # record failure, keep going
                        map_rows.append({"map_id": mid, "sample_id": sid, "run_id": rec["run_id"],
                                         "method": method, "status": "failed", "error": repr(e)})
                        continue
                    # Resize the map to the mask grid for metrics.
                    mask = load_mask(args.data, meta["mask_path"])
                    try:
                        a_res, m_res = resize_map_and_mask(pos, mask, mask.shape[0])
                        sc = score_map(a_res, m_res, config.FEF_THRESHOLD, config.RAME_GRID)
                    except Exception as e:
                        sc = {"error": repr(e)}
                    map_rows.append({"map_id": mid, "sample_id": sid, "run_id": rec["run_id"],
                                     "method": method, "status": "valid", "shape": pos.shape})
                    metric_rows.append({"map_id": mid, "sample_id": sid, "run_id": rec["run_id"],
                                        "method": method, "dataset": meta.get("dataset_name", ""),
                                        "source_group_id": meta.get("source_group_id", ""),
                                        **sc})
                    if pos.ndim == 2 and pos.shape[0] in (7, 224):
                        curve_rows.append({"map_id": mid, "run_id": rec["run_id"],
                                           "method": method,
                                           "curve": perturbation_curve(model, x, pos, device)})

        # Flush after every seed so an interrupted session keeps finished work.
        _append_csv(out / "detector_runs.csv", RUN_FIELDS, run_rows[saved["run"]:])
        _append_csv(out / "explanation_maps.csv", MAP_FIELDS, map_rows[saved["map"]:])
        _append_csv(out / "per_map_metrics.csv", METRIC_FIELDS, metric_rows[saved["metric"]:])
        (out / "perturbation_curves.json").write_text(json.dumps(curve_rows, indent=2))
        saved = {"run": len(run_rows), "map": len(map_rows),
                 "metric": len(metric_rows), "curve": len(curve_rows)}
        print(f"[{seed}] flushed: {len(map_rows)} maps, {len(metric_rows)} metric rows")

    print(f"done: {len(run_rows)} runs, {len(map_rows)} maps, {len(metric_rows)} metric rows")


RUN_FIELDS = ["run_id", "seed", "checkpoint_path", "selected_epoch", "best_validation_auc"]
MAP_FIELDS = ["map_id", "sample_id", "run_id", "method", "status", "shape", "error"]
METRIC_FIELDS = ["map_id", "sample_id", "run_id", "method", "dataset", "source_group_id",
                 "A", "C", "P", "K0", "FEF", "IoU", "Dice", "TP", "FP", "FN", "components",
                 "soft_coverage", "soft_suppression", "reference_coherence", "ramef", "error"]


def _append_csv(path: Path, fields: list[str], rows: list[dict]):
    if not rows:
        return
    new = not path.exists()
    with path.open("a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
