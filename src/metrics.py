# metryki segmentacji (IoU, Dice bez trimap=3), zapis wynikow, wybor bledow i pomiar FPS
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from . import data as d


#### JSON ####
def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


#### METRYKI ####
def compute_image_metrics(mask, trimap):
    pred = np.asarray(mask)
    tri = np.asarray(trimap)
    if pred.shape[:2] != tri.shape[:2]:
        raise ValueError(f"niezgodny rozmiar maski {pred.shape[:2]} vs trimap {tri.shape[:2]}")

    # piksele trimap == 3 przy granicy pomijamy zgodnie z instrukcja
    valid = tri != 3
    gt = (tri == 1) & valid
    pr = (pred > 0) & valid

    tp = int(np.logical_and(pr, gt).sum())
    fp = int(np.logical_and(pr, ~gt).sum())
    fn = int(np.logical_and(~pr, gt).sum())

    iou_den = tp + fp + fn
    dice_den = 2 * tp + fp + fn
    gt_area = tp + fn
    pred_area = tp + fp
    valid_area = int(valid.sum())
    return {
        "iou": float(tp / iou_den if iou_den > 0 else 1.0),
        "dice": float((2 * tp) / dice_den if dice_den > 0 else 1.0),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "overseg": float(fp / max(valid_area, 1)),
        "underseg": float(fn / max(valid_area, 1)),
        "gt_frac": float(gt_area / max(valid_area, 1)),
        "pred_frac": float(pred_area / max(valid_area, 1)),
    }


#### EWALUACJA ####
def summarize(df, model, split):
    return {
        "model": model,
        "split": split,
        "n": int(len(df)),
        "iou_mean": float(df["iou"].mean()),
        "iou_std": float(df["iou"].std(ddof=1)) if len(df) > 1 else 0.0,
        "iou_median": float(df["iou"].median()),
        "dice_mean": float(df["dice"].mean()),
        "dice_std": float(df["dice"].std(ddof=1)) if len(df) > 1 else 0.0,
        "dice_median": float(df["dice"].median()),
        "overseg_mean": float(df["overseg"].mean()),
        "underseg_mean": float(df["underseg"].mean()),
    }


def evaluate_masks(records, model, split="test"):
    rows = []
    for rec in records:
        pred = d.load_mask(d.mask_path(model, rec["id"], split))
        metrics = compute_image_metrics(pred, d.load_trimap(rec))
        rows.append({"id": rec["id"], "breed": rec["breed"], "species": rec["species"], **metrics})
    df = pd.DataFrame(rows)
    return df, summarize(df, model, split)


def save_results(df, summary, model, split="test"):
    save_json(d.OUTPUTS_DIR / f"results_{model}_{split}.json", summary)
    if df is not None:
        df.to_csv(d.OUTPUTS_DIR / f"images_{model}_{split}.csv", index=False)


def load_results(records, model, split="test"):
    json_file = d.OUTPUTS_DIR / f"results_{model}_{split}.json"
    csv_file = d.OUTPUTS_DIR / f"images_{model}_{split}.csv"
    if csv_file.exists():
        df = pd.read_csv(csv_file)
    elif d.masks_ready(records, model, split):
        df, _ = evaluate_masks(records, model, split)
        df.to_csv(csv_file, index=False)
    else:
        return None, None

    if json_file.exists():
        summary = load_json(json_file)
    else:
        summary = summarize(df, model, split)
        save_json(json_file, summary)
    return df, summary


#### BLEDY I CZAS ####
def select_errors(df, n_over=4, n_under=4, iou_thresh=0.6):
    # wybieramy czytelne przyklady z wyrazna przewaga FP (nadsegmentacja) lub FN (niedosegmentowanie)
    base = df[df["gt_frac"] > 0.01] if "gt_frac" in df.columns else df
    if len(base) < max(n_over, n_under):
        base = df

    over = base[(base["iou"] < iou_thresh) & (base["fp"] > 2 * base["fn"])].sort_values("overseg", ascending=False)
    if len(over) < n_over:
        over = base[base["fp"] > 2 * base["fn"]].sort_values("overseg", ascending=False)
    if len(over) < n_over:
        over = base.sort_values("overseg", ascending=False)

    under = base[(base["iou"] < iou_thresh) & (base["fn"] > 2 * base["fp"])].sort_values("underseg", ascending=False)
    if len(under) < n_under:
        under = base[base["fn"] > 2 * base["fp"]].sort_values("underseg", ascending=False)
    if len(under) < n_under:
        under = base.sort_values("underseg", ascending=False)

    return over.head(n_over).reset_index(drop=True), under.head(n_under).reset_index(drop=True)


def measure_fps(fn, images, n=50, warmup=3, sync_cuda=False):
    sample = list(images[:n])
    if not sample:
        return 0.0
    for img in sample[:min(warmup, len(sample))]:
        fn(img)
    if sync_cuda:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    t0 = time.perf_counter()
    for img in sample:
        fn(img)
    if sync_cuda:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return float(len(sample) / elapsed) if elapsed > 0 else 0.0
