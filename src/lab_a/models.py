# modele klasyczne segmentacji: elipsa, GrabCut z ramka i ulepszony, ocena i strojenie
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .. import data as d, metrics as m
from . import features as feat


#### POMOCNICZE ####
def _rect_box(w, h, margin):
    x = max(1, int(w * margin))
    y = max(1, int(h * margin))
    x = min(x, max(1, w - 2))
    y = min(y, max(1, h - 2))
    rw = min(max(2, w - 2 * x), max(1, w - x - 1))
    rh = min(max(2, h - 2 * y), max(1, h - y - 1))
    return x, y, rw, rh


def _grabcut_rect(bgr, margin, iters):
    h, w = bgr.shape[:2]
    x, y, rw, rh = _rect_box(w, h, margin)
    gc = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc, (x, y, rw, rh), bgd_model, fgd_model, int(iters), cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        # gdy GrabCut zawiedzie, zostaje sam prostokat
        gc[:] = cv2.GC_BGD
        gc[y:y + rh, x:x + rw] = cv2.GC_FGD
    return (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)


def _prepare_image(image, max_side=256, color_space="lab", bilateral=True, clahe=False):
    small = feat.resize_max_side(image, max_side)
    if bilateral:
        small = cv2.bilateralFilter(small, 7, 40, 40)
    if clahe:
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[..., 0] = cl.apply(lab[..., 0])
        small = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    img = cv2.cvtColor(small, cv2.COLOR_RGB2LAB) if color_space == "lab" else cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    return small, img


def _grabcut_saliency(small, img, margin, q_fg, q_bg, iters, w_color, w_texture, w_center, core_r):
    h, w = img.shape[:2]
    sal = feat.saliency_map(small, border_frac=max(margin, 0.06),
                            w_color=w_color, w_texture=w_texture, w_center=w_center)
    gc = np.full((h, w), cv2.GC_PR_FGD, np.uint8)
    # miekko oznaczamy tlo z mapy istotnosci i twardo tylko cienki brzeg
    gc[sal <= np.quantile(sal, q_bg)] = cv2.GC_PR_BGD
    gc[feat.border_mask(h, w, margin)] = cv2.GC_BGD
    if q_fg < 1.0:
        core = segment_ellipse(small, rx=core_r, ry=core_r)
        gc[core & (sal >= np.quantile(sal, q_fg))] = cv2.GC_FGD

    n_fg = int(((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).sum())
    n_bg = int(((gc == cv2.GC_BGD) | (gc == cv2.GC_PR_BGD)).sum())
    if n_fg < 25 or n_bg < 25:
        return None
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bgd_model, fgd_model, int(iters), cv2.GC_INIT_WITH_MASK)
        return (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    except cv2.error:
        return None


#### SEGMENTACJA ####
def segment_ellipse(image, rx=0.38, ry=0.40):
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    ax, ay = max(rx * w, 1.0), max(ry * h, 1.0)
    return ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2 <= 1.0


def segment_grabcut_rect(image, margin=0.05, iters=3, max_side=256):
    orig_h, orig_w = image.shape[:2]
    small = feat.resize_max_side(image, max_side)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    mask = _grabcut_rect(bgr, margin, iters)
    return cv2.resize(mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0


def segment_grabcut_improved(image, margin=0.02, q_fg=0.85, q_bg=0.25, iters=3,
                             max_side=256, color_space="lab", bilateral=True, clahe=False,
                             rect_stage=True, rescue_min=0.03, rescue_max=0.90,
                             core_r=0.22, w_color=0.65, w_texture=0.20, w_center=0.25,
                             open_k=3, close_k=7, fill_holes=True,
                             mode="dominant", min_area_frac=0.02):
    orig_h, orig_w = image.shape[:2]
    small, img = _prepare_image(image, max_side, color_space, bilateral, clahe)

    if rect_stage:
        mask = _grabcut_rect(img, margin, iters)
        if mask.mean() < rescue_min or mask.mean() > rescue_max:
            m2 = _grabcut_saliency(small, img, margin, q_fg, q_bg, int(iters) + 2,
                                   w_color, w_texture, w_center, core_r)
            if m2 is not None and rescue_min <= m2.mean() <= rescue_max:
                mask = m2
            else:
                mask = segment_ellipse(small)
    else:
        mask = _grabcut_saliency(small, img, margin, q_fg, q_bg, iters,
                                 w_color, w_texture, w_center, core_r)
        if mask is None or mask.mean() < rescue_min or mask.mean() > rescue_max:
            mask = _grabcut_rect(img, max(margin, 0.03), iters)
            if mask.mean() < rescue_min or mask.mean() > rescue_max:
                mask = segment_ellipse(small)

    mask = feat.clean_mask(mask, open_k=open_k, close_k=close_k, fill_holes=fill_holes,
                           mode=mode, min_area_frac=min_area_frac)
    return cv2.resize(mask.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0


#### EWALUACJA ####
def _eval_image(rec, fn, params, model_name, split, save_masks):
    img = d.load_image(rec)
    tri = d.load_trimap(rec)
    mask = fn(img, **params)
    metrics = m.compute_image_metrics(mask, tri)
    if save_masks:
        d.save_mask(mask, d.mask_path(model_name, rec["id"], split))
    return {"id": rec["id"], "breed": rec["breed"], "species": rec["species"], **metrics}


def run_classical(records, fn, params, model=None, split="val", save_masks=False, n_jobs=-1):
    name = model or fn.__name__
    rows = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_eval_image)(rec, fn, params, name, split, save_masks) for rec in records
    )
    df = pd.DataFrame(rows)
    return df, m.summarize(df, name, split)


#### STROJENIE ####
def _to_python(val):
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    return val


def _clean_params(params, template=None):
    out = {}
    for k, v in params.items():
        if template is not None and k in template:
            tmpl = template[k]
            if isinstance(tmpl, (bool, np.bool_)):
                out[k] = bool(v)
                continue
            if isinstance(tmpl, (int, np.integer)):
                out[k] = int(round(float(v)))
                continue
            if isinstance(tmpl, (float, np.floating)):
                out[k] = float(v)
                continue
        out[k] = _to_python(v)
    return out


def tune_classical(val_records, fn, grid, model, n_screen=200, top_k=3):
    template = grid[0]
    screen_records = list(val_records[:n_screen])
    rows = []
    for par in grid:
        _, s = run_classical(screen_records, fn, par, model=model, split="val_screen")
        rows.append({**par, "iou_mean": s["iou_mean"], "dice_mean": s["dice_mean"], "n": s["n"]})
    screen_df = pd.DataFrame(rows).sort_values("iou_mean", ascending=False).reset_index(drop=True)

    cols = list(template.keys())
    top_configs = screen_df.head(top_k)[cols].to_dict("records")
    full_rows = []
    for row in top_configs:
        par = _clean_params({k: row[k] for k in cols}, template=template)
        _, s = run_classical(val_records, fn, par, model=model, split="val")
        full_rows.append({**par, "iou_mean": s["iou_mean"], "iou_std": s["iou_std"],
                          "dice_mean": s["dice_mean"], "n": s["n"]})
    full_df = pd.DataFrame(full_rows).sort_values("iou_mean", ascending=False).reset_index(drop=True)
    best_params = _clean_params({k: full_df.iloc[0][k] for k in cols}, template=template)

    val_df, val_summary = run_classical(val_records, fn, best_params, model=model,
                                        split="val", save_masks=True)
    m.save_json(d.OUTPUTS_DIR / f"params_{model}.json",
                {"model": model, "params": best_params, "split": "val", "val_iou": val_summary["iou_mean"]})
    m.save_results(val_df, val_summary, model, "val")
    return screen_df, full_df, best_params, val_summary
