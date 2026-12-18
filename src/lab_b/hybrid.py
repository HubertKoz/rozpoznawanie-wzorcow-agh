# hybrydowy postprocessing masek sieci: morfologia, skladowe spojne i GrabCut
import cv2
import joblib
import numpy as np
import pandas as pd

from .. import data as d, metrics as m
from ..lab_a.features import resize_max_side, clean_mask


#### MORFOLOGIA I SKLADOWE ####
def hybrid_morphology(mask_or_prob, thresh=None, open_k=3, close_k=7, fill_holes=True,
                      mode="all_large", min_area_frac=0.01):
    if thresh is not None:
        mask = np.asarray(mask_or_prob) >= thresh
    else:
        mask = np.asarray(mask_or_prob) > 0
    return clean_mask(mask, open_k=open_k, close_k=close_k, fill_holes=fill_holes,
                      mode=mode, min_area_frac=min_area_frac)


#### GRABCUT ####
def hybrid_grabcut(image, prob_map, fg_thresh=0.85, bg_thresh=0.10, pr_fg_thresh=0.50,
                   iters=3, max_side=320, open_k=3, close_k=5, fill_holes=True,
                   min_area_frac=0.005):
    probs = np.asarray(prob_map, dtype=np.float32)
    fg_frac = float((probs >= pr_fg_thresh).mean())
    if fg_frac < 0.005 or fg_frac > 0.98:
        return hybrid_morphology(probs >= pr_fg_thresh, open_k=open_k, close_k=close_k,
                                 fill_holes=fill_holes, mode="all_large", min_area_frac=min_area_frac)

    h, w = image.shape[:2]
    small_img = resize_max_side(image, max_side)
    small_prob = resize_max_side(probs, max_side)

    # inicjalizacja GrabCut z mapa prawdopodobienstwa
    gc_mask = np.full(small_prob.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[small_prob <= bg_thresh] = cv2.GC_BGD
    gc_mask[small_prob >= fg_thresh] = cv2.GC_FGD
    gc_mask[(small_prob >= pr_fg_thresh) & (small_prob < fg_thresh)] = cv2.GC_PR_FGD

    fg = small_prob >= pr_fg_thresh
    n_fg = int(np.isin(gc_mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).sum())
    n_bg = int(np.isin(gc_mask, [cv2.GC_BGD, cv2.GC_PR_BGD]).sum())
    if n_fg >= 25 and n_bg >= 25:
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(np.ascontiguousarray(small_img), gc_mask, None, bgd_model, fgd_model,
                        int(iters), cv2.GC_INIT_WITH_MASK)
            fg = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        except cv2.error:
            pass

    if fg.shape[:2] != (h, w):
        fg = cv2.resize(fg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        fg = fg.astype(bool)
    return hybrid_morphology(fg, open_k=open_k, close_k=close_k, fill_holes=fill_holes,
                             mode="all_large", min_area_frac=min_area_frac)


#### EWALUACJA ####
def _apply_hybrid(rec, hybrid_mode, params, source_model, target_model, split, save_masks):
    if hybrid_mode == "morphology":
        prob_file = d.prob_path(source_model, rec["id"], split)
        if prob_file.exists():
            mask = hybrid_morphology(d.load_prob(prob_file), **params)
        else:
            # bez mapy prawd pracujemy na masce binarnej, prog jest zbedny
            no_thresh = {k: v for k, v in params.items() if k != "thresh"}
            src_mask = d.load_mask(d.mask_path(source_model, rec["id"], split))
            mask = hybrid_morphology(src_mask, **no_thresh)
    elif hybrid_mode == "grabcut":
        img = d.load_image(rec)
        prob_map = d.load_prob(d.prob_path(source_model, rec["id"], split))
        mask = hybrid_grabcut(img, prob_map, **params)
    else:
        raise ValueError(f"nieznany tryb hybrydy: {hybrid_mode}")

    trimap = d.load_trimap(rec)
    metrics = m.compute_image_metrics(mask, trimap)
    if save_masks:
        d.save_mask(mask, d.mask_path(target_model, rec["id"], split))
    return {"id": rec["id"], "breed": rec["breed"], "species": rec["species"], **metrics}


def run_hybrid(records, hybrid_mode, params, source_model="b_pretrained",
               target_model="b_hybrid", split="val", save_masks=False, n_jobs=-1):
    params = {} if params is None else params
    rows = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(
        joblib.delayed(_apply_hybrid)(rec, hybrid_mode, params, source_model,
                                      target_model, split, save_masks)
        for rec in records
    )
    df = pd.DataFrame(rows)
    return df, m.summarize(df, target_model, split)


def tune_hybrid(val_records, variants, source_model="b_pretrained", target_model="b_hybrid"):
    rows = []
    best = None
    for variant in variants:
        name = variant["name"]
        mode = variant["mode"]
        params = variant.get("params", {})
        _, summary = run_hybrid(val_records, mode, params, source_model=source_model,
                                target_model=target_model, split="val", save_masks=False)
        rows.append({
            "name": name,
            "mode": mode,
            "iou_mean": summary["iou_mean"],
            "dice_mean": summary["dice_mean"],
            "overseg_mean": summary["overseg_mean"],
            "underseg_mean": summary["underseg_mean"],
        })
        if best is None or summary["iou_mean"] > best["iou_mean"]:
            best = {"mode": mode, "params": params, "iou_mean": summary["iou_mean"]}

    best_mode = best["mode"]
    best_params = best["params"]
    val_df, val_summary = run_hybrid(val_records, best_mode, best_params,
                                     source_model=source_model,
                                     target_model=target_model, split="val",
                                     save_masks=True)
    m.save_json(d.OUTPUTS_DIR / f"params_{target_model}.json", {
        "model": target_model,
        "source": source_model,
        "mode": best_mode,
        "params": best_params,
        "val_iou": val_summary["iou_mean"],
        "val_dice": val_summary["dice_mean"],
    })
    m.save_results(val_df, val_summary, target_model, "val")
    return pd.DataFrame(rows), best_mode, best_params, val_summary
