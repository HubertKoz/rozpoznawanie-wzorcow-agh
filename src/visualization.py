# wizualizacja obrazow, masek trimap, bledow segmentacji, krzywych uczenia i porownan
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from . import data as d, metrics as m


#### NAKLADANIE MASEK ####
def blend(base, cond, color, alpha):
    if np.any(cond):
        col = np.asarray(color, dtype=np.float32)
        base[cond] = base[cond] * (1.0 - alpha) + col * alpha


def overlay_trimap(image, trimap, alpha=0.45):
    out = image.astype(np.float32).copy()
    blend(out, trimap == 1, (46, 204, 113), alpha)
    blend(out, trimap == 3, (241, 196, 15), alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def overlay_mask(image, mask, color=(46, 204, 113), alpha=0.45):
    bin_mask = np.asarray(mask) > 0
    out = image.astype(np.float32).copy()
    blend(out, bin_mask, color, alpha)
    res = np.clip(out, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(bin_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(res, contours, -1, color, 2)
    return res


def overlay_errors(image, mask, trimap, alpha=0.50):
    valid = trimap != 3
    gt = (trimap == 1) & valid
    pr = (np.asarray(mask) > 0) & valid

    out = image.astype(np.float32).copy()
    blend(out, pr & gt, (46, 204, 113), alpha)   # TP: zielony
    blend(out, pr & ~gt, (231, 76, 60), alpha)   # FP: czerwony (nadsegmentacja)
    blend(out, ~pr & gt, (52, 152, 219), alpha)  # FN: niebieski (niedosegmentowanie)
    blend(out, trimap == 3, (241, 196, 15), alpha * 0.45)  # trimap=3: przygaszony zolty
    return np.clip(out, 0, 255).astype(np.uint8)


def _save_plot(fig, filename):
    if filename:
        d.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(d.PLOTS_DIR / filename, dpi=120, bbox_inches="tight")


#### SIATKI I WYKRESY ####
def plot_data_examples(records, title="", filename=None):
    items = list(records[:4])
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 7.2))
    if n == 1:
        axes = axes[:, None]
    for col, rec in enumerate(items):
        img = d.load_image(rec)
        tri = d.load_trimap(rec)
        h, w = img.shape[:2]
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"{rec['breed']} ({rec['species']})\n{w}x{h}", fontsize=9)
        axes[1, col].imshow(overlay_trimap(img, tri))
        axes[1, col].set_title("trimap: zielony=pet, zolty=3", fontsize=8)
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    _save_plot(fig, filename)
    return fig


def plot_errors(record_map, df_errors, model, split="test", kind="oversegmentation", n=4, filename=None):
    rows = df_errors.head(n).reset_index(drop=True)
    k = len(rows)
    fig, axes = plt.subplots(k, 3, figsize=(12, 3.6 * k))
    if k == 1:
        axes = axes[None, :]
    for i, row in rows.iterrows():
        rec = record_map[row["id"]]
        img = d.load_image(rec)
        tri = d.load_trimap(rec)
        pred = d.load_mask(d.mask_path(model, row["id"], split))

        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{rec['breed']} ({row['id']})", fontsize=9)
        axes[i, 1].imshow(overlay_trimap(img, tri))
        axes[i, 1].set_title("referencja (trimap)", fontsize=9)
        axes[i, 2].imshow(overlay_errors(img, pred, tri))
        axes[i, 2].set_title(f"IoU={row['iou']:.3f}, Dice={row['dice']:.3f}", fontsize=9)
        for j in range(3):
            axes[i, j].axis("off")

    legend = [
        mpatches.Patch(color=(46 / 255, 204 / 255, 113 / 255), label="TP"),
        mpatches.Patch(color=(231 / 255, 76 / 255, 60 / 255), label="FP (nadsegmentacja)"),
        mpatches.Patch(color=(52 / 255, 152 / 255, 219 / 255), label="FN (niedosegmentowanie)"),
        mpatches.Patch(color=(241 / 255, 196 / 255, 15 / 255), label="trimap=3 (pomijane)"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"{model} - {kind} ({split})", fontsize=12, y=1.02)
    fig.tight_layout()
    _save_plot(fig, filename)
    return fig


def plot_comparison(records, models, split="test", labels=None, filename=None):
    items = list(records)
    names = labels if labels else models
    fig, axes = plt.subplots(len(items), 2 + len(models), figsize=(3.2 * (2 + len(models)), 3.2 * len(items)))
    if len(items) == 1:
        axes = axes[None, :]

    for i, rec in enumerate(items):
        img = d.load_image(rec)
        tri = d.load_trimap(rec)
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"{rec['breed']}\n({rec['species']})", fontsize=8)
        axes[i, 1].imshow(overlay_trimap(img, tri))
        axes[i, 1].set_title("GT (trimap)", fontsize=8)
        axes[i, 0].axis("off")
        axes[i, 1].axis("off")

        for j, (mod, name) in enumerate(zip(models, names)):
            pred = d.load_mask(d.mask_path(mod, rec["id"], split))
            res = m.compute_image_metrics(pred, tri)
            axes[i, 2 + j].imshow(overlay_mask(img, pred))
            axes[i, 2 + j].set_title(f"{name}\nIoU={res['iou']:.3f}", fontsize=8)
            axes[i, 2 + j].axis("off")

    fig.tight_layout()
    _save_plot(fig, filename)
    return fig


def plot_training_curves(history, filename=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = history["epoch"]
    best_epoch = history.loc[history["val_iou"].idxmax(), "epoch"]

    ax1.plot(epochs, history["train_loss"], marker="o", markersize=4, label="strata train")
    ax1.set_title("Strata treningowa (CE bez trimap=3)")
    ax1.set_xlabel("epoka")
    ax1.set_ylabel("strata")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["val_iou"], marker="o", markersize=4, label="IoU val")
    ax2.plot(epochs, history["val_dice"], marker="s", markersize=4, label="Dice val")
    ax2.axvline(best_epoch, color="gray", linestyle="--", label=f"najlepsza epoka {int(best_epoch)}")
    ax2.set_title("Walidacja (oryginalny rozmiar)")
    ax2.set_xlabel("epoka")
    ax2.set_ylabel("wynik")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    _save_plot(fig, filename)
    return fig


def plot_metric_bars(table, filename=None):
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    x = np.arange(len(table))
    w = 0.36
    b1 = ax.bar(x - w / 2, table["iou_mean"], width=w, label="IoU (srednia)")
    b2 = ax.bar(x + w / 2, table["dice_mean"], width=w, label="Dice (srednia)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(table["model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("wartosc metryki")
    ax.set_title("Porownanie modeli na tescie (bez trimap=3)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save_plot(fig, filename)
    return fig
