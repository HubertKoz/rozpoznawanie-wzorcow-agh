# cechy klasyczne: skalowanie, mapa istotnosci i czyszczenie maski
import cv2
import numpy as np
from scipy import ndimage


#### POMOCNICZE ####
def resize_max_side(image, max_side=256):
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return image
    scale = max_side / max(h, w)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)


def normalize_percentiles(arr, low=5, high=95):
    p1, p2 = np.percentile(arr, [low, high])
    if p2 - p1 < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - p1) / (p2 - p1), 0.0, 1.0).astype(np.float32)


def border_mask(h, w, frac):
    bx = max(1, int(round(w * frac)))
    by = max(1, int(round(h * frac)))
    mask = np.zeros((h, w), dtype=bool)
    mask[:by, :] = True
    mask[h - by:, :] = True
    mask[:, :bx] = True
    mask[:, w - bx:] = True
    return mask


#### MAPA ISTOTNOSCI ####
def saliency_map(image, border_frac=0.08, w_color=0.60, w_texture=0.25, w_center=0.15):
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = border_mask(h, w, border_frac)
    pixels = np.ascontiguousarray(lab[border].reshape(-1, 3), dtype=np.float32)

    # kolor: odleglosc od centroidow k-means tla pobranych z ramki brzegowej
    uniq = np.unique(pixels, axis=0)
    if len(uniq) >= 3:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, _, centers = cv2.kmeans(pixels, 3, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        centers = np.asarray(centers, dtype=np.float32)
        if not np.all(np.isfinite(centers)):
            centers = uniq
    else:
        centers = uniq
    dist = np.full((h, w), np.inf, dtype=np.float32)
    if len(centers) == 0:
        dist[:] = 0.0
    for c in centers:
        d2 = np.sum((lab - c.reshape(1, 1, 3)) ** 2, axis=2)
        dist = np.minimum(dist, d2)
    color = normalize_percentiles(np.sqrt(dist))

    # tekstura: lokalne std luminancji w oknie 9x9 i wygladzony gradient Sobela
    lum = lab[..., 0]
    mean = cv2.blur(lum, (9, 9))
    mean2 = cv2.blur(lum * lum, (9, 9))
    local_std = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (9, 9), 2.0)
    std_n = normalize_percentiles(local_std)
    grad_n = normalize_percentiles(grad)
    texture = normalize_percentiles(0.5 * std_n + 0.5 * grad_n)

    # lagodna waga centralna: gauss sigma=0.45 we wspolrzednych [-1, 1]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    center = np.exp(-(xs * xs + ys * ys) / (2.0 * 0.45 * 0.45)).astype(np.float32)

    w_ct = max(w_color + w_texture, 1e-6)
    base = (w_color * color + w_texture * texture) / w_ct
    out = base * ((1.0 - w_center) + w_center * center)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


#### CZYSZCZENIE MASKI ####
def clean_mask(mask, open_k=3, close_k=7, fill_holes=True, mode="dominant", min_area_frac=0.02):
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if open_k and open_k > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_k), int(open_k)))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    if close_k and close_k > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(close_k), int(close_k)))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    if fill_holes:
        m = ndimage.binary_fill_holes(m > 0).astype(np.uint8)

    h, w = m.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    min_area = min_area_frac * h * w
    all_ids = list(range(1, num_labels))
    candidates = [i for i in all_ids if areas[i - 1] >= min_area]
    if not candidates:
        # jesli prog wytnal wszystko, zostaje najwieksza skladowa
        return labels == all_ids[int(np.argmax(areas))]

    if mode == "all_large":
        return np.isin(labels, candidates)
    if mode == "largest":
        return labels == candidates[int(np.argmax([areas[i - 1] for i in candidates]))]

    # ocena skladowych: pole * (0.4 + 0.6 * bliskosc srodka)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    half_diag = max(np.hypot(cx, cy), 1e-6)
    scores = []
    for i in candidates:
        dist = np.hypot(centroids[i][0] - cx, centroids[i][1] - cy)
        closeness = max(0.0, 1.0 - dist / half_diag)
        scores.append(areas[i - 1] * (0.4 + 0.6 * closeness))
    best = candidates[int(np.argmax(scores))]
    if mode == "main_center":
        return labels == best
    # dominant: glowna + pozostale duze (>= 0.25 pola glownej)
    thresh = 0.25 * areas[best - 1]
    keep = [i for i in candidates if areas[i - 1] >= thresh]
    if best not in keep:
        keep.append(best)
    return np.isin(labels, keep)
