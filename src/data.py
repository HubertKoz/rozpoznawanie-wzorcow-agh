# wczytywanie danych Oxford-IIIT Pet, wspolny podzial train/val/test oraz obsluga masek
from pathlib import Path
import json

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision.datasets import OxfordIIITPet


#### SCIEZKI ####
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PET_DIR = DATA_DIR / "oxford-iiit-pet"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MASKS_DIR = OUTPUTS_DIR / "masks"
MODELS_DIR = OUTPUTS_DIR / "models"
PLOTS_DIR = ROOT_DIR / "plots"


#### POBIERANIE I LISTY ####
def download_dataset(download=True):
    # pobiera oficjalny Oxford-IIIT Pet z weryfikacja md5 przez torchvision
    OxfordIIITPet(root=DATA_DIR, split="trainval", target_types="segmentation", download=download)
    return PET_DIR


def read_list(path):
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        image_id, class_id, species_id = fields[0], int(fields[1]), int(fields[2])
        records.append({
            "id": image_id,
            "breed": image_id.rsplit("_", 1)[0],
            "class_id": class_id,
            "species": "cat" if species_id == 1 else "dog",
            "image": f"images/{image_id}.jpg",
            "trimap": f"annotations/trimaps/{image_id}.png",
        })
    return sorted(records, key=lambda rec: rec["id"])


#### PODZIAL ####
def make_splits(seed=42, val_ratio=0.2, force=False):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    split_file = OUTPUTS_DIR / "splits.json"
    if split_file.exists() and not force:
        split_data = json.loads(split_file.read_text(encoding="utf-8-sig"))
        if split_data.get("seed") == seed and split_data.get("val_ratio") == val_ratio:
            return split_data

    download_dataset(download=True)
    trainval = read_list(PET_DIR / "annotations" / "trainval.txt")
    test = read_list(PET_DIR / "annotations" / "test.txt")

    train, val = train_test_split(
        trainval, test_size=val_ratio, random_state=seed,
        stratify=[rec["class_id"] for rec in trainval],
    )

    assert len(train) == 2944 and len(val) == 736 and len(test) == 3669
    all_ids = [rec["id"] for part in (train, val, test) for rec in part]
    assert len(all_ids) == len(set(all_ids)), "zduplikowane id miedzy podzialami"

    split_data = {"seed": seed, "val_ratio": val_ratio, "splits": {"train": train, "val": val, "test": test}}
    split_file.write_text(json.dumps(split_data, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, part in split_data["splits"].items():
        (OUTPUTS_DIR / f"split_{name}.txt").write_text(
            "\n".join(rec["id"] for rec in part) + "\n", encoding="utf-8"
        )
    return split_data


#### OBRAZY I MASKI ####
def image_path(record):
    return PET_DIR / record["image"]


def trimap_path(record):
    return PET_DIR / record["trimap"]


def load_image(target):
    path = image_path(target) if isinstance(target, dict) else Path(target)
    # PIL obsluguje polskie znaki w sciezce na Windowsie oraz konwertuje pojedyncze RGBA do RGB
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_trimap(target):
    path = trimap_path(target) if isinstance(target, dict) else Path(target)
    with Image.open(path) as img:
        arr = np.asarray(img, dtype=np.uint8)
    return arr[..., 0] if arr.ndim == 3 else arr


def mask_path(model, image_id, split="test"):
    return MASKS_DIR / split / model / f"{image_id}.png"


def prob_path(model, image_id, split="test"):
    return MASKS_DIR / split / f"{model}_probs" / f"{image_id}.png"


def save_mask(mask, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (np.asarray(mask) > 0).astype(np.uint8) * 255
    Image.fromarray(arr).save(path, compress_level=1)


def load_mask(path):
    with Image.open(path) as img:
        return np.asarray(img, dtype=np.uint8) > 0


def save_prob(prob_map, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(prob_map, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, compress_level=1)


def load_prob(path):
    with Image.open(path) as img:
        return np.asarray(img, dtype=np.float32) / 255.0


def masks_ready(records, model, split="test", with_probs=False):
    for rec in records:
        if not mask_path(model, rec["id"], split).exists():
            return False
        if with_probs and not prob_path(model, rec["id"], split).exists():
            return False
    return True
