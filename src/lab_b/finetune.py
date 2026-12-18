# douczanie DeepLabV3-MobileNetV3-Large dla 2 klas (pet/tlo) z pomijaniem trimap=3
import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from tqdm import tqdm

from .. import data as d, metrics as m


#### STALE ####
IGNORE_INDEX = 255
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


#### DANE ####
def trimap_to_target(trimap):
    tri = np.asarray(trimap)
    target = np.full(tri.shape, IGNORE_INDEX, dtype=np.int64)
    target[tri == 1] = 1
    target[tri == 2] = 0
    return target


class PetSegDataset(Dataset):
    def __init__(self, records, img_size=384, augment=False):
        self.records = list(records)
        self.img_size = int(img_size)
        self.augment = augment
        self.to_tensor = T.Compose([
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.color_jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img_pil = Image.fromarray(d.load_image(rec))
        tri_pil = Image.fromarray(d.load_trimap(rec))

        if self.augment:
            if random.random() < 0.5:
                img_pil = TF.hflip(img_pil)
                tri_pil = TF.hflip(tri_pil)

            # te same parametry geometryczne dla obrazu i trimapy
            w, h = img_pil.size
            angle = random.uniform(-10.0, 10.0)
            scale = random.uniform(0.85, 1.15)
            translate = [random.uniform(-0.05 * w, 0.05 * w), random.uniform(-0.05 * h, 0.05 * h)]
            img_pil = TF.affine(img_pil, angle=angle, translate=translate, scale=scale, shear=0.0,
                                interpolation=InterpolationMode.BILINEAR, fill=0)
            # puste rogi po obrocie dostaja trimap=3 (ignorowane w stracie)
            tri_pil = TF.affine(tri_pil, angle=angle, translate=translate, scale=scale, shear=0.0,
                                interpolation=InterpolationMode.NEAREST, fill=3)
            img_pil = TF.resize(img_pil, [self.img_size, self.img_size],
                                interpolation=InterpolationMode.BILINEAR)
            tri_pil = TF.resize(tri_pil, [self.img_size, self.img_size],
                                interpolation=InterpolationMode.NEAREST)
            img_pil = self.color_jitter(img_pil)
        else:
            img_pil = TF.resize(img_pil, [self.img_size, self.img_size],
                                interpolation=InterpolationMode.BILINEAR)
            tri_pil = TF.resize(tri_pil, [self.img_size, self.img_size],
                                interpolation=InterpolationMode.NEAREST)

        img_tensor = self.to_tensor(img_pil)
        target = torch.from_numpy(trimap_to_target(np.asarray(tri_pil))).long()
        return img_tensor, target


#### MODEL ####
def build_model(num_classes=2, freeze_backbone=False):
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    model = deeplabv3_mobilenet_v3_large(weights=weights)
    in_ch = model.classifier[4].in_channels
    model.classifier[4] = nn.Conv2d(in_ch, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        in_ch_aux = model.aux_classifier[4].in_channels
        model.aux_classifier[4] = nn.Conv2d(in_ch_aux, num_classes, kernel_size=1)
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    return model


def _preprocess_image(image, img_size):
    small = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    x = small.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    x = (x - mean) / std
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


#### EWALUACJA ####
def evaluate_model_orig(model, records, device, img_size=384, batch_size=16):
    device = torch.device(device)
    use_cuda = device.type == "cuda"
    records = list(records)
    model.eval()
    rows = []

    for start in tqdm(range(0, len(records), batch_size), desc="val eval", leave=False):
        batch = records[start:start + batch_size]
        inputs, trimaps, shapes = [], [], []
        for rec in batch:
            img = d.load_image(rec)
            shapes.append(img.shape[:2])
            trimaps.append(d.load_trimap(rec))
            inputs.append(_preprocess_image(img, img_size))
        x = torch.stack(inputs, dim=0).to(device)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(x)["out"]

        for i, rec in enumerate(batch):
            h, w = shapes[i]
            log_i = F.interpolate(logits[i:i + 1].float(), size=(h, w), mode="bilinear",
                                  align_corners=False)
            classes = log_i.argmax(dim=1)[0].cpu().numpy()
            metrics = m.compute_image_metrics(classes == 1, trimaps[i])
            rows.append({"id": rec["id"], "breed": rec["breed"], "species": rec["species"], **metrics})

    df = pd.DataFrame(rows)
    return df, m.summarize(df, "b_finetuned", "val")


#### TRENING ####
def train_model(train_records, val_records, epochs=12, batch_size=16, img_size=384, lr=3e-4,
                weight_decay=1e-4, aux_weight=0.4, seed=42, num_workers=0,
                prefix="b_finetuned"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    train_set = PetSegDataset(train_records, img_size=img_size, augment=True)
    # drop_last=True, bo BatchNorm2d w ASPP nie lubi batchy z jednym obrazem
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=num_workers)

    model = build_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    config = {
        "img_size": int(img_size),
        "num_classes": 2,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "aux_weight": float(aux_weight),
        "seed": int(seed),
        "prefix": prefix,
    }
    d.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    d.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = d.MODELS_DIR / f"{prefix}_best.pt"

    history = []
    best_iou = -1.0
    best_info = {"best_epoch": None, "best_val_iou": None, "best_val_dice": None,
                 "path": str(ckpt_path)}

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y in tqdm(loader, desc=f"{prefix} epoch {epoch}/{epochs}"):
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_cuda):
                out = model(x)
                logits = out["out"]
                if logits.shape[-2:] != y.shape[-2:]:
                    logits = F.interpolate(logits, size=y.shape[-2:], mode="bilinear",
                                           align_corners=False)
                loss = criterion(logits, y)
                aux = out.get("aux") if isinstance(out, dict) else None
                if aux is not None:
                    aux_up = F.interpolate(aux, size=y.shape[-2:], mode="bilinear",
                                           align_corners=False)
                    loss = loss + aux_weight * criterion(aux_up, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().item()) * x.shape[0]
            seen += x.shape[0]

        scheduler.step()
        train_loss = loss_sum / max(seen, 1)
        _, val_summary = evaluate_model_orig(model, val_records, device, img_size=img_size,
                                             batch_size=batch_size)
        val_iou = float(val_summary["iou_mean"])
        val_dice = float(val_summary["dice_mean"])
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "val_iou": val_iou,
            "val_dice": val_dice,
            "val_overseg": float(val_summary["overseg_mean"]),
            "val_underseg": float(val_summary["underseg_mean"]),
        })
        print(f"epoka {epoch}/{epochs}: strata={train_loss:.4f} "
              f"iou_wal={val_iou:.4f} dice_wal={val_dice:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            best_info = {"best_epoch": epoch, "best_val_iou": val_iou, "best_val_dice": val_dice,
                         "path": str(ckpt_path)}
            torch.save({
                "state_dict": model.state_dict(),
                "config": config,
                "best_epoch": epoch,
                "best_val_iou": val_iou,
                "best_val_dice": val_dice,
            }, ckpt_path)

    history_df = pd.DataFrame(history)
    history_df.to_csv(d.OUTPUTS_DIR / f"{prefix}_history.csv", index=False)
    m.save_json(d.OUTPUTS_DIR / f"{prefix}_config.json", config)
    return history_df, best_info


#### WCZYTANIE I PREDYKCJA ####
def load_finetuned(ckpt_path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get("config", {})
    model = build_model(num_classes=int(config.get("num_classes", 2)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, config


def predict_finetuned(model, image, device, img_size=384):
    device = torch.device(device)
    x = _preprocess_image(image, img_size).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        logits = model(x)["out"]

    h, w = image.shape[:2]
    logits_orig = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
    classes = logits_orig.argmax(dim=1)[0].cpu().numpy()
    return classes == 1


def run_finetuned(records, model, device, img_size=384, model_name="b_finetuned",
                  split="test", save_masks=True):
    model.eval()
    rows = []
    for rec in tqdm(records, desc=f"finetuned {split}"):
        img = d.load_image(rec)
        tri = d.load_trimap(rec)
        mask = predict_finetuned(model, img, device, img_size=img_size)
        metrics = m.compute_image_metrics(mask, tri)
        rows.append({"id": rec["id"], "breed": rec["breed"], "species": rec["species"], **metrics})
        if save_masks:
            d.save_mask(mask, d.mask_path(model_name, rec["id"], split))
    df = pd.DataFrame(rows)
    return df, m.summarize(df, model_name, split)
