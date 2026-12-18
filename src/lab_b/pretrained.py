# gotowy DeepLabV3-MobileNetV3-Large z COCO/VOC: kot i pies laczone w maske pet
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)
from tqdm import tqdm

from .. import data as d, metrics as m


#### STALE ####
CAT_IDX = 8
DOG_IDX = 12


#### MODEL ####
def get_device(prefer_cuda=True):
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def load_pretrained_model(device=None):
    if device is None:
        device = get_device()
    weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    model = deeplabv3_mobilenet_v3_large(weights=weights).eval().to(device)
    return model, weights.transforms()


#### PREDYKCJA ####
def predict_pretrained(model, transform, image, device, return_prob=True):
    x = transform(Image.fromarray(image)).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        logits = model(x)["out"]

    logits_orig = F.interpolate(logits.float(), size=image.shape[:2], mode="bilinear", align_corners=False)
    classes = logits_orig.argmax(dim=1)[0].cpu().numpy()
    mask = (classes == CAT_IDX) | (classes == DOG_IDX)
    if not return_prob:
        return mask

    probs = torch.softmax(logits_orig, dim=1)[0]
    prob_map = (probs[CAT_IDX] + probs[DOG_IDX]).cpu().numpy().astype(np.float32)
    return mask, prob_map


#### EWALUACJA ####
def run_pretrained(records, model, transform, device, model_name="b_pretrained",
                   split="val", save_masks=True, save_probs=False):
    rows = []
    for rec in tqdm(records, desc=f"pretrained {split}"):
        img = d.load_image(rec)
        tri = d.load_trimap(rec)
        if save_probs:
            mask, prob_map = predict_pretrained(model, transform, img, device, return_prob=True)
        else:
            mask = predict_pretrained(model, transform, img, device, return_prob=False)
        metrics = m.compute_image_metrics(mask, tri)
        rows.append({"id": rec["id"], "breed": rec["breed"], "species": rec["species"], **metrics})
        if save_masks:
            d.save_mask(mask, d.mask_path(model_name, rec["id"], split))
        if save_probs:
            d.save_prob(prob_map, d.prob_path(model_name, rec["id"], split))
    df = pd.DataFrame(rows)
    return df, m.summarize(df, model_name, split)
