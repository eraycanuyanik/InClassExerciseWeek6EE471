"""Cog predictor — cat-kind classifier using pretrained ResNet50 (ImageNet)."""

from pathlib import Path

import torch
from cog import BasePredictor, Input, Path as CogPath
from PIL import Image
from torchvision import models, transforms

IMAGENET_CAT_CLASSES = {
    281: "tabby cat",
    282: "tiger cat",
    283: "Persian cat",
    284: "Siamese cat",
    285: "Egyptian Mau",
    286: "cougar / mountain lion",
    287: "lynx",
    288: "leopard",
    289: "snow leopard",
    290: "jaguar",
    291: "lion",
    292: "tiger",
}

ALL_CAT_INDICES = set(IMAGENET_CAT_CLASSES.keys())


class Predictor(BasePredictor):
    def setup(self):
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.model.eval()
        self.preprocess = models.ResNet50_Weights.IMAGENET1K_V2.transforms()

    def predict(self, image: CogPath = Input(description="Image of a cat to classify")) -> dict:
        img = Image.open(str(image)).convert("RGB")
        batch = self.preprocess(img).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(batch)

        probs = torch.nn.functional.softmax(logits[0], dim=0)

        cat_probs = {
            IMAGENET_CAT_CLASSES[idx]: round(probs[idx].item() * 100, 2)
            for idx in ALL_CAT_INDICES
        }
        cat_probs = dict(sorted(cat_probs.items(), key=lambda x: x[1], reverse=True))

        top_idx = probs.argmax().item()
        top_conf = round(probs[top_idx].item() * 100, 2)
        is_cat = top_idx in ALL_CAT_INDICES

        return {
            "is_cat": is_cat,
            "top_prediction": IMAGENET_CAT_CLASSES.get(top_idx, f"non-cat (ImageNet class {top_idx})"),
            "confidence": top_conf,
            "cat_breeds": cat_probs,
        }
