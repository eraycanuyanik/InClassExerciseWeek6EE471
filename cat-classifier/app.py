"""Cat-kind classifier — Flask web app backed by a pretrained ResNet50."""

import uuid
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from torchvision import models

app = Flask(__name__)

UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

IMAGENET_CAT_CLASSES = {
    281: "Tabby Cat",
    282: "Tiger Cat",
    283: "Persian Cat",
    284: "Siamese Cat",
    285: "Egyptian Mau",
    286: "Cougar / Mountain Lion",
    287: "Lynx",
    288: "Leopard",
    289: "Snow Leopard",
    290: "Jaguar",
    291: "Lion",
    292: "Tiger",
}
ALL_CAT_INDICES = set(IMAGENET_CAT_CLASSES.keys())

weights = models.ResNet50_Weights.IMAGENET1K_V2
model = models.resnet50(weights=weights)
model.eval()
preprocess = weights.transforms()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/classify", methods=["POST"])
def classify():
    if "image" not in request.files:
        return jsonify(ok=False, error="No image uploaded."), 400

    f = request.files["image"]
    if not f.filename:
        return jsonify(ok=False, error="Empty filename."), 400

    ext = Path(f.filename).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"):
        return jsonify(ok=False, error="Unsupported image format."), 400

    save_path = UPLOAD_DIR / f"cat_{uuid.uuid4().hex}{ext}"
    f.save(save_path)

    try:
        img = Image.open(save_path).convert("RGB")
        batch = preprocess(img).unsqueeze(0)

        with torch.no_grad():
            logits = model(batch)

        probs = torch.nn.functional.softmax(logits[0], dim=0)

        cat_scores = {
            IMAGENET_CAT_CLASSES[idx]: round(probs[idx].item() * 100, 2)
            for idx in ALL_CAT_INDICES
        }
        cat_scores = dict(
            sorted(cat_scores.items(), key=lambda x: x[1], reverse=True)
        )

        top_idx = probs.argmax().item()
        top_conf = round(probs[top_idx].item() * 100, 2)
        is_cat = top_idx in ALL_CAT_INDICES

        return jsonify(
            ok=True,
            is_cat=is_cat,
            top_prediction=IMAGENET_CAT_CLASSES.get(
                top_idx, f"Non-cat (ImageNet class {top_idx})"
            ),
            confidence=top_conf,
            cat_breeds=cat_scores,
        )
    except Exception as e:
        return jsonify(ok=False, error=str(e)), 500
    finally:
        try:
            save_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=8000)
