# EE471 InClass 3 — Docker & Cog

This repository contains two containerized web applications:

## 1. Speech Studio (Azure Speech Services)

A Flask web app for text-to-speech, speech-to-text, translation, and pronunciation assessment powered by Azure Cognitive Services.

### Run locally

```bash
cp .env.example .env   # fill in your SPEECH_KEY and SPEECH_REGION
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000

### Run with Docker

```bash
# Make sure .env has your Azure credentials
docker compose up --build
```

Open http://localhost:5000

---

## 2. Cat-Kind Classifier

A Flask + PyTorch web app that classifies uploaded cat images by breed using a pretrained ResNet50 (ImageNet). Also includes a Cog model definition (`cog.yaml` + `predict.py`).

### Run locally

```bash
cd cat-classifier
pip install -r requirements.txt
python app.py
```

Open http://localhost:8000

### Run with Docker

```bash
cd cat-classifier
docker compose up --build
```

Open http://localhost:8000

### Run with Cog

```bash
cd cat-classifier
cog predict -i image=@path/to/cat.jpg
```

---

## Project structure

```
.
├── app.py                  # Speech Studio Flask app
├── requirements.txt        # Speech Studio dependencies
├── Dockerfile              # Speech Studio Docker image
├── docker-compose.yml      # Speech Studio compose
├── .dockerignore
├── .env.example
├── templates/
│   └── index.html          # Speech Studio frontend
├── static/
│   └── style.css           # Speech Studio styles
└── cat-classifier/
    ├── app.py              # Cat classifier Flask app
    ├── predict.py          # Cog predictor (ResNet50)
    ├── cog.yaml            # Cog configuration
    ├── requirements.txt    # Cat classifier dependencies
    ├── Dockerfile          # Cat classifier Docker image
    ├── docker-compose.yml  # Cat classifier compose
    ├── .dockerignore
    ├── templates/
    │   └── index.html      # Cat classifier frontend
    └── static/
        └── style.css       # Cat classifier styles
```
