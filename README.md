# Vehicle Classifier

[![CI](https://img.shields.io/github/actions/workflow/status/Praansu/vehicle-image-classifier/ci.yml?style=flat-square)](https://github.com/Praansu/vehicle-image-classifier/actions)
[![License](https://img.shields.io/badge/License-MIT-1F2328?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-1F2328?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-1F2328?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Docker](https://img.shields.io/badge/Docker-ready-1F2328?style=flat-square&logo=docker&logoColor=white)](https://docker.com)

PyTorch + ResNet18, classifies **bus / car / motorcycle / truck** from a
hand-labelled set of about 400 images. See Results below for a measured
re-evaluation of the released weights, including a confusion matrix.

Labelled them all myself with a little PyQt tool I made because labelling 400 images by hand in folders was painful. Has a FastAPI API + Docker because I wanted to learn deployment too.

## Quick Start

```bash
# Train
pip install -r requirements.txt
python src/train.py --epochs 10

# Serve API
pip install -r requirements-api.txt
uvicorn api.main:app --port 8000
```

Or with Docker:
```bash
docker build -t vehicle-classifier .
docker run -p 8000:8000 vehicle-classifier
```

The released weights (`vehicle_model.pth`) are on the `weights-v1` GitHub
Release; the API downloads them automatically on first start. Data layout
in `data/` — 4 folders.

## Stack

| Layer | Tech |
|-------|------|
| Model | PyTorch, ResNet18, transfer learning |
| API | FastAPI, Uvicorn |
| Container | Docker |
| Data | 400 hand-labelled images (100/class) |

## Results

When this project was first trained, the model reported about 90%
accuracy on its own validation split. That split is not in git, so I
re-ran the released weights from the `weights-v1` release over the full
labelled folder set as it exists today: 399 images in folders
`bike` (100), `bus` (99), `car` (100), `van` (100), with bike mapped to
the model's `motorcycle` class and van to `truck`.

| Class (folder) | Images | Correct | Recall |
|----------------|--------|---------|--------|
| bus | 99 | 55 | 55.6% |
| car | 100 | 47 | 47.0% |
| motorcycle (bike) | 100 | 72 | 72.0% |
| truck (van) | 100 | 27 | 27.0% |
| **Overall** | **399** | **201** | **50.4%** |

![Confusion matrix from re-evaluating the released weights](docs/confusion_matrix.png)

There is no held-out split in this folder set, so treat this as a
sanity check on the released weights, not a clean test score. The
original ~90% number came from the training run's own validation split,
which I cannot reproduce from this repo.

Reproduce it yourself:

```bash
python scripts/evaluate.py --data_dir data/val --weights api/vehicle_model.pth
```

Bikes vs trucks still get mixed a lot (vans land in bus/car/motorcycle
often) — need more night images and a proper held-out test set.

A live prediction against a car photo, from the Swagger UI:

![POST /predict on a car photo returning car at 0.48 confidence](docs/prediction.png)

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Upload image, get prediction |
| GET | `/classes` | List class names |

## What I Learned

- Transfer learning with ResNet18 is surprisingly effective with small datasets
- Labelling tool (PyQt) saved hours vs manual folder sorting
- FastAPI + Docker makes deployment trivial
- Night images are a blind spot — data diversity matters more than model complexity
- A results number is only worth publishing if someone else can recompute it from the repo
