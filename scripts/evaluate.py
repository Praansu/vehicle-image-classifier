"""Evaluate the released weights on a labelled folder dataset.

Expects a folder layout like:

    <data_dir>/bus/*.jpg
    <data_dir>/car/*.jpg
    <data_dir>/motorcycle/*.jpg
    <data_dir>/truck/*.jpg

Also accepts the older raw collection folders (bike, van) and maps them
onto the model's classes (bike -> motorcycle, van -> truck), because that
is the labelling the released weights were trained with.

Writes a confusion-matrix PNG and prints per-class recall + overall
accuracy. Requires the weights file (downloaded from the GitHub Release
weights-v1, or pass --weights).
"""

import argparse
import os
import sys

import torch
from PIL import Image, ImageDraw
import torchvision.transforms as transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from model import create_resnet_model  # noqa: E402

CLASSES = ["bus", "car", "motorcycle", "truck"]
ALIAS = {"bike": "motorcycle", "van": "truck"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        default="data/val",
        help="Folder with one subfolder per class (default: data/val)",
    )
    parser.add_argument("--weights", default="api/vehicle_model.pth")
    parser.add_argument("--out", default="docs/confusion_matrix.png")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(
            f"No dataset at {args.data_dir} — the 400 labelled images are not in git."
        )
        print("Point --data_dir at your labelled folders and re-run.")
        return 1
    if not os.path.isfile(args.weights):
        print(f"Weights not found at {args.weights} (see GitHub Release weights-v1).")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_resnet_model(num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    idx = {c: i for i, c in enumerate(CLASSES)}
    cm = [[0] * len(CLASSES) for _ in CLASSES]
    with torch.no_grad():
        for folder in sorted(os.listdir(args.data_dir)):
            gt_name = ALIAS.get(folder, folder)
            if gt_name not in idx:
                print(f"skipping unknown folder: {folder}")
                continue
            folder_path = os.path.join(args.data_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            for fname in sorted(os.listdir(folder_path)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img = Image.open(os.path.join(folder_path, fname)).convert("RGB")
                x = transform(img).unsqueeze(0).to(device)
                pred = model(x).argmax(1).item()
                cm[idx[gt_name]][pred] += 1

    total = sum(sum(r) for r in cm)
    correct = sum(cm[i][i] for i in range(len(CLASSES)))
    print(
        f"images: {total}  overall accuracy: {correct}/{total} = {correct / total:.1%}"
    )
    for i, cls in enumerate(CLASSES):
        n = sum(cm[i])
        print(
            f"{cls:>10}: recall {cm[i][i]}/{n} = {cm[i][i] / n:.1%}"
            if n
            else f"{cls}: no images"
        )

    # draw the matrix as a simple PNG (PIL only, no matplotlib dependency)
    cell, label_w, title_h = 90, 110, 40
    w = label_w + cell * len(CLASSES) + 10
    h = title_h + label_w + cell * len(CLASSES) + 10
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text(
        (10, 10),
        f"Confusion matrix, released weights ({correct}/{total} correct)",
        fill="black",
    )
    for j, cls in enumerate(CLASSES):
        d.text((label_w + j * cell + 18, title_h + 8), cls, fill="black")
    maxv = max(max(r) for r in cm) or 1
    for i, cls in enumerate(CLASSES):
        d.text((10, title_h + label_w + i * cell + 36), cls, fill="black")
        for j in range(len(CLASSES)):
            v = cm[i][j]
            shade = 255 - int(180 * v / maxv)
            x0, y0 = label_w + j * cell, title_h + label_w + i * cell
            d.rectangle(
                [x0, y0, x0 + cell - 4, y0 + cell - 4], fill=(shade, shade, 255)
            )
            d.text((x0 + 34, y0 + 38), str(v), fill="black")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    img.save(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
