
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision.transforms import functional as TF


IMG_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CLASS_NAMES = {
    0: "Glasses",
    1: "Pen",
    2: "Pencil",
    3: "Stapler"
}


class SimpleDetector(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten()
        )

        self.shared = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Linear(256, 4)

        self.box_predictor = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 4),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.features(x)
        features = self.shared(features)

        class_output = self.classifier(features)
        box_output = self.box_predictor(features)

        return class_output, box_output


def predict(input_dir, checkpoint, output_csv):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = SimpleDetector().to(device)

    state_dict = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    image_dir = Path(input_dir)

    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in
        [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    )

    if not image_paths:
        raise ValueError("No supported images found in input folder.")

    results = []

    with torch.no_grad():

        for image_path in image_paths:

            with Image.open(image_path) as original:
                image = original.convert("RGB")
                original_width, original_height = image.size

                resized = image.resize((IMG_SIZE, IMG_SIZE))

                tensor = TF.to_tensor(resized)
                tensor = TF.normalize(tensor, MEAN, STD)
                tensor = tensor.unsqueeze(0).to(device)

                class_output, box_output = model(tensor)

                predicted_class = class_output.argmax(dim=1).item()
                box = box_output[0].cpu().tolist()

                x1, y1, x2, y2 = box

                x1 = min(x1, x2)
                x2 = max(x1, x2)
                y1 = min(y1, y2)
                y2 = max(y1, y2)

                xmin = round(x1 * original_width)
                ymin = round(y1 * original_height)
                xmax = round(x2 * original_width)
                ymax = round(y2 * original_height)

                xmin = max(0, min(xmin, original_width))
                ymin = max(0, min(ymin, original_height))
                xmax = max(0, min(xmax, original_width))
                ymax = max(0, min(ymax, original_height))

                results.append({
                    "filename": image_path.name,
                    "label": CLASS_NAMES[predicted_class],
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax
                })

    output = pd.DataFrame(
        results,
        columns=[
            "filename",
            "label",
            "xmin",
            "ymin",
            "xmax",
            "ymax"
        ]
    )

    output.to_csv(output_csv, index=False)

    print("Predictions saved:", output_csv)
    print("Images processed:", len(output))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--checkpoint",
        default="best_detector_augmented.pt"
    )
    parser.add_argument(
        "--output",
        default="predictions.csv"
    )

    args = parser.parse_args()

    predict(
        args.input,
        args.checkpoint,
        args.output
    )
