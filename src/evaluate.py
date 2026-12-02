import argparse
import json
import torch
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from dataset import EchoNetDataset
from model import EFRegressionModel


def evaluate(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load trained checkpoint
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    # Use the same frame settings as training
    dataset = EchoNetDataset(
        root_dir=args.data_dir,
        split=args.split,
        num_frames=config["frames"],
        period=config["period"]
    )

    if len(dataset) < 2:
        raise RuntimeError(
            "Evaluation requires at least two samples"
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    # Initialize and load trained model
    model = EFRegressionModel(
        pretrained=False
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    actual = []
    predicted = []

    # Generate predictions
    with torch.no_grad():

        for videos, labels in loader:

            videos = videos.to(device)

            predictions = model(videos)

            actual.extend(labels.numpy().tolist())
            predicted.extend(
                predictions.cpu().numpy().tolist()
            )

    actual = np.array(actual)
    predicted = np.array(predicted)

    # Calculate evaluation metrics
    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    metrics = {
        "split": args.split,
        "samples": len(actual),
        "frames": config["frames"],
        "period": config["period"],
        "pretrained": not config["from_scratch"],
        "checkpoint_epoch": checkpoint["epoch"],
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }

    print("\nEvaluation Results")
    print("------------------")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # Save aggregate results
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # Actual vs predicted EF
    plt.figure(figsize=(7, 7))

    plt.scatter(
        actual,
        predicted,
        alpha=0.4
    )

    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())

    plt.plot(
        [low, high],
        [low, high],
        "r--",
        label="Perfect prediction"
    )

    plt.xlabel("Actual Ejection Fraction (%)")
    plt.ylabel("Predicted Ejection Fraction (%)")
    plt.title("Actual vs Predicted EF")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)

    parser.add_argument(
        "--split",
        choices=["VAL", "TEST"],
        default="VAL"
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/evaluation"
    )

    args = parser.parse_args()

    evaluate(args)
