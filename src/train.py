import argparse
import csv
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import EchoNetDataset
from model import EFRegressionModel


def run_epoch(model, loader, criterion, device,
              optimizer=None):

    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_error = 0.0
    total_samples = 0

    for videos, labels in tqdm(loader):

        videos = videos.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            predictions = model(videos)
            loss = criterion(predictions, labels)

            if training:
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_error += (
            predictions.detach() - labels
        ).abs().sum().item()

        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Dataset split is empty")

    return (
        total_loss / total_samples,
        total_error / total_samples
    )


def train(args):

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Select GPU or CPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load training dataset
    train_dataset = EchoNetDataset(
        root_dir=args.data_dir,
        split="TRAIN",
        num_frames=args.frames,
        period=args.period
    )

    # Load validation dataset
    val_dataset = EchoNetDataset(
        root_dir=args.data_dir,
        split="VAL",
        num_frames=args.frames,
        period=args.period
    )

    # Optional small dataset for smoke testing
    if args.limit > 0:
        train_dataset = Subset(
            train_dataset,
            range(min(args.limit, len(train_dataset)))
        )
        val_dataset = Subset(
            val_dataset,
            range(min(args.limit, len(val_dataset)))
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    # Initialize model
    model = EFRegressionModel(
        pretrained=not args.from_scratch
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    best_val_loss = float("inf")

    # Save training history
    with open(output_dir / "history.csv", "w",
              newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Epoch",
            "Train_MSE",
            "Validation_MSE",
            "Train_MAE",
            "Validation_MAE"
        ])

        for epoch in range(args.epochs):

            print(f"\nEpoch {epoch + 1}/{args.epochs}")

            train_loss, train_mae = run_epoch(
                model, train_loader, criterion,
                device, optimizer
            )

            val_loss, val_mae = run_epoch(
                model, val_loader, criterion, device
            )

            print(f"Training MSE: {train_loss:.4f}")
            print(f"Validation MSE: {val_loss:.4f}")
            print(f"Training MAE: {train_mae:.4f}")
            print(f"Validation MAE: {val_mae:.4f}")

            writer.writerow([
                epoch + 1,
                train_loss,
                val_loss,
                train_mae,
                val_mae
            ])

            file.flush()

            # Save the best-performing model
            if val_loss < best_val_loss:

                best_val_loss = val_loss

                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "validation_loss": val_loss,
                    "config": vars(args)
                }, output_dir / "best.pt")

                print("Best model saved")

    print("\nTraining completed")
    print("Best validation MSE:", best_val_loss)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--period", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float,
                        default=0.0001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--output-dir",
                        default="outputs/baseline")

    args = parser.parse_args()

    train(args)
