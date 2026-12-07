import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import EchoDataset
from model import build_model


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_error = 0.0
    count = 0

    with torch.set_grad_enabled(training):
        for videos, labels in tqdm(
            loader, leave=False,
            desc="Training" if training else "Validation"
        ):
            videos = videos.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(videos).squeeze(1)
            loss = criterion(predictions, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_error += (
                predictions.detach() - labels
            ).abs().sum().item()
            count += labels.size(0)

    return total_loss / count, total_error / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--mode", default="ordered",
                        choices=["ordered", "shuffled", "repeated"])
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_data = EchoDataset(
        split="TRAIN", frames=args.frames,
        mode=args.mode, seed=args.seed
    )

    val_data = EchoDataset(
        split="VAL", frames=args.frames,
        mode=args.mode, seed=args.seed
    )

    if args.smoke:
        train_data = Subset(train_data, range(32))
        val_data = Subset(val_data, range(16))

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed)
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True
    )

    model = build_model(args.pretrained).cuda()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr
    )

    output = Path("checkpoints") / args.name
    output.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    best_loss = float("inf")
    history = []

    print("Configuration:", vars(args))
    print("Training samples:", len(train_data))
    print("Validation samples:", len(val_data))

    for epoch in range(1, args.epochs + 1):
        start = time.time()

        train_loss, train_mae = run_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_mae = run_epoch(
            model, val_loader, criterion
        )

        elapsed = time.time() - start

        history.append({
            "Epoch": epoch,
            "Train_Loss": train_loss,
            "Train_MAE": train_mae,
            "Val_Loss": val_loss,
            "Val_MAE": val_mae,
            "Seconds": elapsed
        })

        pd.DataFrame(history).to_csv(
            f"results/{args.name}_history.csv",
            index=False
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train MSE: {train_loss:.4f} | "
            f"Train MAE: {train_mae:.4f} | "
            f"Val MSE: {val_loss:.4f} | "
            f"Val MAE: {val_mae:.4f} | "
            f"Time: {elapsed:.1f}s",
            flush=True
        )

        if val_loss < best_loss:
            best_loss = val_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "config": vars(args)
            }, output / "best.pt")

            print("Best checkpoint saved.", flush=True)

    print("Training completed successfully.")


if __name__ == "__main__":
    main()
