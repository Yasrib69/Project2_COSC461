"""Small EchoNet experiments using the team's src/dataset.py and src/model.py.

Place this file in the project root. Run: python small_tests.py --data-dir PATH
Use --help for options. Results are preliminary, especially with few epochs.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / 'src'))
try:
    from dataset import EchoNetDataset
    from model import EFRegressionModel
except ImportError as exc:
    raise SystemExit(f'Could not import project files or dependencies: {exc}\n'
                     'Place this file in the project root next to src, and install requirements.txt.')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TemporalDataset(Dataset):
    def __init__(self, base, mode, seed):
        self.base, self.mode, self.seed = base, mode, seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        video, label = self.base[index]
        if self.mode == 'repeated':
            # Use one frame from the selected clip for all time steps.
            video = video[:, video.shape[1] // 2:video.shape[1] // 2 + 1].expand_as(video).contiguous()
        elif self.mode == 'shuffled':
            # Keep a reproducible permutation for each video in every run.
            generator = torch.Generator().manual_seed(self.seed + index)
            video = video[:, torch.randperm(video.shape[1], generator=generator)]
        return video, label


def calculate_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    difference = actual - predicted
    mae = float(np.mean(np.abs(difference)))
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    denom = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1 - np.sum(difference ** 2) / denom) if denom > 0 else None
    return mae, rmse, r2


def evaluate(model, loader, device):
    model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for videos, labels in loader:
            outputs = model(videos.to(device)).cpu().numpy()
            actual.extend(labels.numpy().tolist())
            predicted.extend(outputs.tolist())
    return actual, predicted


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, help='Folder containing FileList.csv and Videos')
    parser.add_argument('--train-limit', type=int, default=40)
    parser.add_argument('--val-limit', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--period', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', default='small_test_results')
    parser.add_argument('--experiments', nargs='+', default=['baseline', 'frames8', 'frames32', 'scratch'],
                        choices=['baseline', 'frames8', 'frames32', 'scratch', 'repeated', 'shuffled'])
    args = parser.parse_args()
    if min(args.train_limit, args.val_limit, args.epochs, args.batch_size, args.period) < 1 or args.val_limit < 2:
        parser.error('Limits, epochs, batch size and period must be positive; validation limit must be at least 2.')
    if args.workers < 0 or args.learning_rate <= 0:
        parser.error('Workers must be nonnegative and learning rate must be positive.')
    root = Path(args.data_dir)
    if not (root / 'FileList.csv').is_file() or not (root / 'Videos').is_dir():
        parser.error('The data folder must contain FileList.csv and a Videos folder.')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = {'baseline': (16, True, 'ordered'), 'frames8': (8, True, 'ordered'),
                'frames32': (32, True, 'ordered'), 'scratch': (16, False, 'ordered'),
                'repeated': (16, True, 'repeated'), 'shuffled': (16, True, 'shuffled')}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, '| output:', out.resolve(), flush=True)
    print('Small runs are preliminary. Pretrained weights may need an internet download.', flush=True)
    results = []
    for name in args.experiments:
        frames, pretrained, mode = settings[name]
        seed_everything(args.seed)
        print(f'\nStarting {name}: {frames} frames, pretrained={pretrained}, {mode}', flush=True)
        train_data = EchoNetDataset(root, split='TRAIN', num_frames=frames, period=args.period)
        val_data = EchoNetDataset(root, split='VAL', num_frames=frames, period=args.period)
        n_train, n_val = min(args.train_limit, len(train_data)), min(args.val_limit, len(val_data))
        if n_train < 2 or n_val < 2:
            raise ValueError('Need at least two videos in each TRAIN and VAL split.')
        # The same first rows are used for each experiment, just like the team's --limit option.
        train_indices, val_indices = list(range(n_train)), list(range(n_val))
        train_set = Subset(TemporalDataset(train_data, mode, args.seed), train_indices)
        val_set = Subset(TemporalDataset(val_data, mode, args.seed), val_indices)
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        model = EFRegressionModel(pretrained=pretrained).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        loss_fn = nn.MSELoss()
        run = out / name
        run.mkdir(parents=True, exist_ok=True)
        best_mse = float('inf')
        history = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, count = 0.0, 0
            for videos, labels in train_loader:
                videos, labels = videos.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = loss_fn(model(videos), labels)
                loss.backward()
                optimizer.step()
                total += loss.item() * labels.size(0)
                count += labels.size(0)
            actual, predicted = evaluate(model, val_loader, device)
            mae, rmse, r2 = calculate_metrics(actual, predicted)
            history.append({'epoch': epoch, 'train_mse': total / count, 'val_mae': mae, 'val_rmse': rmse, 'val_r2': r2})
            print(f'Epoch {epoch}/{args.epochs}: validation MAE={mae:.3f}, RMSE={rmse:.3f}', flush=True)
            if rmse ** 2 < best_mse:
                best_mse = rmse ** 2
                torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                            'validation_loss': best_mse,
                            'config': {'frames': frames, 'period': args.period, 'from_scratch': not pretrained,
                                       'temporal_mode': mode, 'seed': args.seed}}, run / 'best.pt')
                best = {'experiment': name, 'frames': frames, 'pretrained': pretrained, 'sampling': mode,
                        'train_videos': n_train, 'val_videos': n_val, 'best_epoch': epoch,
                        'MAE': mae, 'RMSE': rmse, 'R2': r2}
                predictions = [{'filename': str(val_data.data.iloc[i]['FileName']), 'actual_EF': a,
                                'predicted_EF': p, 'absolute_error': abs(a-p)}
                               for i, a, p in zip(val_indices, actual, predicted)]
        write_csv(run / 'history.csv', list(history[0]), history)
        write_csv(run / 'predictions.csv', list(predictions[0]), predictions)
        (run / 'metrics.json').write_text(json.dumps(best, indent=2), encoding='utf-8')
        results.append(best)
        write_csv(out / 'comparison.csv', list(best), results)
        del model, optimizer
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    print('\nFinished. Open:', (out / 'comparison.csv').resolve())
    print('Lower MAE/RMSE is better. These are validation results, not final test results.')


if __name__ == '__main__':
    main()
