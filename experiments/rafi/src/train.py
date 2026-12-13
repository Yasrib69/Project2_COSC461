"""COSC 461 Project 2 - LVEF regression on EchoNet-Dynamic.
--model resnet18 (1 frame, 2D) vs r3d_18 / r2plus1d_18 (video) | --frames 8/16/32 | --pretrained or not
"""
import argparse, json, os, time, random
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision

MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


def load_video_frames(path, idxs):
    cap = cv2.VideoCapture(path)
    want = sorted(set(idxs))
    got, i, j = {}, 0, 0
    while j < len(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i == want[j]:
            got[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            j += 1
        i += 1
    cap.release()
    if not got:
        raise RuntimeError(f"Could not read {path}")
    last = got[max(got)]
    return np.stack([got.get(k, last) for k in idxs])


class EchoNet(Dataset):
    def __init__(self, root, split, frames, period, train):
        df = pd.read_csv(os.path.join(root, "FileList.csv"))
        df = df[df["Split"].str.upper() == split.upper()].reset_index(drop=True)
        names = df["FileName"].astype(str)
        self.paths = [os.path.join(root, "Videos", n if n.endswith(".avi") else n + ".avi") for n in names]
        keep = [os.path.exists(p) for p in self.paths]
        if not all(keep):
            print(f"[{split}] skipping {len(keep) - sum(keep)} missing videos")
        self.paths = [p for p, k in zip(self.paths, keep) if k]
        self.ef = df["EF"].values.astype(np.float32)[keep]
        self.nframes = (df["NumberOfFrames"].values[keep] if "NumberOfFrames" in df else None)
        self.frames, self.period, self.train = frames, period, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        n = int(self.nframes[i]) if self.nframes is not None else int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
        span = (self.frames - 1) * self.period + 1
        max_start = max(n - span, 0)
        start = random.randint(0, max_start) if self.train else max_start // 2
        idxs = [min(start + k * self.period, n - 1) for k in range(self.frames)]
        x = load_video_frames(path, idxs).astype(np.float32) / 255.0
        mode = getattr(self, "frame_mode", "ordered")
        if mode == "shuffled":
            perm = list(range(len(x)))
            (random.shuffle(perm) if self.train else random.Random(i).shuffle(perm))
            x = x[perm]
        elif mode == "repeat":
            x = np.repeat(x[len(x) // 2:len(x) // 2 + 1], len(x), axis=0)
        if x.shape[1] != 112 or x.shape[2] != 112:
            x = np.stack([cv2.resize(f, (112, 112)) for f in x])
        x = (x - MEAN) / STD
        x = torch.from_numpy(x).permute(3, 0, 1, 2).contiguous()
        if self.frames == 1:
            x = x[:, 0]
        return x, torch.tensor(self.ef[i])


def build_model(name, pretrained):
    if name == "resnet18":
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=w)
    else:
        v = torchvision.models.video
        ctor, weights = {
            "r3d_18": (v.r3d_18, v.R3D_18_Weights.KINETICS400_V1),
            "r2plus1d_18": (v.r2plus1d_18, v.R2Plus1D_18_Weights.KINETICS400_V1),
            "mc3_18": (v.mc3_18, v.MC3_18_Weights.KINETICS400_V1),
        }[name]
        m = ctor(weights=weights if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    nn.init.constant_(m.fc.bias, 55.0)
    return m


def run_epoch(model, loader, device, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    preds, ys, total = [], [], 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x).squeeze(1)
                loss = nn.functional.mse_loss(out.float(), y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            total += loss.item() * len(y)
            preds.append(out.detach().float().cpu())
            ys.append(y.cpu())
    p, t = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    mae = float(np.mean(np.abs(p - t)))
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    r2 = float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))
    return {"loss": total / len(t), "mae": mae, "rmse": rmse, "r2": r2}, p, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--model", default="r2plus1d_18", choices=["resnet18", "r3d_18", "r2plus1d_18", "mc3_18"])
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--period", type=int, default=2)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="experiments")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frame_mode", default="ordered", choices=["ordered", "shuffled", "repeat"])
    a = ap.parse_args()
    if a.model == "resnet18":
        a.frames = 1

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = f"{a.model}_f{a.frames}_{'pre' if a.pretrained else 'scratch'}"
    if a.frame_mode != "ordered":
        name += f"_{a.frame_mode}"
    if a.seed != 42:
        name += f"_s{a.seed}"
    out = os.path.join(a.out_dir, name)
    os.makedirs(out, exist_ok=True)
    print(f"Run {name} on {device}")

    ds = {s: EchoNet(a.data_dir, s, a.frames, a.period, train=(s == "TRAIN")) for s in ["TRAIN", "VAL", "TEST"]}
    if a.limit:
        for d in ds.values():
            d.paths, d.ef = d.paths[:a.limit], d.ef[:a.limit]
            if d.nframes is not None:
                d.nframes = d.nframes[:a.limit]
    for d in ds.values():
        d.frame_mode = a.frame_mode
    print({s: len(d) for s, d in ds.items()})
    dl = {s: DataLoader(d, batch_size=a.batch_size, shuffle=(s == "TRAIN"), num_workers=a.workers,
                        pin_memory=True, drop_last=(s == "TRAIN" and len(d) > a.batch_size),
                        persistent_workers=a.workers > 0)
          for s, d in ds.items()}

    model = build_model(a.model, a.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, log = float("inf"), []
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tr, _, _ = run_epoch(model, dl["TRAIN"], device, opt, scaler)
        va, _, _ = run_epoch(model, dl["VAL"], device)
        sched.step()
        row = {"epoch": ep, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()},
               "sec": round(time.time() - t0, 1)}
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out, "log.csv"), index=False)
        print(f"ep {ep:02d} | train MAE {tr['mae']:.2f} | val MAE {va['mae']:.2f} RMSE {va['rmse']:.2f} "
              f"R2 {va['r2']:.3f} | {row['sec']}s", flush=True)
        if va["mae"] < best:
            best = va["mae"]
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    te, p, t = run_epoch(model, dl["TEST"], device)
    pd.DataFrame({"file": ds["TEST"].paths, "ef_true": t, "ef_pred": p}).to_csv(
        os.path.join(out, "test_predictions.csv"), index=False)
    metrics = {"run": name, "model": a.model, "frames": a.frames, "pretrained": a.pretrained,
               "epochs": a.epochs, "frame_mode": a.frame_mode, "seed": a.seed, "best_val_mae": best, **{f"test_{k}": v for k, v in te.items()}}
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    print("TEST:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
