from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class EchoDataset(Dataset):

    def __init__(
        self,
        root="data",
        split="TRAIN",
        frames=16,
        mode="ordered",
        window=32,
        seed=42
    ):
        self.root = Path(root)
        self.split = split.upper()
        self.frames = frames
        self.mode = mode
        self.window = window
        self.seed = seed

        df = pd.read_csv(self.root / "FileList.csv")
        self.df = df[
            df["Split"] == self.split
        ].reset_index(drop=True)

        if mode not in ["ordered", "shuffled", "repeated"]:
            raise ValueError("Invalid frame mode")

        self.mean = torch.tensor(
            [0.43216, 0.394666, 0.37645]
        ).view(3, 1, 1, 1)

        self.std = torch.tensor(
            [0.22803, 0.22145, 0.216989]
        ).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]
        filename = str(row["FileName"])

        if not filename.endswith(".avi"):
            filename += ".avi"

        path = self.root / "Videos" / filename
        cap = cv2.VideoCapture(str(path))

        video = []

        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame.shape[:2] != (112, 112):
                frame = cv2.resize(frame, (112, 112))

            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            video.append(frame)

        cap.release()

        if not video:
            raise RuntimeError(f"Cannot decode {path}")

        video = np.stack(video)
        total = len(video)

        if self.split == "TRAIN":
            rng = np.random.default_rng(
                np.random.randint(0, 2**32 - 1)
            )
        else:
            rng = np.random.default_rng(self.seed + idx)

        max_start = max(0, total - self.window)

        if self.split == "TRAIN":
            start = int(rng.integers(0, max_start + 1))
        else:
            start = max_start // 2

        end = min(start + self.window - 1, total - 1)

        indices = np.linspace(
            start, end, self.frames
        ).round().astype(int)

        if self.mode == "shuffled":
            indices = rng.permutation(indices)

        elif self.mode == "repeated":
            indices = np.full(
                self.frames, indices[len(indices) // 2]
            )

        clip = video[indices]

        clip = torch.from_numpy(
            clip.copy()
        ).float() / 255.0

        clip = clip.permute(3, 0, 1, 2)
        clip = (clip - self.mean) / self.std

        ef = torch.tensor(
            float(row["EF"]), dtype=torch.float32
        )

        return clip, ef
