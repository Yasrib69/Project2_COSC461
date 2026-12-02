import cv2
import torch
import pandas as pd
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset


class EchoNetDataset(Dataset):

    def __init__(self, root_dir, split="TRAIN",
                 num_frames=16, period=2):

        self.root_dir = Path(root_dir)
        self.video_dir = self.root_dir / "Videos"
        self.num_frames = num_frames
        self.period = period
        self.split = split.upper()

        if num_frames < 1 or period < 1:
            raise ValueError("Frames and period must be positive")

        # Load dataset information
        self.data = pd.read_csv(
            self.root_dir / "FileList.csv"
        )

        # Select training, validation, or testing data
        self.data = self.data[
            self.data["Split"].str.upper() == self.split
        ].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        filename = str(row["FileName"])

        if not filename.endswith(".avi"):
            filename += ".avi"

        video_path = self.video_dir / filename
        ef = float(row["EF"])

        # Read video frames
        cap = cv2.VideoCapture(str(video_path))
        frames = []

        try:
            while True:
                success, frame = cap.read()

                if not success:
                    break

                frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                frame = cv2.resize(frame, (112, 112))
                frames.append(frame)
        finally:
            cap.release()

        if not frames:
            raise RuntimeError(
                f"Unable to read video: {video_path}"
            )

        frames = np.array(frames)

        # Calculate the required clip length
        clip_length = (self.num_frames - 1) * self.period + 1
        max_start = max(0, len(frames) - clip_length)

        # Random clip for training
        if self.split == "TRAIN":
            start = np.random.randint(0, max_start + 1)
        else:
            # Fixed center clip for validation and testing
            start = max_start // 2

        indices = start + np.arange(
            self.num_frames
        ) * self.period

        # Repeat the final frame if the video is too short
        indices = np.minimum(indices, len(frames) - 1)
        frames = frames[indices]

        # Convert pixel values to the range [0, 1]
        frames = frames.astype(np.float32) / 255.0

        # Convert from (T, H, W, C) to (C, T, H, W)
        video = torch.from_numpy(frames).permute(
            3, 0, 1, 2
        ).contiguous()

        ef = torch.tensor(ef, dtype=torch.float32)

        return video, ef
