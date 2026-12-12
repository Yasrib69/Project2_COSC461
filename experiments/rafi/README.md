# EchoNet-Dynamic: Full-Dataset GPU Experiments (Rafi)

## Research Question

How do temporal video information, input frame count, and
transfer learning affect the accuracy of deep learning models
in estimating left ventricular ejection fraction from
echocardiography videos using the EchoNet-Dynamic dataset?

## Dataset

- Total videos: 10,030
- Training: 7,465
- Validation: 1,288
- Testing: 1,277
- Official TRAIN / VAL / TEST split from FileList.csv

## Environment

- GPU: NVIDIA A10 (shared Lambda server)
- Python: 3.10
- PyTorch: 2.7.0
- Torchvision: 0.22.0
- OpenCV: 4.10.0

## Experimental Configuration

- Architectures: R(2+1)D-18 (video), ResNet-18 (single frame)
- Epochs: 5
- Batch size: 16 (32-frame run: 8; frame-order and seed runs: 4)
- Learning rate: 0.0001, cosine schedule
- Optimizer: AdamW (weight decay 0.0001)
- Loss function: MSE
- Image resolution: 112 x 112
- Sampling period: every 2nd frame
- Training clip: random start; evaluation clip: centered
- Random seed: 42 (plus one repeat with seed 7)
- Checkpoint selection: lowest validation MAE
- All metrics below are on the TEST split

## Results: Frame Count, Temporal Information, Transfer Learning

| Experiment | Frames | Pretrained | MAE | RMSE | R2 |
|---|---:|---|---:|---:|---:|
| ResNet-18 single frame | 1 | Yes | 7.151 | 9.960 | 0.336 |
| R(2+1)D-18 | 8 | Yes | 6.245 | 8.435 | 0.524 |
| R(2+1)D-18 | 16 | Yes | 5.001 | 6.951 | 0.677 |
| R(2+1)D-18 | 32 | Yes | 4.516 | 6.028 | 0.757 |
| R(2+1)D-18 from scratch | 16 | No | 6.274 | 8.535 | 0.513 |

## Results: Frame Order (same R(2+1)D-18, 16 frames, pretrained, batch size 4)

| Frame order | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Ordered | 5.022 | 6.831 | 0.688 |
| Shuffled | 5.608 | 7.681 | 0.605 |
| One frame repeated (no motion) | 7.348 | 9.773 | 0.361 |

## Run-to-Run Variation

The 16-frame pretrained model was trained three times
(batch 16 seed 42, batch 4 seed 42, batch 4 seed 7):
test MAE 5.001, 5.022, 5.171, giving 5.07 +/- 0.09.
All differences between experiments (0.5 to 2.3 MAE)
are much larger than this variation.

## Findings

- More frames improve accuracy: 8 -> 16 -> 32 frames
  lowers MAE from 6.25 -> 5.00 -> 4.52.
- Temporal information matters: removing motion with a
  repeated frame raises MAE from 5.02 to 7.35 using the
  same architecture.
- Frame order matters, but less: shuffling raises MAE
  to 5.61.
- Transfer learning helps: pretrained weights lower MAE
  from 6.27 to 5.00.

## Limitations

- Only 5 training epochs because of shared GPU time.
- Most configurations were run once.
- The 32-frame and frame-order runs used smaller batch
  sizes to fit in GPU memory.

## Directory Structure

- src/: Training and summary scripts.
- figures/: Training curves and predicted-vs-true EF plots
  (bs4_ prefix = batch-size-4 runs).
- results/: Summary tables, per-run metrics, and
  per-epoch training histories.

## Reproducing the Experiments

Run from this directory with the authorized dataset at
data/raw/EchoNet-Dynamic.

    # five main experiments
    EPOCHS=5 bash src/run_all.sh

    # frame order (ordered, shuffled, repeat)
    python src/train.py --data_dir data/raw/EchoNet-Dynamic \
      --model r2plus1d_18 --frames 16 --pretrained --epochs 5 \
      --batch_size 4 --frame_mode shuffled

The original medical dataset, model checkpoints, and
per-video predictions are not included in this repository.