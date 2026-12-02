# Experimental Plan

## Objective

To investigate how temporal information, input frame count,
and transfer learning affect ejection fraction prediction
using the EchoNet-Dynamic dataset.

## Experiment 1: Baseline

- Model: R(2+1)D-18
- Input frames: 16
- Pretrained: Yes
- Sampling period: 2

## Experiment 2: Input Frame Count

Compare model performance using:

- 8 frames
- 16 frames
- 32 frames

All other training settings will remain the same.
With a fixed sampling period, changing the frame count
also changes the duration of the sampled clip.

## Experiment 3: Transfer Learning

Compare two versions of the same model:

- Pretrained R(2+1)D-18
- R(2+1)D-18 trained from scratch

Both models will use 16 input frames.

## Experiment 4: Temporal Information

Compare:

- Sequential video frames
- Repeated single-frame input

Both configurations will use the same model architecture
and input tensor dimensions.

The temporal control requires additional implementation
and confirmation that it is permitted under the dataset
usage agreement.

## Training Configuration

- Epochs: 20
- Batch size: 8
- Learning rate: 0.0001
- Optimizer: Adam
- Loss function: Mean Squared Error
- Random seed: 42
- GPU: NVIDIA A10

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

## Results

| Experiment | Frames | Pretrained | MAE | RMSE | R2 |
|---|---|---|---|---|---|
| Baseline | 16 | Yes | Pending | Pending | Pending |
| Fewer frames | 8 | Yes | Pending | Pending | Pending |
| More frames | 32 | Yes | Pending | Pending | Pending |
| From scratch | 16 | No | Pending | Pending | Pending |
| Temporal control | 16 | Yes | Pending | Pending | Pending |

## Status

The initial dataset loader, model, training pipeline,
and evaluation pipeline have been implemented.

Runtime verification and experiments are pending.
