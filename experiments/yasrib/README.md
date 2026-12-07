# EchoNet-Dynamic: Experimental Investigation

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
- Mean EF: 55.75%
- Missing values: 0
- Duplicate records: 0

## Environment

- GPU: NVIDIA A10
- Python: 3.10.12
- PyTorch: 2.7.0
- OpenCV: 4.11.0
- Framework: PyTorch and Torchvision

## Completed Work

- Dataset quality assessment and exploratory data analysis.
- Five dataset visualization graphs.
- Statistical mean EF baseline.
- Configurable video data loader.
- R(2+1)D-18 model implementation.
- GPU training and validation pipeline.
- Automatic checkpoint selection.
- Ordered-frame and repeated-frame experiments.

## Experimental Configuration

- Architecture: R(2+1)D-18
- Epochs: 5
- Batch size: 8
- Learning rate: 0.0001
- Optimizer: Adam
- Loss function: MSE
- Image resolution: 112 x 112
- Sampling window: 32 source frames
- Random seed: 42
- Checkpoint selection: Lowest validation MSE

## Preliminary Validation Results

| Experiment | MAE | MSE | Best Epoch |
|---|---:|---:|---:|
| Mean EF baseline | 9.1832 | 151.4155 | N/A |
| E1: Pretrained ordered 16 frames | 4.9509 | 45.0710 | 5 |
| E2: Pretrained repeated 16 frames | 7.3248 | 92.7253 | 3 |

Baseline MSE is approximate, calculated from the reported RMSE.

## Preliminary Findings

The ordered-frame model achieved approximately 32.4% lower
validation MAE than the repeated-frame model.

This suggests that temporal video information contributes
to more accurate ejection fraction prediction. Final test
evaluation is still pending.

## Remaining Experiments

- E3: Pretrained shuffled 16 frames.
- E4: Pretrained ordered 8 frames.
- E5: Pretrained ordered 32 frames.
- E6: Non-pretrained ordered 16 frames.
- Final test evaluation and comparative analysis.

## Directory Structure

- src/: Python implementation.
- figures/: Dataset visualizations.
- results/: Statistical summaries and training histories.

## Reproducing the Experiments

Run the following commands from this directory after setting
up the Python environment and linking the authorized dataset
as data/.

    python src/eda.py
    python src/baseline.py

    python src/train.py --name E1_pretrained_ordered_16 \
      --frames 16 --mode ordered --pretrained \
      --epochs 5 --batch-size 8 --workers 4

    python src/train.py --name E2_pretrained_repeated_16 \
      --frames 16 --mode repeated --pretrained \
      --epochs 5 --batch-size 8 --workers 4

The original medical dataset and model checkpoints are not
included in this repository.
