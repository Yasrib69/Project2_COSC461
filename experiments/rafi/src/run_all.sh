#!/usr/bin/env bash
# Runs all 5 experiments one after another, then builds the results table/plots.
set -e
cd ~/Project2_COSC461
source .venv/bin/activate
DATA=~/Project2_COSC461/data/raw/EchoNet-Dynamic
EP=${EPOCHS:-10}

python train.py --data_dir $DATA --model r2plus1d_18 --frames 16 --pretrained --epochs $EP
python train.py --data_dir $DATA --model resnet18 --pretrained --epochs $EP
python train.py --data_dir $DATA --model r2plus1d_18 --frames 16 --epochs $EP
python train.py --data_dir $DATA --model r2plus1d_18 --frames 8 --pretrained --epochs $EP
python train.py --data_dir $DATA --model r2plus1d_18 --frames 32 --pretrained --epochs $EP --batch_size 8

python summarize.py
echo "ALL DONE"
