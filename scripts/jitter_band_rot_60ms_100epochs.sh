#!/usr/bin/env bash
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
run_dir="$PWD/outputs/jitter_band_rot_60ms_100epochs_$(date +%Y%m%d_%H%M%S)"

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
/home/elijah0708/emg2qwerty-env/bin/python -m emg2qwerty.train \
  user=single_user model=tds_conv_ctc transforms=jitter_band_rot \
  temporal_jitter.max_offset=120 \
  dataset.root=/home/elijah0708/emg2qwerty/data \
  trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=100 \
  "hydra.run.dir=$run_dir" hydra.job.chdir=true \
  "callbacks.1.dirpath=$run_dir/checkpoints"
