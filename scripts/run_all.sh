#!/usr/bin/env bash
# All runs behind the results: 4 environments x 4 arms x 3 seeds = 48 runs of 300 cycles (about 9.8M steps each).
# One run takes about 3.7 h on an RTX 3090. Usage: bash scripts/run_all.sh [GPU]   (runs sequentially on one GPU)
set -eu
export CUDA_VISIBLE_DEVICES=${1:-0}
COMMON="--cycles 300 --envs 64 --day 512 --L 128 --night 64 --mb 16 --lr 3e-4 --lam 0.95 --sr-lam 0.8 --clip 0.2 --vf 0.5 --ent 0.01 --aux-w 1"
for s in 0 1 2; do
  for a in none next sr srw; do
    python -m par.train --name 2048_${a}_s$s --env 2048 --aux $a --seed $s --gamma 0.99 --sr-gamma 0.9 $COMMON
    python -m par.train --name snake_${a}_s$s --env snake --aux $a --seed $s --gamma 0.99 --sr-gamma 0.9 $COMMON
    # delayed switch: same discount for RL and SR (so that V = psi.w / (1 - gamma) is a proper critic); reward switch after cycle 200
    python -m par.train --name delay_rand_${a}_s$s --env delay --delay 3 9 --grid 6 --life 60 --switch-at 200 --aux $a --seed $s --gamma 0.95 --sr-gamma 0.95 $COMMON
    python -m par.train --name delay_fixed_${a}_s$s --env delay --delay 6 6 --grid 6 --life 60 --switch-at 200 --aux $a --seed $s --gamma 0.95 --sr-gamma 0.95 $COMMON
  done
done
python -m par.analyze
for t in 2048 snake delay_rand; do python -m par.horizon --tag $t --seed 0; done
