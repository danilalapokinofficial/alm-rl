#!/bin/bash
# ============================================================
#  ALM — запуск всех экспериментов
#  Использование: bash run_all.sh
# ============================================================

set -e

echo "============================================================"
echo " ALM Experiments — Full Run"
echo "============================================================"

# === Эксперимент 1: Sample Efficiency (3 среды x 3 сида) ===
echo ""
echo "=== Experiment 1: Sample Efficiency ==="

for env in HalfCheetah-v4 Hopper-v4 Walker2d-v4; do
    for seed in 1 2 3; do
        echo "--- $env seed=$seed ---"
        python experiments/train.py --env_id $env --num_train_steps 300000 --seed $seed
    done
done

# === Эксперимент 2: Ablation ===
echo ""
echo "=== Experiment 2: Ablation Study ==="

echo "--- Full ALM ---"
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1 --exp_name ablation_full

echo "--- No KL ---"
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1 --no_kl --exp_name ablation_no_kl

echo "--- No Classifier ---"
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1 --no_classifier --exp_name ablation_no_cls

# === Эксперимент 3: Rollout K ===
echo ""
echo "=== Experiment 3: Rollout Horizon K ==="

for K in 1 2 3; do
    echo "--- K=$K ---"
    python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seq_len $K --seed 1 --exp_name rollout_K$K
done

echo ""
echo "============================================================"
echo " All experiments complete! Results in runs/"
echo " Now open report.ipynb to see plots."
echo "============================================================"
