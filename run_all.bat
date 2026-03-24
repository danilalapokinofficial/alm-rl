@echo off
REM ============================================================
REM  ALM — запуск всех экспериментов на Windows (RTX 4070)
REM  Из корня проекта: run_all.bat
REM ============================================================

echo ============================================================
echo  ALM Experiments — Full Run
echo  GPU: RTX 4070 (CUDA)
echo ============================================================

REM --- Эксперимент 1: Sample Efficiency (3 среды x 3 сида = 9 запусков) ---
echo.
echo === Experiment 1: Sample Efficiency ===

echo [1/9] HalfCheetah seed=1
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1

echo [2/9] HalfCheetah seed=2
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 2

echo [3/9] HalfCheetah seed=3
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 3

echo [4/9] Hopper seed=1
python experiments/train.py --env_id Hopper-v4 --num_train_steps 300000 --seed 1

echo [5/9] Hopper seed=2
python experiments/train.py --env_id Hopper-v4 --num_train_steps 300000 --seed 2

echo [6/9] Hopper seed=3
python experiments/train.py --env_id Hopper-v4 --num_train_steps 300000 --seed 3

echo [7/9] Walker2d seed=1
python experiments/train.py --env_id Walker2d-v4 --num_train_steps 300000 --seed 1

echo [8/9] Walker2d seed=2
python experiments/train.py --env_id Walker2d-v4 --num_train_steps 300000 --seed 2

echo [9/9] Walker2d seed=3
python experiments/train.py --env_id Walker2d-v4 --num_train_steps 300000 --seed 3

REM --- Эксперимент 2: Ablation (3 запуска) ---
echo.
echo === Experiment 2: Ablation Study ===

echo [1/3] Full ALM
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1 --exp_name ablation_full

echo [2/3] No KL term
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1 --no_kl --exp_name ablation_no_kl

echo [3/3] No Classifier
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seed 1 --no_classifier --exp_name ablation_no_cls

REM --- Эксперимент 3: Rollout Length K (3 запуска) ---
echo.
echo === Experiment 3: Rollout Horizon K ===

echo [1/3] K=1
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seq_len 1 --seed 1 --exp_name rollout_K1

echo [2/3] K=2
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seq_len 2 --seed 1 --exp_name rollout_K2

echo [3/3] K=3
python experiments/train.py --env_id HalfCheetah-v4 --num_train_steps 300000 --seq_len 3 --seed 1 --exp_name rollout_K3

echo.
echo ============================================================
echo  All experiments complete! Results in runs/
echo  Now open report.ipynb to see plots.
echo ============================================================
pause
