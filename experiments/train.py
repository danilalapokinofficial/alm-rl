"""
ALM Training Script.

Usage examples:
    # Default: HalfCheetah, K=3
    python experiments/train.py

    # Custom env and horizon
    python experiments/train.py --env_id Walker2d-v4 --seq_len 2 --num_train_steps 200000

    # Ablation: no KL term
    python experiments/train.py --no_kl --exp_name ablation_no_kl

    # Ablation: no classifier
    python experiments/train.py --no_classifier --exp_name ablation_no_classifier
"""
import argparse
import os
import sys
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alm.agent import ALMAgent
from alm.utils import get_device, set_seed
from experiments.configs import ALMConfig


def make_env(env_id):
    return gym.make(env_id)


def evaluate(env, agent, step, num_episodes=5):
    returns = []
    for _ in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            action = agent.get_action(state, step, eval_mode=True)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        returns.append(total_reward)
    return np.array(returns)


def train(cfg: ALMConfig):
    device = get_device()
    set_seed(cfg.seed)
    print(f"Device: {device}")
    print(f"Env: {cfg.env_id}, seq_len={cfg.seq_len}, steps={cfg.num_train_steps}")
    print(f"use_kl={cfg.use_kl}, use_classifier={cfg.use_classifier}")

    # environments
    train_env = make_env(cfg.env_id)
    eval_env = make_env(cfg.env_id)

    obs_dim = train_env.observation_space.shape[0]
    action_dim = train_env.action_space.shape[0]
    action_low = float(train_env.action_space.low[0])
    action_high = float(train_env.action_space.high[0])

    # agent
    agent = ALMAgent(
        device=device,
        obs_dim=obs_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
        buffer_size=cfg.buffer_size,
        batch_size=cfg.batch_size,
        latent_dim=cfg.latent_dim,
        hidden_dim=cfg.hidden_dim,
        model_hidden_dim=cfg.model_hidden_dim,
        gamma=cfg.gamma,
        tau=cfg.tau,
        lr=cfg.lr,
        max_grad_norm=cfg.max_grad_norm,
        seq_len=cfg.seq_len,
        lambda_cost=cfg.lambda_cost,
        expl_start=cfg.expl_start,
        expl_end=cfg.expl_end,
        expl_duration=cfg.expl_duration,
        stddev_clip=cfg.stddev_clip,
        use_kl=cfg.use_kl,
        use_classifier=cfg.use_classifier,
    )

    # logging
    exp_name = cfg.exp_name or f"alm_{cfg.env_id}_K{cfg.seq_len}_s{cfg.seed}"
    if not cfg.use_kl:
        exp_name += "_noKL"
    if not cfg.use_classifier:
        exp_name += "_noCLS"
    log_dir = os.path.join("runs", exp_name)
    writer = SummaryWriter(log_dir=log_dir)
    print(f"Logging to: {log_dir}")

    # tracking
    state, _ = train_env.reset()
    episode_return = 0
    episode_num = 0
    episode_steps = 0
    recent_returns = deque(maxlen=10)  # last 10 episode returns
    last_metrics = {}
    start_time = time.time()

    # exploration phase: random actions
    print(f"\n--- Exploration phase ({cfg.explore_steps} steps) ---")
    for step in tqdm(range(1, cfg.explore_steps + 1), desc="Explore", ncols=100):
        action = train_env.action_space.sample()
        next_state, reward, terminated, truncated, info = train_env.step(action)
        done = terminated or truncated
        agent.env_buffer.push(state, action, reward, next_state,
                              False if truncated and not terminated else terminated)
        episode_return += reward
        if done:
            episode_num += 1
            recent_returns.append(episode_return)
            state, _ = train_env.reset()
            episode_return = 0
        else:
            state = next_state

    print(f"Buffer filled: {len(agent.env_buffer)} transitions, {episode_num} episodes")

    # initial eval
    eval_returns = evaluate(eval_env, agent, 0, cfg.num_eval_episodes)
    print(f"Step 0 | Eval: {eval_returns.mean():.1f} +/- {eval_returns.std():.1f}")
    writer.add_scalar("eval/return_mean", eval_returns.mean(), 0)
    writer.add_scalar("eval/return_std", eval_returns.std(), 0)

    # training loop
    total_train_steps = cfg.num_train_steps - cfg.explore_steps
    print(f"\n--- Training phase ({total_train_steps} steps) ---")
    pbar = tqdm(range(1, total_train_steps + 1), desc="Train", ncols=120)

    for step in pbar:
        action = agent.get_action(state, step)
        next_state, reward, terminated, truncated, info = train_env.step(action)
        done = terminated or truncated
        agent.env_buffer.push(state, action, reward, next_state,
                              False if truncated and not terminated else terminated)
        episode_return += reward
        episode_steps += 1

        # agent update
        metrics = agent.update(step)
        last_metrics = metrics

        if done:
            episode_num += 1
            recent_returns.append(episode_return)
            writer.add_scalar("train/episode_return", episode_return, step)
            writer.add_scalar("train/episode_num", episode_num, step)
            writer.add_scalar("train/episode_length", episode_steps, step)
            state, _ = train_env.reset()
            episode_return = 0
            episode_steps = 0
        else:
            state = next_state

        # update progress bar
        if step % 100 == 0:
            avg_ret = np.mean(recent_returns) if recent_returns else 0
            pbar.set_postfix({
                'ep': episode_num,
                'avg_ret': f'{avg_ret:.0f}',
                'alm': f'{last_metrics.get("alm_loss", 0):.1f}',
                'crt': f'{last_metrics.get("critic_loss", 0):.2f}',
            })

        # tensorboard logging
        if step % cfg.log_interval == 0:
            for k, v in metrics.items():
                writer.add_scalar(f"train/{k}", v, step)
            elapsed = time.time() - start_time
            fps = step / elapsed
            writer.add_scalar("train/fps", fps, step)
            if recent_returns:
                writer.add_scalar("train/avg_return_10ep", np.mean(recent_returns), step)

        # evaluation
        if step % cfg.eval_interval == 0:
            eval_returns = evaluate(eval_env, agent, step, cfg.num_eval_episodes)
            writer.add_scalar("eval/return_mean", eval_returns.mean(), step)
            writer.add_scalar("eval/return_std", eval_returns.std(), step)
            elapsed = time.time() - start_time
            avg_train = np.mean(recent_returns) if recent_returns else 0
            tqdm.write(
                f"  Step {step:>7d}/{total_train_steps} | "
                f"Eval: {eval_returns.mean():>7.1f} +/- {eval_returns.std():>5.1f} | "
                f"Train avg(10ep): {avg_train:>7.1f} | "
                f"Time: {elapsed:>5.0f}s | FPS: {step/elapsed:.0f}"
            )

        # checkpoint
        if cfg.save_checkpoint and step % cfg.save_interval == 0:
            ckpt_dir = os.path.join(log_dir, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(agent.get_save_dict(), os.path.join(ckpt_dir, f"step_{step}.pt"))

    pbar.close()

    # final eval
    eval_returns = evaluate(eval_env, agent, step, cfg.num_eval_episodes)
    print(f"\nFinal eval: {eval_returns.mean():.1f} +/- {eval_returns.std():.1f}")
    writer.add_scalar("eval/return_mean", eval_returns.mean(), step)

    # save final model
    os.makedirs(os.path.join(log_dir, "checkpoints"), exist_ok=True)
    torch.save(agent.get_save_dict(), os.path.join(log_dir, "checkpoints", "final.pt"))

    writer.close()
    train_env.close()
    eval_env.close()
    print("Training complete!")
    return eval_returns


def parse_args():
    parser = argparse.ArgumentParser(description="ALM Training")
    parser.add_argument("--env_id", type=str, default="HalfCheetah-v4")
    parser.add_argument("--seq_len", type=int, default=3)
    parser.add_argument("--num_train_steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--buffer_size", type=int, default=100_000)
    parser.add_argument("--eval_interval", type=int, default=5000)
    parser.add_argument("--explore_steps", type=int, default=5000)
    parser.add_argument("--no_kl", action="store_true", help="Ablation: remove KL term")
    parser.add_argument("--no_classifier", action="store_true", help="Ablation: remove classifier")
    parser.add_argument("--exp_name", type=str, default=None)
    parser.add_argument("--save_checkpoint", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = ALMConfig(
        env_id=args.env_id,
        seq_len=args.seq_len,
        num_train_steps=args.num_train_steps,
        seed=args.seed,
        batch_size=args.batch_size,
        lr=args.lr,
        buffer_size=args.buffer_size,
        eval_interval=args.eval_interval,
        explore_steps=args.explore_steps,
        use_kl=not args.no_kl,
        use_classifier=not args.no_classifier,
        exp_name=args.exp_name,
        save_checkpoint=args.save_checkpoint,
    )
    train(cfg)
