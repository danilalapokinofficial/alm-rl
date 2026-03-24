from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ALMConfig:
    # environment
    env_id: str = "HalfCheetah-v4"
    max_episode_steps: int = 1000

    # training
    num_train_steps: int = 300_000
    explore_steps: int = 5000
    seed: int = 1

    # buffer
    buffer_size: int = 100_000
    batch_size: int = 512

    # architecture
    latent_dim: int = 50
    hidden_dim: int = 512
    model_hidden_dim: int = 1024

    # learning
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 1e-4
    max_grad_norm: float = 100.0
    seq_len: int = 3
    lambda_cost: float = 0.1

    # exploration
    expl_start: float = 1.0
    expl_end: float = 0.1
    expl_duration: int = 100_000
    stddev_clip: float = 0.3

    # evaluation
    eval_interval: int = 5000
    num_eval_episodes: int = 5

    # logging
    log_interval: int = 500
    save_checkpoint: bool = False
    save_interval: int = 50_000

    # ablation flags
    use_kl: bool = True
    use_classifier: bool = True

    # experiment name (auto-generated if None)
    exp_name: Optional[str] = None
