import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td

from . import utils


class Encoder(nn.Module):
    """Stochastic encoder: s -> N(mu, std)  in latent space."""
    def __init__(self, state_dim, hidden_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        self.std_min = 0.1
        self.std_max = 10.0
        self.apply(utils.weight_init)

    def forward(self, x):
        x = self.encoder(x)
        mean, std = torch.chunk(x, 2, -1)
        mean = 30 * torch.tanh(mean / 30)
        std = self.std_max - F.softplus(self.std_max - std)
        std = self.std_min + F.softplus(std - self.std_min)
        return td.independent.Independent(td.Normal(mean, std), 1)


class LatentDynamics(nn.Module):
    """Latent dynamics model: (z, a) -> N(mu, std) predicting next z."""
    def __init__(self, latent_dim, action_dim, hidden_dim, num_layers=2):
        super().__init__()
        self.std_min = 0.1
        self.std_max = 10.0
        layers = [nn.Linear(latent_dim + action_dim, hidden_dim), nn.ELU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ELU()]
        layers += [nn.Linear(hidden_dim, 2 * latent_dim)]
        self.model = nn.Sequential(*layers)
        self.apply(utils.weight_init)

    def forward(self, z, action):
        x = torch.cat([z, action], dim=-1)
        x = self.model(x)
        mean, std = torch.chunk(x, 2, -1)
        mean = 30 * torch.tanh(mean / 30)
        std = self.std_max - F.softplus(self.std_max - std)
        std = self.std_min + F.softplus(std - self.std_min)
        return td.independent.Independent(td.Normal(mean, std), 1)


class RewardModel(nn.Module):
    """Reward predictor: (z, a) -> scalar reward."""
    def __init__(self, latent_dim, action_dim, hidden_dim):
        super().__init__()
        self.reward = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.Tanh(), nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(), nn.Linear(hidden_dim, 1),
        )
        self.apply(utils.weight_init)

    def forward(self, z, a):
        return self.reward(torch.cat([z, a], -1))


class Classifier(nn.Module):
    """Discriminator between encoder and model latent states.
    Outputs 2 logits: class 0 = model, class 1 = encoder."""
    def __init__(self, latent_dim, action_dim, hidden_dim):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(2 * latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.Tanh(), nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(), nn.Linear(hidden_dim, 2),
        )
        self.apply(utils.weight_init)

    def forward(self, z, a, z_next):
        x = torch.cat([z, a, z_next], -1)
        return self.classifier(x)

    def get_reward(self, z, a, z_next):
        logits = self.forward(z, a, z_next)
        return torch.sub(logits[..., 1], logits[..., 0]).unsqueeze(-1)


class Critic(nn.Module):
    """Double Q-function on (z, a)."""
    def __init__(self, latent_dim, action_dim, hidden_dim):
        super().__init__()
        self.Q1 = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.Tanh(), nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(), nn.Linear(hidden_dim, 1),
        )
        self.Q2 = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.Tanh(), nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(), nn.Linear(hidden_dim, 1),
        )
        self.apply(utils.weight_init)

    def forward(self, z, a):
        x = torch.cat([z, a], -1)
        return self.Q1(x), self.Q2(x)


class Actor(nn.Module):
    """Deterministic actor with exploration noise: z -> TruncatedNormal(mean, std)."""
    def __init__(self, latent_dim, action_dim, hidden_dim, action_low, action_high):
        super().__init__()
        self.low = action_low
        self.high = action_high
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.apply(utils.weight_init)

    def forward(self, z, std):
        x = F.elu(self.fc1(z))
        x = F.elu(self.fc2(x))
        mean = torch.tanh(self.mean(x))
        std = torch.ones_like(mean) * std
        return utils.TruncatedNormal(mean, std, self.low, self.high)
