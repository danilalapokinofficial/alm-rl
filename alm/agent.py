import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as td
import numpy as np

from .models import Encoder, LatentDynamics, RewardModel, Classifier, Critic, Actor
from .replay_buffer import ReplayBuffer
from . import utils


def lambda_returns(reward, discount, q_values, bootstrap, horizon, lam=0.95):
    """Compute lambda-returns for imagined trajectories."""
    next_values = torch.cat([q_values[1:], bootstrap[None]], 0)
    inputs = reward + discount * next_values * (1 - lam)
    last = bootstrap
    returns = []
    for t in reversed(range(horizon)):
        last = inputs[t] + discount[t] * lam * last
        returns.append(last)
    return torch.stack(list(reversed(returns)), dim=0)


class ALMAgent:
    def __init__(
        self,
        device,
        obs_dim,
        action_dim,
        action_low=-1.0,
        action_high=1.0,
        # buffer
        buffer_size=100_000,
        batch_size=512,
        # architecture
        latent_dim=50,
        hidden_dim=512,
        model_hidden_dim=1024,
        # learning
        gamma=0.99,
        tau=0.005,
        lr=1e-4,
        max_grad_norm=100.0,
        seq_len=3,
        lambda_cost=0.1,
        # exploration
        expl_start=1.0,
        expl_end=0.1,
        expl_duration=100_000,
        stddev_clip=0.3,
        # ablation flags
        use_kl=True,
        use_classifier=True,
    ):
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.max_grad_norm = max_grad_norm
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.lambda_cost = lambda_cost
        self.expl_start = expl_start
        self.expl_end = expl_end
        self.expl_duration = expl_duration
        self.stddev_clip = stddev_clip
        self.use_kl = use_kl
        self.use_classifier = use_classifier

        # replay buffer
        self.env_buffer = ReplayBuffer(buffer_size, obs_dim, action_dim)

        # networks
        self.encoder = Encoder(obs_dim, hidden_dim, latent_dim).to(device)
        self.encoder_target = Encoder(obs_dim, hidden_dim, latent_dim).to(device)
        utils.hard_update(self.encoder_target, self.encoder)

        self.model = LatentDynamics(latent_dim, action_dim, model_hidden_dim).to(device)
        self.reward_model = RewardModel(latent_dim, action_dim, hidden_dim).to(device)
        self.classifier = Classifier(latent_dim, action_dim, hidden_dim).to(device)

        self.critic = Critic(latent_dim, action_dim, hidden_dim).to(device)
        self.critic_target = Critic(latent_dim, action_dim, hidden_dim).to(device)
        utils.hard_update(self.critic_target, self.critic)

        self.actor = Actor(latent_dim, action_dim, hidden_dim, action_low, action_high).to(device)

        # parameter groups
        self.world_model_list = [self.model, self.encoder]
        self.reward_list = [self.reward_model, self.classifier]
        self.actor_list = [self.actor]
        self.critic_list = [self.critic]

        # optimizers
        self.model_opt = torch.optim.Adam(utils.get_parameters(self.world_model_list), lr=lr)
        self.reward_opt = torch.optim.Adam(utils.get_parameters(self.reward_list), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

    # ---- interaction ----

    def get_action(self, state, step, eval_mode=False):
        std = utils.linear_schedule(self.expl_start, self.expl_end, self.expl_duration, step)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            z = self.encoder(state_t).sample()
            dist = self.actor(z, std)
            action = dist.mean if eval_mode else dist.sample(clip=None)
        return action.cpu().numpy()[0]

    # ---- update ----

    def update(self, step):
        std = utils.linear_schedule(self.expl_start, self.expl_end, self.expl_duration, step)
        metrics = {}

        # Phase 1: update encoder + dynamics model
        self._update_representation(std, step, metrics)

        # Phase 2: update reward, classifier, critic, actor
        self._update_rest(std, step, metrics)

        # target network updates
        utils.soft_update(self.encoder_target, self.encoder, self.tau)
        utils.soft_update(self.critic_target, self.critic, self.tau)

        return metrics

    def _update_representation(self, std, step, metrics):
        state_seq, action_seq, reward_seq, next_state_seq, done_seq = \
            self.env_buffer.sample_seq(self.seq_len, self.batch_size)

        state_seq = torch.FloatTensor(state_seq).to(self.device)
        next_state_seq = torch.FloatTensor(next_state_seq).to(self.device)
        action_seq = torch.FloatTensor(action_seq).to(self.device)

        # ALM loss: KL consistency + reward prediction + terminal Q value
        z_dist = self.encoder(state_seq[0])
        z = z_dist.rsample()
        alm_loss = 0

        for t in range(self.seq_len):
            # KL between model prediction and target encoder
            if self.use_kl:
                z_next_prior_dist = self.model(z, action_seq[t])
                with torch.no_grad():
                    z_next_target_dist = self.encoder_target(next_state_seq[t])
                kl = td.kl_divergence(z_next_prior_dist, z_next_target_dist).unsqueeze(-1)
                alm_loss = alm_loss + kl
                z = z_next_prior_dist.rsample()
            else:
                z_next_prior_dist = self.model(z, action_seq[t])
                z = z_next_prior_dist.rsample()

            # reward prediction (frozen reward model)
            with utils.FreezeParameters(self.reward_list):
                r_pred = self.reward_model(z if not self.use_kl else z_next_prior_dist.rsample(), action_seq[t])
            alm_loss = alm_loss - r_pred

        # terminal Q value (frozen critic)
        with torch.no_grad():
            action_dist = self.actor(z, std)
            a_terminal = action_dist.sample(clip=self.stddev_clip)
        with utils.FreezeParameters(self.critic_list):
            Q1, Q2 = self.critic(z, a_terminal)
            Q = torch.min(Q1, Q2)
        alm_loss = alm_loss + (-Q)

        alm_loss = alm_loss.mean()

        self.model_opt.zero_grad()
        alm_loss.backward()
        model_grad_norm = nn.utils.clip_grad_norm_(
            utils.get_parameters(self.world_model_list), max_norm=self.max_grad_norm
        )
        self.model_opt.step()

        metrics['alm_loss'] = alm_loss.item()
        metrics['model_grad_norm'] = model_grad_norm.item()

    def _update_rest(self, std, step, metrics):
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = \
            self.env_buffer.sample(self.batch_size)

        state_batch = torch.FloatTensor(state_batch).to(self.device)
        next_state_batch = torch.FloatTensor(next_state_batch).to(self.device)
        action_batch = torch.FloatTensor(action_batch).to(self.device)
        reward_batch = torch.FloatTensor(reward_batch).to(self.device)
        done_batch = torch.FloatTensor(done_batch.astype(np.float32)).to(self.device)
        discount_batch = self.gamma * (1 - done_batch)

        with torch.no_grad():
            z_dist = self.encoder_target(state_batch)
            z_next_prior_dist = self.model(z_dist.sample(), action_batch)
            z_next_dist = self.encoder_target(next_state_batch)

        # update reward model + classifier
        self._update_reward(
            z_dist.sample(), action_batch, reward_batch,
            z_next_dist.sample(), z_next_prior_dist.sample(), metrics
        )

        # update critic
        self._update_critic(
            z_dist.sample(), action_batch, reward_batch,
            z_next_dist.sample(), discount_batch, std, metrics
        )

        # update actor
        self._update_actor(z_dist.sample(), std, metrics)

    def _update_reward(self, z, action, reward, z_next_enc, z_next_model, metrics):
        # extrinsic reward loss
        reward_pred = self.reward_model(z, action)
        reward_loss = F.mse_loss(reward_pred, reward.unsqueeze(-1))

        # classifier loss
        classifier_loss = torch.tensor(0.0, device=self.device)
        if self.use_classifier:
            batch_size = z.shape[0]
            false_idx = np.random.choice(batch_size, batch_size // 2, replace=False)
            z_next_target = z_next_enc.clone()
            z_next_target[false_idx] = z_next_model[false_idx]

            labels = torch.ones(batch_size, dtype=torch.long, device=self.device)
            labels[false_idx] = 0

            logits = self.classifier(z, action, z_next_target)
            classifier_loss = nn.CrossEntropyLoss()(logits, labels)

        self.reward_opt.zero_grad()
        (reward_loss + classifier_loss).backward()
        nn.utils.clip_grad_norm_(utils.get_parameters(self.reward_list), max_norm=self.max_grad_norm)
        self.reward_opt.step()

        metrics['reward_loss'] = reward_loss.item()
        metrics['classifier_loss'] = classifier_loss.item()

    def _update_critic(self, z, action, reward, z_next, discount, std, metrics):
        with torch.no_grad():
            next_action_dist = self.actor(z_next, std)
            next_action = next_action_dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(z_next, next_action)
            target_V = torch.min(target_Q1, target_Q2)
            target_Q = reward.unsqueeze(-1) + discount.unsqueeze(-1) * target_V

        Q1, Q2 = self.critic(z, action)
        critic_loss = (F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)) / 2

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(utils.get_parameters(self.critic_list), max_norm=self.max_grad_norm)
        self.critic_opt.step()

        metrics['critic_loss'] = critic_loss.item()

    def _update_actor(self, z_batch, std, metrics):
        # imagination rollout through learned model
        z_seq = [z_batch]
        action_seq = []

        with utils.FreezeParameters([self.model]):
            for t in range(self.seq_len):
                action_dist = self.actor(z_batch.detach(), std)
                a = action_dist.sample(self.stddev_clip)
                z_batch = self.model(z_batch, a).rsample()
                action_seq.append(a)
                z_seq.append(z_batch)

            # final action
            action_dist = self.actor(z_batch.detach(), std)
            a = action_dist.sample(self.stddev_clip)
            action_seq.append(a)

        z_seq = torch.stack(z_seq, dim=0)
        action_seq = torch.stack(action_seq, dim=0)

        with utils.FreezeParameters([self.model, self.reward_model, self.classifier, self.critic]):
            reward = self.reward_model(z_seq[:-1], action_seq[:-1])

            if self.use_classifier:
                kl_reward = self.classifier.get_reward(z_seq[:-1], action_seq[:-1], z_seq[1:].detach())
            else:
                kl_reward = torch.zeros_like(reward)

            discount = self.gamma * torch.ones_like(reward)
            Q1, Q2 = self.critic(z_seq, action_seq.detach())
            q_values = torch.min(Q1, Q2)

            returns = lambda_returns(
                reward + self.lambda_cost * kl_reward,
                discount, q_values[:-1], q_values[-1], self.seq_len
            )
            discount_cumulative = torch.cat([torch.ones_like(discount[:1]), discount])
            discount_cumulative = torch.cumprod(discount_cumulative[:-1], 0)
            actor_loss = -torch.mean(discount_cumulative * returns)

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(utils.get_parameters(self.actor_list), max_norm=self.max_grad_norm)
        self.actor_opt.step()

        metrics['actor_loss'] = actor_loss.item()

    # ---- save / load ----

    def get_save_dict(self):
        return {
            "encoder": self.encoder.state_dict(),
            "encoder_target": self.encoder_target.state_dict(),
            "model": self.model.state_dict(),
            "reward_model": self.reward_model.state_dict(),
            "classifier": self.classifier.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor": self.actor.state_dict(),
        }

    def load_save_dict(self, saved_dict):
        self.encoder.load_state_dict(saved_dict["encoder"])
        self.encoder_target.load_state_dict(saved_dict["encoder_target"])
        self.model.load_state_dict(saved_dict["model"])
        self.reward_model.load_state_dict(saved_dict["reward_model"])
        self.classifier.load_state_dict(saved_dict["classifier"])
        self.critic.load_state_dict(saved_dict["critic"])
        self.critic_target.load_state_dict(saved_dict["critic_target"])
        self.actor.load_state_dict(saved_dict["actor"])
