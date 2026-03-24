import numpy as np


class ReplayBuffer:
    """Replay buffer supporting both single-step and K-step sequence sampling."""

    def __init__(self, capacity, obs_dim, action_dim):
        self.capacity = capacity
        self.observation = np.empty((capacity, obs_dim), dtype=np.float32)
        self.next_observation = np.empty((capacity, obs_dim), dtype=np.float32)
        self.action = np.empty((capacity, action_dim), dtype=np.float32)
        self.reward = np.empty((capacity,), dtype=np.float32)
        self.terminal = np.empty((capacity,), dtype=bool)
        self.idx = 0
        self.full = False

    def push(self, state, action, reward, next_state, done):
        self.observation[self.idx] = state
        self.next_observation[self.idx] = next_state
        self.action[self.idx] = action
        self.reward[self.idx] = reward
        self.terminal[self.idx] = done
        self.idx = (self.idx + 1) % self.capacity
        self.full = self.full or self.idx == 0

    def sample(self, batch_size):
        size = self.capacity if self.full else self.idx
        idxes = np.random.randint(0, size, size=batch_size)
        return (
            self.observation[idxes],
            self.action[idxes],
            self.reward[idxes],
            self.next_observation[idxes],
            self.terminal[idxes],
        )

    def sample_seq(self, seq_len, batch_size):
        """Sample batch of contiguous sequences of length seq_len.
        Returns arrays of shape (seq_len, batch_size, dim)."""
        idxes = np.array([self._sample_seq_idx(seq_len) for _ in range(batch_size)])
        vec_idxes = idxes.T.reshape(-1)
        L, B = seq_len, batch_size
        return (
            self.observation[vec_idxes].reshape(L, B, -1),
            self.action[vec_idxes].reshape(L, B, -1),
            self.reward[vec_idxes].reshape(L, B),
            self.next_observation[vec_idxes].reshape(L, B, -1),
            self.terminal[vec_idxes].reshape(L, B),
        )

    def _sample_seq_idx(self, seq_len):
        size = self.capacity if self.full else self.idx
        while True:
            idx = np.random.randint(0, size - seq_len)
            idxs = np.arange(idx, idx + seq_len) % self.capacity
            # skip sequences that cross the write pointer or contain terminal states mid-sequence
            if self.idx not in idxs[1:] and not self.terminal[idxs[:-1]].any():
                return idxs

    def __len__(self):
        return self.capacity if self.full else self.idx
