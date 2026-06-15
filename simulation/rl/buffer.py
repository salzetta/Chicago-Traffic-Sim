from __future__ import annotations
import random
from collections import deque
from typing import Tuple

import numpy as np


class ReplayBuffer:
    """Fixed-size circular buffer for DQN experience replay."""

    def __init__(self, capacity: int = 20_000):
        self._buf: deque = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool = False,
    ) -> None:
        self._buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        batch = random.sample(self._buf, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=bool),
        )

    def __len__(self) -> int:
        return len(self._buf)
