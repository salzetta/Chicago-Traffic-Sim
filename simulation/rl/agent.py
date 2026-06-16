from __future__ import annotations
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from .buffer import ReplayBuffer

# ── Action space ─────────────────────────────────────────────────────────────
# Fine-grained green durations: 5.0 s to 90.0 s in 0.1 s increments → 851 choices.
# Direction alternation is enforced by the traffic-light cycle, not by this list.
GREEN_DURATIONS: list = [round(5.0 + i * 0.1, 1) for i in range(851)]

# ── State layout ─────────────────────────────────────────────────────────────
# Local (7 features):
#   ns_queue_norm, ns_stall_norm, ns_is_green,
#   ew_queue_norm, ew_stall_norm, ew_is_green,
#   ramp_dist_norm
# Neighbor (6 features × MAX_NEIGHBORS):
#   ns_queue_norm, ns_stall_norm, ns_is_green,
#   ew_queue_norm, ew_stall_norm, ew_is_green
MAX_NEIGHBORS = 4
_LOCAL_DIM = 17  # 11 original + 6 left-turn features (ns_left/ew_left: queue, stall, is_green)
_NBR_DIM = 3     # green_aligned, phase_elapsed_norm, phase_remaining_norm
STATE_DIM = _LOCAL_DIM + MAX_NEIGHBORS * _NBR_DIM   # = 29
QUEUE_NORM_CAP = 50.0       # queue counts clipped to [0, QUEUE_NORM_CAP]
MAX_RAMP_DIST_M = 1000.0    # ramp distance saturates at 1 km → feature = 1.0
STALL_NORM_S = 180.0        # 3-minute stall → feature = 1.0
PHASE_NORM_S = 90.0         # max green duration → normalises phase elapsed/remaining


class _DQNNet(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedDQNAgent:
    """
    Single DQN whose weights are shared across every intersection in the city.

    Each intersection is an independent actor that observes its own local state
    (queue depths + up to 4 downstream neighbors) and picks a green duration.
    Sharing weights means every green-phase decision contributes a training
    sample to the same network, giving far more data per wall-clock second than
    training one network per intersection.

    Standard DQN with:
      - ε-greedy exploration
      - Experience replay (20k transitions)
      - Separate target network synced every TARGET_SYNC_EVERY updates
      - Huber loss + gradient clipping
    """

    TARGET_SYNC_EVERY = 500   # hard update target net every N gradient steps
    BATCH_SIZE = 64
    GAMMA = 0.99
    LR = 1e-3

    def __init__(self):
        n_actions = len(GREEN_DURATIONS)
        self.q_net    = _DQNNet(STATE_DIM, n_actions)
        self.target_net = _DQNNet(STATE_DIM, n_actions)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = Adam(self.q_net.parameters(), lr=self.LR)
        self.buffer = ReplayBuffer(capacity=20_000)
        self._update_count = 0

    # ── Inference ─────────────────────────────────────────────────────────────

    def act(self, state: np.ndarray, epsilon: float) -> int:
        """ε-greedy action selection."""
        if random.random() < epsilon:
            return random.randrange(len(GREEN_DURATIONS))
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0)
            return int(self.q_net(t).argmax(dim=1).item())

    # ── Training ──────────────────────────────────────────────────────────────

    def update(self) -> Optional[float]:
        """One gradient step. Returns loss, or None if buffer is too small."""
        if len(self.buffer) < self.BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.BATCH_SIZE)

        s  = torch.FloatTensor(states)
        a  = torch.LongTensor(actions).unsqueeze(1)
        r  = torch.FloatTensor(rewards)
        s_ = torch.FloatTensor(next_states)
        d  = torch.BoolTensor(dones)

        # Predicted Q(s, a)
        q_pred = self.q_net(s).gather(1, a).squeeze(1)

        # Target: r  +  γ · max_a' Q_target(s', a')
        with torch.no_grad():
            q_next = self.target_net(s_).max(dim=1)[0]
            q_next[d] = 0.0
            q_target = r + self.GAMMA * q_next

        loss = F.smooth_l1_loss(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        self._update_count += 1
        if self._update_count % self.TARGET_SYNC_EVERY == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss.item()

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        torch.save({"q_net": self.q_net.state_dict()}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["q_net"])
