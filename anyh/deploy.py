"""Deployment interface (Sec. 3.2): choose h from deployment signals, execute it asynchronously.

    h_t = g(d_t, o_t),   a_{1:h_t} = pi(o_t, h_t)

Controllers:
    latency_floor(L)       h_min(L) = ceil(2L + m), the shortest stall-free horizon
    LatencyDial            g(L) = clip(ceil(2L + m), 2, H_max), needs no task-outcome labels
    AffineController       g(L, v) = clip(round(alpha L + beta v + gamma), 2, H_max), fitted by
                           least squares to per-condition best horizons from calibration rollouts

AsyncChunkQueue emulates real-time chunking under an inference delay of L control steps: a new
chunk is requested when at most L actions remain, it arrives L steps later, its first L actions
(already elapsed) are skipped, and the robot holds if the queue runs dry before it arrives.
"""

import math
from typing import Callable, List, Optional, Sequence

import numpy as np


def latency_floor(L: float, margin: float = 2.0) -> int:
    return int(math.ceil(2.0 * L + margin))


class LatencyDial:
    def __init__(self, H_max: int = 32, margin: float = 2.0, h_lo: int = 2):
        self.H_max, self.margin, self.h_lo = H_max, margin, h_lo

    def __call__(self, L: float, v: Optional[float] = None) -> int:
        return int(np.clip(latency_floor(L, self.margin), self.h_lo, self.H_max))


class AffineController:
    def __init__(self, alpha: float = 0.0, beta: float = 0.0, gamma: float = 8.0, H_max: int = 32, h_lo: int = 2):
        self.alpha, self.beta, self.gamma, self.H_max, self.h_lo = alpha, beta, gamma, H_max, h_lo

    @classmethod
    def fit(cls, L: Sequence[float], v: Sequence[float], h_best: Sequence[float], **kw) -> "AffineController":
        X = np.stack([np.asarray(L, float), np.asarray(v, float), np.ones(len(L))], axis=1)
        alpha, beta, gamma = np.linalg.lstsq(X, np.asarray(h_best, float), rcond=None)[0]
        return cls(alpha, beta, gamma, **kw)

    def __call__(self, L: float, v: float = 0.0) -> int:
        return int(np.clip(round(self.alpha * L + self.beta * v + self.gamma), self.h_lo, self.H_max))


class AsyncChunkQueue:
    """Action queue with an emulated inference delay of `latency` control steps.

    Each control step: if `needs_request()`, compute a chunk from the current observation and
    pass it to `submit()`; then execute `pop()`. While no fresh action is available the robot
    executes `hold_fn(last_action)`. The first chunk of an episode is installed without delay.
    """

    def __init__(self, latency: int, hold_fn: Callable[[np.ndarray], np.ndarray]):
        self.latency, self.hold_fn = int(latency), hold_fn
        self.queue: List[np.ndarray] = []
        self.in_flight: Optional[List[np.ndarray]] = None
        self.arrival = 0
        self.t = 0
        self.last: Optional[np.ndarray] = None
        self.stalls = 0

    def _land(self):
        if self.in_flight is not None and self.t >= self.arrival:
            # actions requested L steps ago start at their L-th entry
            self.queue, self.in_flight = self.in_flight, None

    def needs_request(self) -> bool:
        self._land()
        return self.in_flight is None and len(self.queue) <= self.latency

    def submit(self, chunk: np.ndarray):
        if self.last is None or self.latency == 0:  # cold start or no delay
            self.queue = list(chunk)
            return
        if len(chunk) <= self.latency:
            raise ValueError(f"h={len(chunk)} leaves no fresh action under latency {self.latency}")
        self.in_flight, self.arrival = list(chunk[self.latency :]), self.t + self.latency

    def pop(self) -> np.ndarray:
        self._land()
        self.t += 1
        if self.queue:
            self.last = self.queue.pop(0)
            return self.last
        self.stalls += 1
        return self.hold_fn(self.last)
