from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class SimSpec:
    state_dim: int
    action_dim: int
    state_low: np.ndarray
    state_high: np.ndarray
    action_low: np.ndarray
    action_high: np.ndarray
    slew: np.ndarray
    nominal_action: np.ndarray

class BaseBackend:
    spec: SimSpec
    def reset(self, seed: int, fault_id: int, severity: float, onset: int):
        raise NotImplementedError
    def step(self, action: np.ndarray):
        raise NotImplementedError
    def simulate(self, x0, actions, fault_id, severity, start_t=0, seed=0):
        raise NotImplementedError
