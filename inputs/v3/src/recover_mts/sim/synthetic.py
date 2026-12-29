from __future__ import annotations
import numpy as np
from .base import BaseBackend, SimSpec

class SyntheticProcessBackend(BaseBackend):
    """Small nonlinear closed-loop-like system used to validate the pipeline end-to-end.
    It is NOT a substitute for the final TEP experiments.
    """
    def __init__(self, noise_std=0.015):
        self.noise_std = noise_std
        self.A = np.array([
            [0.88, 0.08, 0.00, 0.00, 0.00, 0.00],
            [0.04, 0.90, 0.06, 0.00, 0.00, 0.00],
            [0.00, 0.05, 0.87, 0.06, 0.00, 0.00],
            [0.00, 0.00, 0.05, 0.89, 0.04, 0.00],
            [0.00, 0.00, 0.00, 0.06, 0.88, 0.05],
            [0.03, 0.00, 0.00, 0.00, 0.04, 0.90],
        ], dtype=float)
        self.B = np.array([
            [ 0.22,  0.00, -0.03],
            [ 0.10, -0.18,  0.00],
            [ 0.00,  0.21,  0.02],
            [-0.04,  0.07,  0.20],
            [ 0.00, -0.03,  0.22],
            [ 0.15,  0.00, -0.16],
        ], dtype=float)
        self.N = np.zeros((3,6,6), dtype=float)
        self.N[0,0,0] = 0.035; self.N[0,1,0] = 0.020
        self.N[1,2,2] = -0.040; self.N[1,3,2] = 0.025
        self.N[2,4,4] = 0.035; self.N[2,5,5] = -0.030
        self.fault_vectors = np.array([
            [ 0.13,  0.05, 0, 0, 0, 0],
            [ 0, 0.10, 0.12, 0.04, 0, 0],
            [ 0, 0, 0, 0.12, 0.10, 0.05],
            [ 0.09, 0, 0, 0, 0.04, 0.11],
        ], dtype=float)
        low = -np.array([1.8,1.7,1.8,1.7,1.8,1.8])
        high = np.array([1.8,1.7,1.8,1.7,1.8,1.8])
        self.spec = SimSpec(
            state_dim=6, action_dim=3,
            state_low=low, state_high=high,
            action_low=-np.ones(3),
            action_high=np.ones(3),
            slew=np.array([0.35,0.35,0.35]),
            nominal_action=np.zeros(3),
        )
        self._rng = np.random.default_rng(0)

    def _dyn(self, x, u, fault_id, severity, t, onset):
        bil = np.zeros_like(x)
        for m in range(self.spec.action_dim):
            bil += u[m] * (self.N[m] @ x)
        nl = 0.025 * np.tanh(np.roll(x, 1) * x)
        drift = np.zeros_like(x)
        if t >= onset:
            drift = severity * self.fault_vectors[int(fault_id) % len(self.fault_vectors)]
        return self.A @ x + self.B @ u + bil + nl + drift

    def reset(self, seed=0, fault_id=0, severity=1.0, onset=10):
        self._rng = np.random.default_rng(seed)
        self.fault_id = int(fault_id)
        self.severity = float(severity)
        self.onset = int(onset)
        self.t = 0
        self.x = self._rng.normal(0, 0.08, size=self.spec.state_dim)
        self.prev_u = self.spec.nominal_action.copy()
        return self.x.copy()

    def step(self, action):
        u = np.asarray(action, dtype=float)
        u = np.clip(u, self.spec.action_low, self.spec.action_high)
        du = np.clip(u - self.prev_u, -self.spec.slew, self.spec.slew)
        u = self.prev_u + du
        xn = self._dyn(self.x, u, self.fault_id, self.severity, self.t, self.onset)
        xn += self._rng.normal(0, self.noise_std, size=xn.shape)
        self.prev_u = u
        self.x = xn
        self.t += 1
        safe = bool(np.all(self.x >= self.spec.state_low) and np.all(self.x <= self.spec.state_high))
        return self.x.copy(), safe, {"t": self.t, "u_applied": u.copy()}

    def simulate(self, x0, actions, fault_id, severity, start_t=0, seed=0, onset=0, prev_u=None):
        rng = np.random.default_rng(seed)
        x = np.asarray(x0, dtype=float).copy()
        prev_u = self.spec.nominal_action.copy() if prev_u is None else np.asarray(prev_u, float).copy()
        if prev_u.shape != (self.spec.action_dim,) or not np.isfinite(prev_u).all() or np.any(prev_u < self.spec.action_low) or np.any(prev_u > self.spec.action_high):
            raise ValueError("invalid previous applied action")
        xs = [x.copy()]
        us = []
        safe = []
        for k, action in enumerate(np.asarray(actions)):
            u = np.clip(action, self.spec.action_low, self.spec.action_high)
            u = prev_u + np.clip(u-prev_u, -self.spec.slew, self.spec.slew)
            bil = np.zeros_like(x)
            for m in range(self.spec.action_dim):
                bil += u[m] * (self.N[m] @ x)
            nl = 0.025 * np.tanh(np.roll(x, 1) * x)
            drift = severity * self.fault_vectors[int(fault_id) % len(self.fault_vectors)] if (start_t+k) >= onset else 0.0
            x = self.A @ x + self.B @ u + bil + nl + drift
            x = x + rng.normal(0, self.noise_std, size=x.shape)
            prev_u = u
            xs.append(x.copy()); us.append(u.copy())
            safe.append(bool(np.all(x >= self.spec.state_low) and np.all(x <= self.spec.state_high)))
        return np.asarray(xs), np.asarray(us), np.asarray(safe)

    def safety_violation(self, x):
        x = np.asarray(x)
        upper = np.maximum(x - self.spec.state_high, 0)
        lower = np.maximum(self.spec.state_low - x, 0)
        return float(np.sum(upper + lower))
