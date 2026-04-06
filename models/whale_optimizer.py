"""
Whale Optimization Algorithm (Mirjalili & Lewis, 2016) for continuous minimization.

Used here to tune latent diffusion hyperparameters (e.g. forward noise scale)
against a validation objective tied to reconstruction quality.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


ObjectiveFn = Callable[[float], float]


class WhaleOptimizer:
    """
    Minimize objective(x) for scalar x in [lower, upper].
    Population-based search with encircling, exploration, and spiral updating.
    """

    def __init__(
        self,
        objective_function: ObjectiveFn,
        bounds: tuple[float, float],
        whales: int = 8,
        iterations: int = 12,
        seed: int | None = None,
    ) -> None:
        self.objective = objective_function
        self.lower, self.upper = float(bounds[0]), float(bounds[1])
        self.whales = max(2, int(whales))
        self.iterations = max(1, int(iterations))
        self._rng = np.random.default_rng(seed)

    def optimize(self) -> tuple[float, float]:
        dim = 1
        n = self.whales
        low = np.full(dim, self.lower, dtype=np.float64)
        high = np.full(dim, self.upper, dtype=np.float64)

        positions = self._rng.uniform(low, high, size=(n, dim))

        def eval_pos(p: np.ndarray) -> float:
            x = float(np.clip(p[0], self.lower, self.upper))
            return float(self.objective(x))

        scores = np.array([eval_pos(positions[i]) for i in range(n)])
        best_idx = int(np.argmin(scores))
        best_position = positions[best_idx].copy()
        best_score = float(scores[best_idx])

        b_spiral = 1.0

        for it in range(self.iterations):
            a_coef = 2.0 - it * (2.0 / max(1, self.iterations - 1))

            for i in range(n):
                r = self._rng.random()
                A = 2.0 * a_coef * r - a_coef
                C = 2.0 * self._rng.random()
                p = self._rng.random()
                l_spiral = 2.0 * self._rng.random() - 1.0

                if p < 0.5:
                    if abs(A) < 1.0:
                        d_vec = np.abs(C * best_position - positions[i])
                        new_pos = best_position - A * d_vec
                    else:
                        rand_idx = self._rng.integers(0, n)
                        x_rand = positions[rand_idx]
                        d_vec = np.abs(C * x_rand - positions[i])
                        new_pos = x_rand - A * d_vec
                else:
                    d_vec = np.abs(best_position - positions[i])
                    new_pos = d_vec * np.exp(b_spiral * l_spiral) * np.cos(2.0 * np.pi * l_spiral) + best_position

                new_pos = np.clip(new_pos, low, high)
                positions[i] = new_pos
                scores[i] = eval_pos(new_pos)
                if scores[i] < best_score:
                    best_score = float(scores[i])
                    best_position = positions[i].copy()

        return float(np.clip(best_position[0], self.lower, self.upper)), best_score
