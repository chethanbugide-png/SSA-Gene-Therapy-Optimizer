"""
Multi-Objective Salp Swarm Algorithm (MO-SSA)
==============================================
Extends SSA with Pareto dominance and external archive for multi-objective
gene therapy optimization. Discovers trade-off solutions among competing
therapeutic objectives.

References:
    Mirjalili, S., et al. (2017). Salp Swarm Algorithm.
    Deb, K., et al. (2002). NSGA-II.
"""

import numpy as np
from typing import Tuple, List, Callable
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import mossa_config, RANDOM_SEED, MOSSAConfig


class MultiObjectiveSSA:
    """MO-SSA with Pareto archive, crowding distance, and roulette leader selection."""

    def __init__(self, config: MOSSAConfig = None, seed: int = RANDOM_SEED):
        self.config = config or mossa_config
        self.rng = np.random.RandomState(seed)
        self.archive = []
        self.archive_objectives = []

    def optimize(self, objective_func: Callable[[np.ndarray], np.ndarray],
                 verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Run MO-SSA. Returns (archive_positions, archive_objectives)."""
        cfg = self.config
        n, d = cfg.pop_size, cfg.n_dims
        positions = self.rng.uniform(cfg.lb, cfg.ub, size=(n, d))
        objectives = np.array([objective_func(positions[i]) for i in range(n)])
        self._update_archive(positions, objectives)

        for t in range(cfg.max_iter):
            c1 = 2.0 * np.exp(-(4.0 * t / cfg.max_iter) ** 2)
            for i in range(n):
                if i == 0:
                    food = self._select_leader()
                    for j in range(d):
                        c2 = self.rng.uniform(0, 1)
                        c3 = self.rng.uniform(-1, 1)
                        delta = c1 * ((cfg.ub - cfg.lb) * c2 + cfg.lb)
                        positions[i, j] = food[j] + delta if c3 >= 0 else food[j] - delta
                else:
                    positions[i] = 0.5 * (positions[i] + positions[i - 1])
                positions[i] = np.clip(positions[i], cfg.lb, cfg.ub)

            objectives = np.array([objective_func(positions[i]) for i in range(n)])
            self._update_archive(positions, objectives)
            if verbose and (t + 1) % 50 == 0:
                print(f"  MO-SSA Iter {t+1}/{cfg.max_iter} | Archive: {len(self.archive)}")

        return np.array(self.archive), np.array(self.archive_objectives)

    def _dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
        """Check if a dominates b (all minimized)."""
        return bool(np.all(a <= b) and np.any(a < b))

    def _update_archive(self, positions: np.ndarray, objectives: np.ndarray):
        """Update archive with non-dominated solutions, prune by crowding distance."""
        if self.archive:
            all_pos = np.vstack([np.array(self.archive), positions])
            all_obj = np.vstack([np.array(self.archive_objectives), objectives])
        else:
            all_pos, all_obj = positions.copy(), objectives.copy()

        n_total = len(all_pos)
        is_dom = np.zeros(n_total, dtype=bool)
        for i in range(n_total):
            if is_dom[i]: continue
            for j in range(n_total):
                if i != j and not is_dom[j] and self._dominates(all_obj[j], all_obj[i]):
                    is_dom[i] = True; break

        nd_pos, nd_obj = all_pos[~is_dom], all_obj[~is_dom]
        if len(nd_pos) > self.config.archive_size:
            cd = self._crowding_distance(nd_obj)
            keep = np.argsort(cd)[-self.config.archive_size:]
            nd_pos, nd_obj = nd_pos[keep], nd_obj[keep]

        self.archive = [nd_pos[i].copy() for i in range(len(nd_pos))]
        self.archive_objectives = [nd_obj[i].copy() for i in range(len(nd_obj))]

    def _crowding_distance(self, objectives: np.ndarray) -> np.ndarray:
        """Compute crowding distance for diversity preservation."""
        n = len(objectives)
        if n <= 2: return np.full(n, float('inf'))
        distances = np.zeros(n)
        for m in range(objectives.shape[1]):
            si = np.argsort(objectives[:, m])
            obj_range = objectives[si[-1], m] - objectives[si[0], m]
            if obj_range == 0: continue
            distances[si[0]] = distances[si[-1]] = float('inf')
            for i in range(1, n - 1):
                distances[si[i]] += (objectives[si[i+1], m] - objectives[si[i-1], m]) / obj_range
        return distances

    def _select_leader(self) -> np.ndarray:
        """Select leader from archive via roulette wheel on crowding distance."""
        if not self.archive: return self.rng.uniform(self.config.lb, self.config.ub, self.config.n_dims)
        if len(self.archive) == 1: return np.array(self.archive[0]).copy()
        cd = self._crowding_distance(np.array(self.archive_objectives))
        cd_fin = np.where(np.isinf(cd), np.nanmax(cd[~np.isinf(cd)]) * 10 if np.any(~np.isinf(cd)) else 1.0, cd)
        probs = cd_fin / cd_fin.sum()
        return np.array(self.archive[self.rng.choice(len(self.archive), p=probs)]).copy()

    def get_results(self) -> dict:
        return {"algorithm": "MO-SSA", "archive_size": len(self.archive),
                "archive_positions": np.array(self.archive) if self.archive else np.array([]),
                "archive_objectives": np.array(self.archive_objectives) if self.archive_objectives else np.array([])}
