"""
Particle Swarm Optimization (PSO) Baseline Implementation
==========================================================

Standard PSO with inertia weight for continuous optimization of gene
expression profiles, serving as a baseline comparator for the SSA.

Design Choices:
    - Inertia weight model: Balances exploration and exploitation
    - Velocity clamping: Prevents divergence in bounded expression space
    - Personal/global best: Dual memory analogous to cellular memory
      (epigenetic) and population-level selection

References:
    Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization.
    Proceedings of ICNN'95, 4, 1942-1948.

    Shi, Y., & Eberhart, R. (1998). A modified particle swarm optimizer.
    IEEE International Conference on Evolutionary Computation, 69-73.
"""

import numpy as np
from typing import Tuple, List, Callable

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import pso_config, RANDOM_SEED, PSOConfig


class ParticleSwarmOptimization:
    """
    Particle Swarm Optimization for continuous optimization.

    Each particle represents a candidate gene expression profile.
    Particles adjust their positions based on personal experience
    (pbest) and swarm knowledge (gbest).

    Attributes:
        config: PSO configuration parameters
        best_position: Global best solution found
        best_fitness: Global best fitness value
        convergence_curve: Fitness history over iterations
    """

    def __init__(self, config: PSOConfig = None, seed: int = RANDOM_SEED):
        self.config = config or pso_config
        self.rng = np.random.RandomState(seed)
        self.best_position = None
        self.best_fitness = float('inf')
        self.convergence_curve = []

    def optimize(self, fitness_func: Callable[[np.ndarray], float],
                 verbose: bool = False) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run the PSO optimization loop.

        Args:
            fitness_func: Objective function to minimize
            verbose: Print progress if True

        Returns:
            Tuple of (best_position, best_fitness, convergence_curve)
        """
        cfg = self.config
        n = cfg.pop_size
        d = cfg.n_dims

        # --- Initialize particles ---
        positions = self.rng.uniform(cfg.lb, cfg.ub, size=(n, d))
        velocities = self.rng.uniform(-cfg.v_max, cfg.v_max, size=(n, d))

        # Evaluate initial fitness
        fitness = np.array([fitness_func(positions[i]) for i in range(n)])

        # Personal best positions and fitness
        pbest_positions = positions.copy()
        pbest_fitness = fitness.copy()

        # Global best
        gbest_idx = np.argmin(fitness)
        gbest_position = positions[gbest_idx].copy()
        gbest_fitness = fitness[gbest_idx]

        self.convergence_curve = []

        # --- PSO iteration loop ---
        for t in range(cfg.max_iter):
            for i in range(n):
                # Random coefficients for stochastic exploration
                r1 = self.rng.uniform(0, 1, d)
                r2 = self.rng.uniform(0, 1, d)

                # --- Velocity Update ---
                # v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
                #
                # The cognitive term (c1) represents individual learning —
                # each expression profile remembers its best configuration.
                # The social term (c2) represents collective knowledge —
                # the swarm converges toward globally optimal expression patterns.
                velocities[i] = (
                    cfg.w * velocities[i] +
                    cfg.c1 * r1 * (pbest_positions[i] - positions[i]) +
                    cfg.c2 * r2 * (gbest_position - positions[i])
                )

                # Velocity clamping to prevent oscillation
                velocities[i] = np.clip(velocities[i], -cfg.v_max, cfg.v_max)

                # --- Position Update ---
                positions[i] = positions[i] + velocities[i]

                # Boundary handling: clip to valid expression range [0, 1]
                positions[i] = np.clip(positions[i], cfg.lb, cfg.ub)

                # --- Evaluate and update personal best ---
                current_fitness = fitness_func(positions[i])
                fitness[i] = current_fitness

                if current_fitness < pbest_fitness[i]:
                    pbest_positions[i] = positions[i].copy()
                    pbest_fitness[i] = current_fitness

                # --- Update global best ---
                if current_fitness < gbest_fitness:
                    gbest_position = positions[i].copy()
                    gbest_fitness = current_fitness

            self.convergence_curve.append(gbest_fitness)

            if verbose and (t + 1) % 50 == 0:
                print(f"  PSO Iteration {t+1}/{cfg.max_iter} | "
                      f"Best Fitness: {gbest_fitness:.6f}")

        self.best_position = gbest_position
        self.best_fitness = gbest_fitness

        return self.best_position, self.best_fitness, self.convergence_curve

    def get_results(self) -> dict:
        """Return optimization results as a dictionary."""
        return {
            "algorithm": "PSO",
            "best_fitness": self.best_fitness,
            "best_position": self.best_position,
            "convergence_curve": self.convergence_curve
        }
