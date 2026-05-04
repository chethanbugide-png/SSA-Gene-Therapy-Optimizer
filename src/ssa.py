"""
Salp Swarm Algorithm (SSA) Implementation
==========================================

Implements the Salp Swarm Algorithm as proposed by Mirjalili et al. (2017)
for continuous optimization of gene expression profiles.

Biological Analogy:
    Salps (Salpidae) are barrel-shaped planktonic tunicates that form chains
    for locomotion and foraging. The leading salp navigates toward food sources,
    while followers maintain chain cohesion by tracking predecessors. This
    leader-follower mechanism naturally models the exploration-exploitation
    balance needed in gene regulatory pathway optimization.

Mathematical Formulation:
    Leader update (first salp):
        x_j^1 = F_j + c1 * ((ub_j - lb_j) * c2 + lb_j)   if c3 >= 0
        x_j^1 = F_j - c1 * ((ub_j - lb_j) * c2 + lb_j)   if c3 <  0

    Follower update (remaining salps):
        x_j^i = (x_j^i + x_j^{i-1}) / 2   for i > 1

    Adaptive convergence parameter:
        c1 = 2 * exp(-(4t / T_max)^2)

    where:
        F_j     = food source position (best solution) in dimension j
        c1      = convergence coefficient (decreases over iterations)
        c2      = random number in [0, 1]
        c3      = random number in [-1, 1]
        t       = current iteration
        T_max   = maximum iterations

References:
    Mirjalili, S., Gandomi, A. H., Mirjalili, S. Z., Saremi, S., Faris, H.,
    & Mirjalili, S. M. (2017). Salp Swarm Algorithm: A bio-inspired optimizer
    for engineering design problems. Advances in Engineering Software, 114, 163-191.
"""

import numpy as np
from typing import Tuple, List, Callable

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ssa_config, RANDOM_SEED, SSAConfig


class SalpSwarmAlgorithm:
    """
    Salp Swarm Algorithm for continuous optimization.

    The algorithm divides the population into a leader (first salp) and
    followers (remaining salps). The leader explores the search space
    around the best-known solution (food source), while followers
    gradually converge by averaging their positions with predecessors.

    Attributes:
        config: SSA configuration parameters
        best_position: Best solution found
        best_fitness: Best fitness value found
        convergence_curve: Fitness history over iterations
    """

    def __init__(self, config: SSAConfig = None, seed: int = RANDOM_SEED):
        """
        Initialize the SSA optimizer.

        Args:
            config: SSA configuration parameters
            seed: Random seed for reproducibility
        """
        self.config = config or ssa_config
        self.rng = np.random.RandomState(seed)

        # Results storage
        self.best_position = None
        self.best_fitness = float('inf')
        self.convergence_curve = []

    def optimize(self, fitness_func: Callable[[np.ndarray], float],
                 verbose: bool = False) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run the SSA optimization loop.

        Args:
            fitness_func: Objective function to minimize. Takes a 1D array
                         of gene expression values and returns a scalar fitness.
            verbose: If True, print progress every 50 iterations

        Returns:
            Tuple of (best_position, best_fitness, convergence_curve)
        """
        cfg = self.config
        n = cfg.pop_size
        d = cfg.n_dims

        # --- Initialize salp positions uniformly in [lb, ub] ---
        # Each salp represents a candidate gene expression profile
        positions = self.rng.uniform(cfg.lb, cfg.ub, size=(n, d))

        # Evaluate initial fitness for all salps
        fitness = np.array([fitness_func(positions[i]) for i in range(n)])

        # Identify the food source (best solution)
        best_idx = np.argmin(fitness)
        food_position = positions[best_idx].copy()
        food_fitness = fitness[best_idx]

        self.convergence_curve = []

        # --- Main optimization loop ---
        for t in range(cfg.max_iter):

            # Adaptive convergence parameter c1
            # Decreases exponentially: high exploration early, exploitation later
            # This mirrors how gene therapy optimization starts with broad
            # parameter exploration and narrows to fine-tuning
            c1 = 2.0 * np.exp(-(4.0 * t / cfg.max_iter) ** 2)

            for i in range(n):
                if i == 0:
                    # === Leader Update ===
                    # The leader salp explores around the food source
                    for j in range(d):
                        c2 = self.rng.uniform(0, 1)     # Scale factor
                        c3 = self.rng.uniform(-1, 1)    # Direction

                        if c3 >= 0:
                            positions[i, j] = (
                                food_position[j] +
                                c1 * ((cfg.ub - cfg.lb) * c2 + cfg.lb)
                            )
                        else:
                            positions[i, j] = (
                                food_position[j] -
                                c1 * ((cfg.ub - cfg.lb) * c2 + cfg.lb)
                            )
                else:
                    # === Follower Update ===
                    # Followers track their predecessor in the chain
                    # This creates a gradual convergence pattern analogous
                    # to cascading regulatory effects in gene networks
                    positions[i] = 0.5 * (positions[i] + positions[i - 1])

                # --- Boundary Handling ---
                # Gene expression is biologically bounded to [0, 1]
                positions[i] = np.clip(positions[i], cfg.lb, cfg.ub)

            # --- Evaluate fitness ---
            fitness = np.array([fitness_func(positions[i]) for i in range(n)])

            # --- Update food source ---
            current_best_idx = np.argmin(fitness)
            if fitness[current_best_idx] < food_fitness:
                food_position = positions[current_best_idx].copy()
                food_fitness = fitness[current_best_idx]

            # Track convergence
            self.convergence_curve.append(food_fitness)

            if verbose and (t + 1) % 50 == 0:
                print(f"  SSA Iteration {t+1}/{cfg.max_iter} | "
                      f"Best Fitness: {food_fitness:.6f} | c1: {c1:.4f}")

        # Store final results
        self.best_position = food_position.copy()
        self.best_fitness = food_fitness

        return self.best_position, self.best_fitness, self.convergence_curve

    def get_results(self) -> dict:
        """Return optimization results as a dictionary."""
        return {
            "algorithm": "SSA",
            "best_fitness": self.best_fitness,
            "best_position": self.best_position,
            "convergence_curve": self.convergence_curve
        }
