"""
Genetic Algorithm (GA) Baseline Implementation
================================================

Real-coded Genetic Algorithm for continuous optimization of gene
expression profiles, serving as a baseline comparator for the
Salp Swarm Algorithm.

Design Choices:
    - Real-coded representation: Gene expression is inherently continuous
    - BLX-alpha crossover: Preserves parent diversity for continuous variables
    - Gaussian mutation: Biologically analogous to random expression fluctuations
    - Tournament selection: Maintains selection pressure without premature convergence
    - Elitism: Preserves best solutions across generations

References:
    Herrera, F., Lozano, M., & Verdegay, J. L. (1998). Tackling real-coded
    genetic algorithms: Operators and tools for behavioural analysis.
    Artificial Intelligence Review, 12(4), 265-319.
"""

import numpy as np
from typing import Tuple, List, Callable

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ga_config, RANDOM_SEED, GAConfig


class GeneticAlgorithm:
    """
    Real-coded Genetic Algorithm for continuous optimization.

    Attributes:
        config: GA configuration parameters
        best_position: Best solution found
        best_fitness: Best fitness value
        convergence_curve: Fitness history over iterations
    """

    def __init__(self, config: GAConfig = None, seed: int = RANDOM_SEED):
        self.config = config or ga_config
        self.rng = np.random.RandomState(seed)
        self.best_position = None
        self.best_fitness = float('inf')
        self.convergence_curve = []

    def optimize(self, fitness_func: Callable[[np.ndarray], float],
                 verbose: bool = False) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run the GA optimization loop.

        Args:
            fitness_func: Objective function to minimize
            verbose: Print progress if True

        Returns:
            Tuple of (best_position, best_fitness, convergence_curve)
        """
        cfg = self.config
        n = cfg.pop_size
        d = cfg.n_dims
        n_elite = max(1, int(n * cfg.elitism_rate))

        # --- Initialize population ---
        population = self.rng.uniform(cfg.lb, cfg.ub, size=(n, d))
        fitness = np.array([fitness_func(population[i]) for i in range(n)])

        # Track best
        best_idx = np.argmin(fitness)
        global_best = population[best_idx].copy()
        global_best_fitness = fitness[best_idx]

        self.convergence_curve = []

        # --- Generational loop ---
        for gen in range(cfg.max_iter):
            new_population = np.zeros_like(population)

            # --- Elitism: preserve top individuals ---
            elite_indices = np.argsort(fitness)[:n_elite]
            new_population[:n_elite] = population[elite_indices]

            # --- Generate offspring ---
            for i in range(n_elite, n):
                # Tournament Selection
                parent1 = self._tournament_selection(population, fitness)
                parent2 = self._tournament_selection(population, fitness)

                # BLX-alpha Crossover
                if self.rng.random() < cfg.crossover_rate:
                    child = self._blx_crossover(parent1, parent2, alpha=0.5)
                else:
                    child = parent1.copy()

                # Gaussian Mutation
                child = self._gaussian_mutation(child)

                # Boundary handling
                child = np.clip(child, cfg.lb, cfg.ub)
                new_population[i] = child

            # --- Evaluate new population ---
            population = new_population
            fitness = np.array([fitness_func(population[i]) for i in range(n)])

            # Update global best
            gen_best_idx = np.argmin(fitness)
            if fitness[gen_best_idx] < global_best_fitness:
                global_best = population[gen_best_idx].copy()
                global_best_fitness = fitness[gen_best_idx]

            self.convergence_curve.append(global_best_fitness)

            if verbose and (gen + 1) % 50 == 0:
                print(f"  GA Generation {gen+1}/{cfg.max_iter} | "
                      f"Best Fitness: {global_best_fitness:.6f}")

        self.best_position = global_best
        self.best_fitness = global_best_fitness

        return self.best_position, self.best_fitness, self.convergence_curve

    def _tournament_selection(self, population: np.ndarray,
                               fitness: np.ndarray) -> np.ndarray:
        """
        Tournament selection: randomly pick k individuals and select the fittest.

        This maintains selection pressure while allowing weaker individuals
        a chance to contribute genetic material, analogous to how sub-optimal
        gene expression patterns may contain beneficial regulatory motifs.
        """
        k = self.config.tournament_size
        indices = self.rng.choice(len(population), size=k, replace=False)
        best = indices[np.argmin(fitness[indices])]
        return population[best].copy()

    def _blx_crossover(self, parent1: np.ndarray, parent2: np.ndarray,
                       alpha: float = 0.5) -> np.ndarray:
        """
        BLX-alpha crossover for real-coded GA.

        For each dimension, the offspring is sampled uniformly from
        [min(p1,p2) - alpha*d, max(p1,p2) + alpha*d] where d = |p1 - p2|.

        This allows exploration beyond parental bounds while maintaining
        proximity to promising regions of the gene expression space.
        """
        d = np.abs(parent1 - parent2)
        lower = np.minimum(parent1, parent2) - alpha * d
        upper = np.maximum(parent1, parent2) + alpha * d
        child = self.rng.uniform(lower, upper)
        return child

    def _gaussian_mutation(self, individual: np.ndarray) -> np.ndarray:
        """
        Gaussian mutation: add normally distributed noise to each gene.

        Biologically, this represents stochastic fluctuations in gene
        expression levels — a natural source of phenotypic variation.
        """
        for j in range(len(individual)):
            if self.rng.random() < self.config.mutation_rate:
                individual[j] += self.rng.normal(0, self.config.mutation_sigma)
        return individual

    def get_results(self) -> dict:
        """Return optimization results as a dictionary."""
        return {
            "algorithm": "GA",
            "best_fitness": self.best_fitness,
            "best_position": self.best_position,
            "convergence_curve": self.convergence_curve
        }
