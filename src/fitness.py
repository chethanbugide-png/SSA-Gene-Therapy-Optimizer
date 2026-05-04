"""
Fitness Function Module
========================

Defines a multi-component, biologically meaningful fitness function for
evaluating gene expression profiles in the context of GAA gene therapy.

The fitness function integrates four objectives:
    1. Disease marker minimization — reduce expression of pathological markers
    2. Therapeutic gene activation — maximize expression of target therapeutic genes
    3. Toxicity penalty — penalize cytotoxic and inflammatory overactivation
    4. Network stability — penalize dynamically unstable regulatory configurations

Mathematical Formulation:
    F(x) = w1 * F_disease(x) + w2 * F_therapeutic(x) + w3 * F_toxicity(x) + w4 * F_stability(x)

    where x is a gene expression vector in [0, 1]^n and all components are
    formulated for minimization (lower is better).

Note:
    This is a computational optimization model. No clinical or therapeutic
    claims are implied. The fitness function represents a simplified abstraction
    of complex biological objectives for algorithmic benchmarking purposes.
"""

import numpy as np
from typing import Tuple, Dict, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import grn_config, fitness_config, FitnessConfig, GRNConfig
from src.grn_model import GeneRegulatoryNetwork


class FitnessEvaluator:
    """
    Evaluates gene expression profiles against biologically motivated
    therapeutic objectives.

    Each component of the fitness function maps to a translational
    gene therapy goal:
        - Minimize disease biomarkers (TNFa, IL6, GYS1)
        - Maximize therapeutic gene expression (GAA, TFEB, LAMP1, LAMP2)
        - Avoid toxic side effects (CASP3, NF-kB overactivation)
        - Ensure regulatory network stability
    """

    def __init__(self, grn: GeneRegulatoryNetwork = None,
                 fit_config: FitnessConfig = None,
                 grn_cfg: GRNConfig = None):
        """
        Initialize the fitness evaluator.

        Args:
            grn: Gene Regulatory Network instance
            fit_config: Fitness function configuration
            grn_cfg: GRN configuration (for gene indices)
        """
        self.grn = grn or GeneRegulatoryNetwork()
        self.fit_config = fit_config or fitness_config
        self.grn_cfg = grn_cfg or grn_config

    def evaluate(self, expression: np.ndarray) -> float:
        """
        Compute the composite fitness value for a gene expression profile.

        The input expression is first propagated through the GRN dynamics
        to obtain the steady-state profile. This ensures that the fitness
        reflects biologically plausible expression patterns shaped by
        regulatory interactions, not just independent gene values.

        Lower values indicate better (more therapeutically desirable) profiles.

        Args:
            expression: Gene expression vector of shape (n_genes,) with values in [0, 1]

        Returns:
            float: Composite fitness value (lower is better)
        """
        x = np.clip(expression, 0.0, 1.0)

        # Propagate through GRN to get biologically constrained expression
        x_ss = self.grn.compute_steady_state(x)

        # Compute individual fitness components on steady-state expression
        f_disease = self._disease_marker_score(x_ss)
        f_therapeutic = self._therapeutic_activation_score(x_ss)
        f_toxicity = self._toxicity_penalty(x_ss)
        f_stability = self._stability_penalty(x)

        # Coherence penalty: penalize large deviations between input and
        # steady-state (indicates biologically implausible configurations)
        coherence_penalty = float(np.mean((x - x_ss) ** 2))

        # Weighted sum
        fitness = (
            self.fit_config.w_disease * f_disease +
            self.fit_config.w_therapeutic * f_therapeutic +
            self.fit_config.w_toxicity * f_toxicity +
            self.fit_config.w_stability * f_stability +
            0.15 * coherence_penalty
        )

        return float(fitness)

    def evaluate_components(self, expression: np.ndarray) -> Dict[str, float]:
        """
        Return individual fitness component values for analysis.

        Args:
            expression: Gene expression vector

        Returns:
            Dict with component names and their values
        """
        x = np.clip(expression, 0.0, 1.0)

        return {
            "disease_marker": self._disease_marker_score(x),
            "therapeutic_activation": self._therapeutic_activation_score(x),
            "toxicity_penalty": self._toxicity_penalty(x),
            "stability_penalty": self._stability_penalty(x),
            "composite": self.evaluate(x)
        }

    def evaluate_multi_objective(self, expression: np.ndarray) -> np.ndarray:
        """
        Return objective values as a vector for multi-objective optimization.

        Args:
            expression: Gene expression vector

        Returns:
            np.ndarray: Array of 4 objective values (all to be minimized)
        """
        x = np.clip(expression, 0.0, 1.0)

        return np.array([
            self._disease_marker_score(x),
            self._therapeutic_activation_score(x),
            self._toxicity_penalty(x),
            self._stability_penalty(x)
        ])

    def _disease_marker_score(self, x: np.ndarray) -> float:
        """
        Compute disease marker minimization objective.

        In Pompe disease, elevated TNFa, IL6 indicate inflammatory damage,
        and elevated GYS1 indicates continued glycogen accumulation.
        The therapeutic goal is to suppress these markers.

        F_disease = mean(x[disease_markers])

        Args:
            x: Gene expression vector

        Returns:
            float: Disease marker score in [0, 1] (lower is better)
        """
        indices = self.grn_cfg.disease_markers
        return float(np.mean(x[indices]))

    def _therapeutic_activation_score(self, x: np.ndarray) -> float:
        """
        Compute therapeutic gene activation objective.

        The goal is to maximize expression of GAA (the therapeutic transgene),
        TFEB (master lysosomal regulator), and LAMP1/LAMP2 (lysosomal markers
        indicating functional lysosomal biogenesis).

        F_therapeutic = 1 - mean(x[therapeutic_genes])

        Formulated as minimization: lower values mean higher therapeutic activation.

        Args:
            x: Gene expression vector

        Returns:
            float: Therapeutic activation score in [0, 1] (lower is better)
        """
        indices = self.grn_cfg.therapeutic_genes
        return float(1.0 - np.mean(x[indices]))

    def _toxicity_penalty(self, x: np.ndarray) -> float:
        """
        Compute toxicity penalty based on apoptotic and inflammatory markers.

        Excessive CASP3 (caspase-3) activation indicates apoptosis —
        an undesirable cytotoxic effect. NF-kB overactivation drives
        chronic inflammation. Both are penalized when exceeding
        biologically motivated thresholds.

        F_toxicity = max(0, CASP3 - threshold)^2 + max(0, NFKB - threshold)^2

        The quadratic penalty provides smooth gradients for optimization
        while heavily penalizing extreme values.

        Args:
            x: Gene expression vector

        Returns:
            float: Toxicity penalty (0 if below thresholds, >0 otherwise)
        """
        casp3_idx = self.grn_cfg.toxicity_genes[0]  # CASP3
        nfkb_idx = self.grn_cfg.toxicity_genes[1]   # NFKB

        casp3_penalty = max(0.0, x[casp3_idx] - self.fit_config.casp3_threshold) ** 2
        nfkb_penalty = max(0.0, x[nfkb_idx] - self.fit_config.nfkb_threshold) ** 2

        return float(casp3_penalty + nfkb_penalty)

    def _stability_penalty(self, x: np.ndarray) -> float:
        """
        Compute network stability penalty based on spectral analysis.

        A gene regulatory network configuration is considered stable if the
        spectral radius of its Jacobian matrix is less than 1. Unstable
        configurations (spectral radius >= 1) would lead to unbounded
        oscillations or divergent expression dynamics, which are biologically
        implausible and therapeutically undesirable.

        F_stability = max(0, spectral_radius - 1.0)^2

        Args:
            x: Gene expression vector

        Returns:
            float: Stability penalty (0 if stable, >0 if unstable)
        """
        spectral_radius = self.grn.compute_stability(x)
        penalty = max(0.0, spectral_radius - self.fit_config.spectral_radius_limit) ** 2

        return float(penalty)
