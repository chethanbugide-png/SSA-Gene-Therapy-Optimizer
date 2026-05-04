"""
Gene Regulatory Network (GRN) Model
====================================

Models the gene regulatory network for GAA (acid alpha-glucosidase) gene therapy
in the context of Pompe disease. The network captures interactions among 15 key
genes spanning lysosomal function, autophagy, inflammation, apoptosis, and
cell survival pathways.

Biological Context:
    Pompe disease is caused by deficiency of GAA, leading to glycogen accumulation
    in lysosomes. Gene therapy aims to restore GAA expression while modulating
    downstream pathways to maximize therapeutic benefit and minimize adverse effects.

Mathematical Framework:
    The GRN is represented as a weighted directed graph where:
    - Nodes represent genes with continuous expression levels in [0, 1]
    - Edges represent regulatory interactions (activation: +w, inhibition: -w)
    - Network dynamics follow a sigmoid-based activation model
"""

import numpy as np
from typing import Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import grn_config, GRNConfig


class GeneRegulatoryNetwork:
    """
    Represents a Gene Regulatory Network with activation/inhibition dynamics.

    The adjacency matrix W encodes regulatory relationships:
        W[i][j] > 0 : gene j activates gene i
        W[i][j] < 0 : gene j inhibits gene i
        W[i][j] = 0 : no direct regulatory interaction

    The network topology is based on established biological pathways in
    lysosomal storage disorders and autophagy regulation.
    """

    def __init__(self, config: GRNConfig = None):
        """
        Initialize the GRN with biologically-motivated regulatory interactions.

        Args:
            config: GRN configuration object. Uses default if None.
        """
        self.config = config or grn_config
        self.n_genes = self.config.n_genes
        self.gene_names = self.config.gene_names

        # Build the adjacency matrix based on known biological interactions
        self.adjacency_matrix = self._build_adjacency_matrix()

    def _build_adjacency_matrix(self) -> np.ndarray:
        """
        Construct the regulatory adjacency matrix based on known biological
        interactions in the GAA/Pompe disease pathway.

        Returns:
            np.ndarray: n_genes x n_genes adjacency matrix

        Pathway Logic:
            - GAA expression is promoted by TFEB (transcriptional activation)
            - mTOR inhibits TFEB (well-established mTOR-TFEB axis)
            - TFEB activates lysosomal genes (LAMP1, LAMP2) and autophagy genes
            - Autophagy genes (LC3, BECN1, ATG5) form a cooperative module
            - p62 accumulation signals autophagy dysfunction
            - NF-kB drives inflammatory cytokines (TNFa, IL6)
            - AKT activates mTOR and promotes cell survival
            - CASP3 represents the apoptotic endpoint (toxicity marker)
            - GYS1 drives glycogen synthesis (disease progression marker)
        """
        W = np.zeros((self.n_genes, self.n_genes))

        # Gene index mapping for readability
        GAA, TFEB, mTOR, LAMP1, LAMP2 = 0, 1, 2, 3, 4
        LC3, BECN1, ATG5, p62, NFKB = 5, 6, 7, 8, 9
        TNFa, IL6, CASP3, GYS1, AKT = 10, 11, 12, 13, 14

        # === TFEB-Lysosomal Axis ===
        # TFEB transcriptionally activates GAA expression
        W[GAA, TFEB] = 0.8
        # TFEB activates lysosomal membrane proteins
        W[LAMP1, TFEB] = 0.7
        W[LAMP2, TFEB] = 0.7

        # === mTOR-TFEB Axis ===
        # mTOR phosphorylates and inhibits TFEB nuclear translocation
        W[TFEB, mTOR] = -0.9
        # AKT activates mTOR (PI3K/AKT/mTOR pathway)
        W[mTOR, AKT] = 0.6

        # === Autophagy Module ===
        # TFEB induces autophagy gene expression
        W[LC3, TFEB] = 0.6
        W[BECN1, TFEB] = 0.7
        W[ATG5, TFEB] = 0.5
        # BECN1 and ATG5 cooperatively promote LC3 lipidation
        W[LC3, BECN1] = 0.4
        W[LC3, ATG5] = 0.3
        # Functional autophagy degrades p62 (inverse relationship)
        W[p62, LC3] = -0.6
        W[p62, BECN1] = -0.3

        # === Inflammatory Signaling ===
        # NF-kB drives pro-inflammatory cytokine expression
        W[TNFa, NFKB] = 0.8
        W[IL6, NFKB] = 0.7
        # TNFa positive feedback on NF-kB (autocrine loop)
        W[NFKB, TNFa] = 0.3
        # p62 accumulation activates NF-kB (inflammation from autophagy block)
        W[NFKB, p62] = 0.5

        # === Apoptosis / Toxicity ===
        # TNFa can trigger apoptosis via death receptor pathway
        W[CASP3, TNFa] = 0.4
        # Sustained NF-kB can promote apoptosis
        W[CASP3, NFKB] = 0.3
        # AKT inhibits apoptosis (pro-survival)
        W[CASP3, AKT] = -0.5

        # === Glycogen Metabolism ===
        # GAA degrades glycogen, opposing GYS1 effect
        W[GYS1, GAA] = -0.7
        # mTOR promotes glycogen synthesis
        W[GYS1, mTOR] = 0.3

        # === Survival Signaling ===
        # GAA restoration promotes cell survival via reduced ER stress
        W[AKT, GAA] = 0.3
        # mTOR inhibition feedback from high autophagy
        W[mTOR, LC3] = -0.2

        return W

    def compute_steady_state(self, expression: np.ndarray,
                              n_steps: int = 10,
                              dt: float = 0.1) -> np.ndarray:
        """
        Compute the steady-state gene expression profile using iterative
        sigmoid-based relaxation dynamics.

        The update rule follows:
            x_i(t+1) = sigma( sum_j W[i,j] * x_j(t) + b_i )

        where sigma is a sigmoid function and b_i is the basal expression.

        Args:
            expression: Initial gene expression vector of shape (n_genes,)
            n_steps: Number of relaxation iterations
            dt: Time step for integration (controls relaxation speed)

        Returns:
            np.ndarray: Steady-state expression profile
        """
        x = np.clip(expression.copy(), 0.0, 1.0)

        for _ in range(n_steps):
            # Compute regulatory input for each gene
            regulatory_input = self.adjacency_matrix @ x

            # Apply sigmoid activation to get target expression
            target = self._sigmoid(regulatory_input, gain=5.0, threshold=0.0)

            # Relaxation update: blend current state toward target
            x = x + dt * (target - x)

            # Enforce biological bounds
            x = np.clip(x, 0.0, 1.0)

        return x

    def compute_stability(self, expression: np.ndarray) -> float:
        """
        Compute the spectral radius of the Jacobian matrix at the given
        expression state. A spectral radius < 1 indicates local stability.

        The Jacobian is computed as:
            J[i,j] = W[i,j] * sigma'(sum_k W[i,k] * x_k)

        where sigma' is the derivative of the sigmoid function.

        Args:
            expression: Gene expression vector

        Returns:
            float: Spectral radius (max absolute eigenvalue)
        """
        x = np.clip(expression, 0.0, 1.0)
        regulatory_input = self.adjacency_matrix @ x

        # Sigmoid derivative at each gene's regulatory input
        sig_deriv = self._sigmoid_derivative(regulatory_input, gain=5.0)

        # Jacobian: J[i,j] = W[i,j] * sig'(input_i)
        jacobian = self.adjacency_matrix * sig_deriv[:, np.newaxis]

        # Spectral radius = max absolute eigenvalue
        eigenvalues = np.linalg.eigvals(jacobian)
        spectral_radius = np.max(np.abs(eigenvalues))

        return float(spectral_radius)

    def get_adjacency_matrix(self) -> np.ndarray:
        """Return a copy of the adjacency matrix."""
        return self.adjacency_matrix.copy()

    def get_gene_names(self) -> list:
        """Return the list of gene names."""
        return self.gene_names.copy()

    @staticmethod
    def _sigmoid(x: np.ndarray, gain: float = 5.0,
                 threshold: float = 0.0) -> np.ndarray:
        """
        Sigmoid activation function modeling gene expression response.

        In biological terms, this represents the Hill-like dose-response
        curve of transcriptional activation/repression.

        Args:
            x: Input signal
            gain: Steepness of the response curve
            threshold: Half-maximal response point

        Returns:
            np.ndarray: Activated expression levels in [0, 1]
        """
        return 1.0 / (1.0 + np.exp(-gain * (x - threshold)))

    @staticmethod
    def _sigmoid_derivative(x: np.ndarray, gain: float = 5.0) -> np.ndarray:
        """
        Derivative of the sigmoid function for Jacobian computation.

        Args:
            x: Input signal
            gain: Steepness parameter

        Returns:
            np.ndarray: Sigmoid derivative values
        """
        s = 1.0 / (1.0 + np.exp(-gain * x))
        return gain * s * (1.0 - s)
