"""
Configuration Module for SSA Gene Therapy Optimization Framework
================================================================

Centralized configuration for all algorithm parameters, biological model settings,
and experimental design constants. All parameters are biologically motivated and
documented for reproducibility.

Reference Framework:
    - Gene Regulatory Network based on GAA/Pompe disease pathways
    - Optimization bounds represent normalized gene expression levels [0, 1]
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

# ============================================================================
# REPRODUCIBILITY
# ============================================================================
RANDOM_SEED = 42

# ============================================================================
# DIRECTORY CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PAPER_DIR = os.path.join(BASE_DIR, "paper")

# Create directories if they don't exist
for d in [DATA_DIR, RESULTS_DIR, PAPER_DIR]:
    os.makedirs(d, exist_ok=True)


# ============================================================================
# GENE REGULATORY NETWORK CONFIGURATION
# ============================================================================
@dataclass
class GRNConfig:
    """
    Configuration for the Gene Regulatory Network model.

    The network is modeled on the GAA (acid alpha-glucosidase) gene therapy
    context for Pompe disease. Nodes represent key genes in the lysosomal
    storage, autophagy, inflammatory, and apoptotic pathways.
    """

    # Gene names — each corresponds to a dimension in the optimization space
    gene_names: List[str] = field(default_factory=lambda: [
        "GAA",      # Acid alpha-glucosidase — therapeutic target gene
        "TFEB",     # Transcription factor EB — master autophagy/lysosomal regulator
        "mTOR",     # Mechanistic target of rapamycin — central signaling hub
        "LAMP1",    # Lysosomal-associated membrane protein 1 — lysosomal marker
        "LAMP2",    # Lysosomal-associated membrane protein 2 — lysosomal marker
        "LC3",      # Microtubule-associated protein light chain 3 — autophagy marker
        "BECN1",    # Beclin 1 — autophagy initiation
        "ATG5",     # Autophagy related 5 — autophagosome formation
        "p62",      # Sequestosome 1 — selective autophagy receptor
        "NFKB",     # Nuclear factor kappa B — inflammatory transcription factor
        "TNFa",     # Tumor necrosis factor alpha — pro-inflammatory cytokine
        "IL6",      # Interleukin 6 — pro-inflammatory cytokine / disease marker
        "CASP3",    # Caspase 3 — executioner caspase / toxicity indicator
        "GYS1",     # Glycogen synthase 1 — glycogen accumulation marker
        "AKT",      # Protein kinase B — cell survival signaling
    ])

    # Number of genes (dimensions in optimization)
    n_genes: int = 15

    # Indices for gene categories (used in fitness evaluation)
    therapeutic_genes: List[int] = field(default_factory=lambda: [0, 1, 3, 4])  # GAA, TFEB, LAMP1, LAMP2
    disease_markers: List[int] = field(default_factory=lambda: [10, 11, 13])     # TNFa, IL6, GYS1
    toxicity_genes: List[int] = field(default_factory=lambda: [12, 9])           # CASP3, NFKB
    autophagy_genes: List[int] = field(default_factory=lambda: [5, 6, 7])        # LC3, BECN1, ATG5
    survival_genes: List[int] = field(default_factory=lambda: [14, 2])           # AKT, mTOR

    # Expression bounds (normalized)
    lb: float = 0.0
    ub: float = 1.0


# ============================================================================
# FITNESS FUNCTION CONFIGURATION
# ============================================================================
@dataclass
class FitnessConfig:
    """
    Weights and thresholds for the multi-component fitness function.

    The fitness function balances four biologically meaningful objectives:
    1. Disease marker minimization — reduce pathological gene expression
    2. Therapeutic gene activation — maximize expression of target genes
    3. Toxicity penalty — penalize cytotoxic / inflammatory overactivation
    4. Network stability — penalize dynamically unstable configurations
    """

    # Objective weights (sum to 1.0)
    w_disease: float = 0.35        # Weight for disease marker minimization
    w_therapeutic: float = 0.35    # Weight for therapeutic activation
    w_toxicity: float = 0.20      # Weight for toxicity penalty
    w_stability: float = 0.10     # Weight for network stability

    # Toxicity thresholds
    casp3_threshold: float = 0.5   # Caspase-3 activation threshold
    nfkb_threshold: float = 0.6   # NF-kB overactivation threshold

    # Stability constraint
    spectral_radius_limit: float = 1.0  # Eigenvalue magnitude limit for stability


# ============================================================================
# ALGORITHM CONFIGURATIONS
# ============================================================================
@dataclass
class SSAConfig:
    """
    Salp Swarm Algorithm parameters.

    The SSA mimics the chain-like foraging behavior of salps (Salpidae),
    marine organisms that form barrel-shaped chains. The leader-follower
    mechanism naturally maps to the exploration-exploitation trade-off
    in gene expression optimization.
    """
    pop_size: int = 50             # Number of salps in the chain
    max_iter: int = 200            # Maximum iterations
    n_dims: int = 15               # Dimensions (= number of genes)
    lb: float = 0.0                # Lower bound (min expression)
    ub: float = 1.0                # Upper bound (max expression)


@dataclass
class GAConfig:
    """
    Genetic Algorithm parameters.

    Real-coded GA with BLX-alpha crossover, suitable for continuous
    gene expression optimization.
    """
    pop_size: int = 50
    max_iter: int = 200
    n_dims: int = 15
    lb: float = 0.0
    ub: float = 1.0
    crossover_rate: float = 0.8    # Probability of crossover
    mutation_rate: float = 0.05    # Per-gene mutation probability
    mutation_sigma: float = 0.1    # Gaussian mutation std dev
    tournament_size: int = 3       # Tournament selection size
    elitism_rate: float = 0.1     # Fraction of population preserved


@dataclass
class PSOConfig:
    """
    Particle Swarm Optimization parameters.

    Standard PSO with inertia weight for continuous optimization
    of gene expression levels.
    """
    pop_size: int = 50
    max_iter: int = 200
    n_dims: int = 15
    lb: float = 0.0
    ub: float = 1.0
    w: float = 0.7                 # Inertia weight
    c1: float = 1.5                # Cognitive (personal best) coefficient
    c2: float = 1.5                # Social (global best) coefficient
    v_max: float = 0.2             # Maximum velocity


@dataclass
class MOSSAConfig:
    """
    Multi-Objective Salp Swarm Algorithm parameters.

    Extends SSA with an external archive and crowding distance
    for Pareto-optimal gene expression profile discovery.
    """
    pop_size: int = 50
    max_iter: int = 200
    n_dims: int = 15
    lb: float = 0.0
    ub: float = 1.0
    archive_size: int = 100        # Maximum Pareto archive size
    n_objectives: int = 4          # Number of objectives


# ============================================================================
# EXPERIMENTAL DESIGN CONFIGURATION
# ============================================================================
@dataclass
class ExperimentConfig:
    """
    Configuration for the experimental design.
    """
    n_runs: int = 30               # Independent runs for statistical analysis
    n_samples: int = 100           # Number of synthetic expression profiles
    population_sizes: List[int] = field(default_factory=lambda: [20, 30, 50, 75, 100])
    figure_dpi: int = 300          # Publication-quality DPI
    figure_format: str = "png"     # Output format
    alpha: float = 0.05            # Significance level for statistical tests


# ============================================================================
# DEFAULT INSTANCES
# ============================================================================
grn_config = GRNConfig()
fitness_config = FitnessConfig()
ssa_config = SSAConfig()
ga_config = GAConfig()
pso_config = PSOConfig()
mossa_config = MOSSAConfig()
experiment_config = ExperimentConfig()
