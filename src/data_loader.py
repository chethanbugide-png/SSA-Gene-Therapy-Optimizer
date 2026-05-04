"""
Data Loader Module
===================

Generates synthetic gene expression datasets and provides I/O utilities
for the GAA gene therapy optimization framework.

The synthetic dataset models biologically plausible expression profiles
for a 15-gene regulatory network in the context of Pompe disease,
including disease states, healthy references, and noisy intermediate
profiles for population initialization.

Biological Rationale:
    - Disease state: Low GAA, high inflammatory markers (TNFa, IL6),
      high glycogen synthesis (GYS1), elevated autophagy dysfunction (p62)
    - Healthy state: Normalized GAA expression, low inflammation,
      balanced autophagy flux, stable lysosomal function
    - Intermediate states: Represent partial therapeutic response
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import grn_config, RANDOM_SEED, DATA_DIR, GRNConfig


def generate_synthetic_dataset(n_samples: int = 100,
                                config: GRNConfig = None,
                                seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic gene expression dataset with biologically
    plausible expression profiles.

    The dataset includes:
        - 10 disease-state profiles (representing untreated Pompe disease)
        - 10 healthy-state profiles (representing therapeutic targets)
        - 80 noisy intermediate profiles (representing partial responses)

    Each profile is a vector of 15 gene expression values in [0, 1].

    Args:
        n_samples: Total number of expression profiles to generate
        config: GRN configuration for gene names and indices
        seed: Random seed for reproducibility

    Returns:
        pd.DataFrame: Expression matrix (n_samples x n_genes) with gene names as columns
    """
    rng = np.random.RandomState(seed)
    cfg = config or grn_config

    n_disease = max(1, n_samples // 10)
    n_healthy = max(1, n_samples // 10)
    n_intermediate = n_samples - n_disease - n_healthy

    profiles = []

    # --- Disease State Profiles ---
    # Pompe disease: GAA deficiency, lysosomal dysfunction, inflammation
    for _ in range(n_disease):
        profile = np.zeros(cfg.n_genes)

        # GAA deficient (very low expression — the root cause)
        profile[0] = rng.uniform(0.01, 0.10)   # GAA
        # TFEB moderately active (compensatory autophagy attempt)
        profile[1] = rng.uniform(0.3, 0.5)     # TFEB
        # mTOR active (disease state — inhibits TFEB)
        profile[2] = rng.uniform(0.6, 0.9)     # mTOR
        # Lysosomal markers low (dysfunctional lysosomes)
        profile[3] = rng.uniform(0.15, 0.30)   # LAMP1
        profile[4] = rng.uniform(0.15, 0.30)   # LAMP2
        # Autophagy markers — blocked autophagy flux
        profile[5] = rng.uniform(0.2, 0.4)     # LC3 (accumulated)
        profile[6] = rng.uniform(0.3, 0.5)     # BECN1
        profile[7] = rng.uniform(0.2, 0.4)     # ATG5
        # p62 accumulation (hallmark of autophagy block)
        profile[8] = rng.uniform(0.7, 0.95)    # p62
        # Inflammation active
        profile[9] = rng.uniform(0.6, 0.85)    # NFKB
        profile[10] = rng.uniform(0.7, 0.95)   # TNFa
        profile[11] = rng.uniform(0.6, 0.90)   # IL6
        # Moderate apoptosis
        profile[12] = rng.uniform(0.3, 0.6)    # CASP3
        # High glycogen synthesis (disease hallmark)
        profile[13] = rng.uniform(0.7, 0.95)   # GYS1
        # AKT moderate (survival signaling partially active)
        profile[14] = rng.uniform(0.4, 0.6)    # AKT

        profiles.append(profile)

    # --- Healthy / Therapeutic Target Profiles ---
    # Ideal post-therapy state: GAA restored, inflammation resolved
    for _ in range(n_healthy):
        profile = np.zeros(cfg.n_genes)

        # GAA restored (therapeutic success)
        profile[0] = rng.uniform(0.7, 0.95)    # GAA
        # TFEB active (lysosomal biogenesis restored)
        profile[1] = rng.uniform(0.7, 0.90)    # TFEB
        # mTOR balanced
        profile[2] = rng.uniform(0.3, 0.5)     # mTOR
        # Lysosomal function restored
        profile[3] = rng.uniform(0.7, 0.90)    # LAMP1
        profile[4] = rng.uniform(0.7, 0.90)    # LAMP2
        # Healthy autophagy flux
        profile[5] = rng.uniform(0.5, 0.7)     # LC3
        profile[6] = rng.uniform(0.5, 0.7)     # BECN1
        profile[7] = rng.uniform(0.5, 0.7)     # ATG5
        # p62 cleared (functional autophagy)
        profile[8] = rng.uniform(0.1, 0.3)     # p62
        # Inflammation resolved
        profile[9] = rng.uniform(0.1, 0.3)     # NFKB
        profile[10] = rng.uniform(0.05, 0.20)  # TNFa
        profile[11] = rng.uniform(0.05, 0.20)  # IL6
        # No apoptosis
        profile[12] = rng.uniform(0.05, 0.15)  # CASP3
        # Glycogen synthesis normalized
        profile[13] = rng.uniform(0.1, 0.3)    # GYS1
        # AKT survival signaling healthy
        profile[14] = rng.uniform(0.5, 0.7)    # AKT

        profiles.append(profile)

    # --- Intermediate / Noisy Profiles ---
    # Represent partial therapeutic responses and biological variability
    for _ in range(n_intermediate):
        # Blend between disease and healthy with noise
        alpha = rng.uniform(0.2, 0.8)  # Blending factor

        # Create a profile by interpolating between disease and healthy archetypes
        disease_archetype = profiles[rng.randint(0, n_disease)]
        healthy_archetype = profiles[rng.randint(n_disease, n_disease + n_healthy)]

        profile = alpha * healthy_archetype + (1 - alpha) * disease_archetype
        # Add biological noise
        noise = rng.normal(0, 0.05, cfg.n_genes)
        profile = np.clip(profile + noise, 0.0, 1.0)

        profiles.append(profile)

    # Create DataFrame
    data = np.array(profiles)
    df = pd.DataFrame(data, columns=cfg.gene_names)

    # Add metadata columns
    labels = (["disease"] * n_disease +
              ["healthy"] * n_healthy +
              ["intermediate"] * n_intermediate)
    df.insert(0, "condition", labels)

    return df


def save_dataset(df: pd.DataFrame, filename: str = "synthetic_grn.csv",
                 directory: str = None) -> str:
    """
    Save a gene expression dataset to CSV.

    Args:
        df: DataFrame with expression profiles
        filename: Output filename
        directory: Output directory (defaults to DATA_DIR)

    Returns:
        str: Full path to the saved file
    """
    directory = directory or DATA_DIR
    os.makedirs(directory, exist_ok=True)
    filepath = os.path.join(directory, filename)
    df.to_csv(filepath, index=False)
    return filepath


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load a gene expression dataset from CSV.

    Args:
        filepath: Path to the CSV file

    Returns:
        pd.DataFrame: Expression matrix with gene names as columns
    """
    return pd.read_csv(filepath)


def get_expression_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Extract the numerical expression matrix from a DataFrame,
    excluding any metadata columns (e.g., 'condition').

    Args:
        df: DataFrame with expression profiles

    Returns:
        np.ndarray: Expression matrix of shape (n_samples, n_genes)
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return df[numeric_cols].values


def get_disease_profiles(df: pd.DataFrame) -> np.ndarray:
    """Extract only disease-state expression profiles."""
    return get_expression_matrix(df[df["condition"] == "disease"])


def get_healthy_profiles(df: pd.DataFrame) -> np.ndarray:
    """Extract only healthy-state expression profiles."""
    return get_expression_matrix(df[df["condition"] == "healthy"])


# ============================================================================
# CLI: Generate and save the default synthetic dataset
# ============================================================================
if __name__ == "__main__":
    print("Generating synthetic GRN dataset...")
    dataset = generate_synthetic_dataset(n_samples=100)
    path = save_dataset(dataset)
    print(f"Dataset saved to: {path}")
    print(f"Shape: {dataset.shape}")
    print(f"\nCondition distribution:")
    print(dataset["condition"].value_counts())
    print(f"\nExpression statistics:")
    print(dataset.describe().round(3))
