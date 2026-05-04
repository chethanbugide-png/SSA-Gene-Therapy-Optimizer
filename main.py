"""
Main Experiment Runner
=======================
Orchestrates all experiments for the SSA Gene Therapy Optimization Framework.
Runs single-objective comparison, convergence analysis, sensitivity analysis,
and multi-objective Pareto front generation.
"""

import numpy as np
import pandas as pd
import time
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (RANDOM_SEED, RESULTS_DIR, grn_config, fitness_config,
                    ssa_config, ga_config, pso_config, mossa_config,
                    experiment_config, SSAConfig, GAConfig, PSOConfig)
from src.grn_model import GeneRegulatoryNetwork
from src.fitness import FitnessEvaluator
from src.data_loader import generate_synthetic_dataset, save_dataset
from src.ssa import SalpSwarmAlgorithm
from src.ga import GeneticAlgorithm
from src.pso import ParticleSwarmOptimization
from src.mo_ssa import MultiObjectiveSSA
from src.visualization import (plot_convergence_curves, plot_convergence_with_std,
                                plot_fitness_boxplot, plot_gene_expression_heatmap,
                                plot_network_graph, plot_pareto_front,
                                plot_sensitivity_analysis, plot_radar_chart)


def run_single_experiment(algorithm_class, config, fitness_func, seed):
    """Run a single optimization experiment and return results."""
    optimizer = algorithm_class(config=config, seed=seed)
    best_pos, best_fit, conv = optimizer.optimize(fitness_func)
    return best_pos, best_fit, conv


def experiment1_single_objective(fitness_func, n_runs=30):
    """Experiment 1: Single-objective comparison (SSA vs GA vs PSO)."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Single-Objective Optimization Comparison")
    print("="*70)

    all_results = {'SSA': {'fitness': [], 'curves': [], 'best_pos': None, 'best_fit': float('inf')},
                   'GA':  {'fitness': [], 'curves': [], 'best_pos': None, 'best_fit': float('inf')},
                   'PSO': {'fitness': [], 'curves': [], 'best_pos': None, 'best_fit': float('inf')}}

    algorithms = [
        ('SSA', SalpSwarmAlgorithm, ssa_config),
        ('GA',  GeneticAlgorithm,   ga_config),
        ('PSO', ParticleSwarmOptimization, pso_config)
    ]

    for name, algo_class, config in algorithms:
        print(f"\n  Running {name} ({n_runs} independent runs)...")
        t0 = time.time()
        for run in range(n_runs):
            seed = RANDOM_SEED + run
            pos, fit, curve = run_single_experiment(algo_class, config, fitness_func, seed)
            all_results[name]['fitness'].append(fit)
            all_results[name]['curves'].append(curve)
            if fit < all_results[name]['best_fit']:
                all_results[name]['best_fit'] = fit
                all_results[name]['best_pos'] = pos.copy()
        elapsed = time.time() - t0
        print(f"    Completed in {elapsed:.1f}s | Best: {all_results[name]['best_fit']:.6f}")

    # Statistical summary
    print("\n  --- Statistical Summary ---")
    summary_data = []
    for name in ['SSA', 'GA', 'PSO']:
        fits = all_results[name]['fitness']
        summary_data.append({
            'Algorithm': name, 'Best': f"{np.min(fits):.6f}",
            'Mean': f"{np.mean(fits):.6f}", 'Std': f"{np.std(fits):.6f}",
            'Median': f"{np.median(fits):.6f}", 'Worst': f"{np.max(fits):.6f}"
        })
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    # Wilcoxon rank-sum tests
    from scipy import stats
    print("\n  --- Statistical Tests (Wilcoxon rank-sum) ---")
    for baseline in ['GA', 'PSO']:
        stat, p = stats.ranksums(all_results['SSA']['fitness'], all_results[baseline]['fitness'])
        sig = "Yes (p<0.05)" if p < 0.05 else "No"
        print(f"    SSA vs {baseline}: statistic={stat:.4f}, p-value={p:.6f}, Significant: {sig}")

    # Save summary
    summary_df.to_csv(os.path.join(RESULTS_DIR, 'experiment1_summary.csv'), index=False)

    return all_results


def experiment2_convergence(all_results):
    """Experiment 2: Convergence analysis with mean ± std."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Convergence Analysis")
    print("="*70)

    # Plot single best run convergence
    best_run_results = {}
    for name in ['SSA', 'GA', 'PSO']:
        best_idx = np.argmin(all_results[name]['fitness'])
        best_run_results[name] = {'convergence_curve': all_results[name]['curves'][best_idx]}
    plot_convergence_curves(best_run_results)

    # Plot mean ± std convergence
    all_curves = {name: all_results[name]['curves'] for name in ['SSA', 'GA', 'PSO']}
    plot_convergence_with_std(all_curves)

    print("  Convergence plots generated.")


def experiment3_sensitivity(fitness_func):
    """Experiment 3: Sensitivity analysis on population size."""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Sensitivity Analysis (Population Size)")
    print("="*70)

    pop_sizes = experiment_config.population_sizes
    n_sens_runs = 10
    fitness_results = []

    for ps in pop_sizes:
        print(f"  Testing pop_size = {ps}...")
        fits = []
        for run in range(n_sens_runs):
            cfg = SSAConfig(pop_size=ps)
            _, fit, _ = run_single_experiment(SalpSwarmAlgorithm, cfg, fitness_func, RANDOM_SEED + run)
            fits.append(fit)
        fitness_results.append(fits)
        print(f"    Mean fitness: {np.mean(fits):.6f} ± {np.std(fits):.6f}")

    plot_sensitivity_analysis('Population Size', pop_sizes, fitness_results)
    print("  Sensitivity analysis complete.")
    return pop_sizes, fitness_results


def experiment4_multi_objective(evaluator):
    """Experiment 4: Multi-objective optimization with Pareto front."""
    print("\n" + "="*70)
    print("EXPERIMENT 4: Multi-Objective Optimization (MO-SSA)")
    print("="*70)

    mo_ssa = MultiObjectiveSSA(config=mossa_config, seed=RANDOM_SEED)
    archive_pos, archive_obj = mo_ssa.optimize(evaluator.evaluate_multi_objective, verbose=True)

    print(f"\n  Pareto front size: {len(archive_pos)}")
    if len(archive_obj) > 0:
        obj_names = ['Disease', 'Therapeutic', 'Toxicity', 'Stability']
        for i, name in enumerate(obj_names):
            print(f"    {name}: min={archive_obj[:, i].min():.4f}, "
                  f"max={archive_obj[:, i].max():.4f}, mean={archive_obj[:, i].mean():.4f}")
        plot_pareto_front(archive_obj)

    return archive_pos, archive_obj


def generate_visualizations(all_results, evaluator, grn):
    """Generate all remaining visualizations."""
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)

    # Fitness boxplot
    all_fitness = {name: all_results[name]['fitness'] for name in ['SSA', 'GA', 'PSO']}
    plot_fitness_boxplot(all_fitness)

    # Gene expression heatmap
    dataset = generate_synthetic_dataset(n_samples=10)
    disease_profile = dataset[dataset['condition'] == 'disease'].iloc[0, 1:].values.astype(float)
    healthy_profile = dataset[dataset['condition'] == 'healthy'].iloc[0, 1:].values.astype(float)
    optimized_profile = all_results['SSA']['best_pos']

    expression_dict = {
        'Disease State': disease_profile,
        'SSA Optimized': optimized_profile,
        'Healthy Reference': healthy_profile
    }
    plot_gene_expression_heatmap(expression_dict)

    # Network graph
    plot_network_graph(grn.get_adjacency_matrix(), grn.get_gene_names())

    # Radar chart
    evaluator_ref = evaluator
    radar_metrics = {}
    for name in ['SSA', 'GA', 'PSO']:
        comps = evaluator_ref.evaluate_components(all_results[name]['best_pos'])
        # Invert so higher = better for radar
        radar_metrics[name] = {
            'Disease Reduction': 1 - comps['disease_marker'],
            'Therapeutic Activation': 1 - comps['therapeutic_activation'],
            'Low Toxicity': 1 - min(comps['toxicity_penalty'], 1.0),
            'Stability': 1 - min(comps['stability_penalty'], 1.0),
            'Overall Fitness': 1 - min(comps['composite'], 1.0)
        }
    plot_radar_chart(radar_metrics)

    print("  All visualizations generated.")


def print_best_solution_analysis(best_pos, evaluator, gene_names):
    """Analyze and print the best solution found by SSA."""
    print("\n" + "="*70)
    print("BEST SOLUTION ANALYSIS (SSA)")
    print("="*70)

    comps = evaluator.evaluate_components(best_pos)
    print(f"\n  Composite Fitness: {comps['composite']:.6f}")
    print(f"  Disease Marker Score: {comps['disease_marker']:.6f}")
    print(f"  Therapeutic Activation Score: {comps['therapeutic_activation']:.6f}")
    print(f"  Toxicity Penalty: {comps['toxicity_penalty']:.6f}")
    print(f"  Stability Penalty: {comps['stability_penalty']:.6f}")

    print(f"\n  Optimized Gene Expression Profile:")
    print(f"  {'Gene':<10} {'Expression':>12} {'Category'}")
    print(f"  {'-'*45}")

    categories = {}
    for idx in grn_config.therapeutic_genes: categories[idx] = 'Therapeutic'
    for idx in grn_config.disease_markers: categories[idx] = 'Disease'
    for idx in grn_config.toxicity_genes: categories[idx] = 'Toxicity'
    for idx in grn_config.autophagy_genes: categories[idx] = 'Autophagy'
    for idx in grn_config.survival_genes: categories[idx] = 'Survival'

    for i, (name, val) in enumerate(zip(gene_names, best_pos)):
        cat = categories.get(i, 'Other')
        bar = '#' * int(val * 20)
        print(f"  {name:<10} {val:>10.4f}   {cat:<12} {bar}")


def main():
    """Main entry point — run all experiments."""
    print("=" * 70)
    print("  SSA Gene Therapy Optimization Framework")
    print("  Salp Swarm Algorithm for Regulatory Pathway Optimization")
    print("=" * 70)

    np.random.seed(RANDOM_SEED)

    # --- Setup ---
    print("\n[1/6] Initializing Gene Regulatory Network...")
    grn = GeneRegulatoryNetwork()
    evaluator = FitnessEvaluator(grn=grn)

    print("[2/6] Generating synthetic dataset...")
    dataset = generate_synthetic_dataset(n_samples=100)
    data_path = save_dataset(dataset)
    print(f"  Dataset saved: {data_path} ({dataset.shape})")

    # --- Experiments ---
    print("\n[3/6] Running optimization experiments...")
    n_runs = experiment_config.n_runs
    all_results = experiment1_single_objective(evaluator.evaluate, n_runs=n_runs)

    print("\n[4/6] Convergence analysis...")
    experiment2_convergence(all_results)

    print("\n[5/6] Sensitivity analysis...")
    experiment3_sensitivity(evaluator.evaluate)

    print("\n[6/6] Multi-objective optimization...")
    experiment4_multi_objective(evaluator)

    # --- Visualizations & Analysis ---
    generate_visualizations(all_results, evaluator, grn)
    print_best_solution_analysis(all_results['SSA']['best_pos'], evaluator, grn_config.gene_names)

    print("\n" + "="*70)
    print(f"ALL EXPERIMENTS COMPLETE. Results saved to: {RESULTS_DIR}")
    print("="*70)


if __name__ == "__main__":
    main()
