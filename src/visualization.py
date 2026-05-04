"""
Visualization Module
=====================
Publication-quality figures for SSA gene therapy optimization results.
All plots use matplotlib with 300 DPI and proper labels/legends.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RESULTS_DIR, grn_config, experiment_config

# Publication style
plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
    'figure.dpi': experiment_config.figure_dpi, 'savefig.dpi': experiment_config.figure_dpi,
    'figure.facecolor': 'white'
})

def plot_convergence_curves(results_dict: dict, save_path: str = None):
    """Plot convergence curves for SSA vs GA vs PSO."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'SSA': '#E74C3C', 'GA': '#3498DB', 'PSO': '#2ECC71'}
    styles = {'SSA': '-', 'GA': '--', 'PSO': '-.'}

    for name, data in results_dict.items():
        curve = data['convergence_curve']
        ax.plot(range(1, len(curve)+1), curve, linestyle=styles.get(name, '-'),
                color=colors.get(name, '#333'), linewidth=2, label=name)

    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Best Fitness Value', fontweight='bold')
    ax.set_title('Convergence Comparison: SSA vs GA vs PSO', fontweight='bold')
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, len(list(results_dict.values())[0]['convergence_curve']))
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'convergence_curves.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_convergence_with_std(all_curves: dict, save_path: str = None):
    """Plot mean convergence ± std over multiple runs."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'SSA': '#E74C3C', 'GA': '#3498DB', 'PSO': '#2ECC71'}

    for name, curves in all_curves.items():
        arr = np.array(curves)
        mean_curve = np.mean(arr, axis=0)
        std_curve = np.std(arr, axis=0)
        iters = np.arange(1, len(mean_curve)+1)
        c = colors.get(name, '#333')
        ax.plot(iters, mean_curve, color=c, linewidth=2, label=f'{name} (mean)')
        ax.fill_between(iters, mean_curve - std_curve, mean_curve + std_curve,
                        color=c, alpha=0.15)

    ax.set_xlabel('Iteration', fontweight='bold')
    ax.set_ylabel('Fitness Value', fontweight='bold')
    ax.set_title('Convergence Analysis (Mean ± Std, 30 Runs)', fontweight='bold')
    ax.legend(frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'convergence_std.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_fitness_boxplot(all_fitness: dict, save_path: str = None):
    """Box plot of final fitness values across independent runs."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#E74C3C', '#3498DB', '#2ECC71']
    data = [all_fitness[name] for name in all_fitness]
    labels = list(all_fitness.keys())

    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=True,
                    widths=0.5, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='gold', markersize=8))
    for patch, color in zip(bp['boxes'], colors[:len(data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel('Best Fitness Value', fontweight='bold')
    ax.set_title('Fitness Distribution Comparison (30 Runs)', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'fitness_boxplot.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_gene_expression_heatmap(expression_dict: dict, save_path: str = None):
    """Heatmap comparing disease, optimized, and healthy gene expression profiles."""
    fig, ax = plt.subplots(figsize=(14, 5))
    gene_names = grn_config.gene_names
    labels = list(expression_dict.keys())
    data = np.array([expression_dict[k] for k in labels])

    sns.heatmap(data, xticklabels=gene_names, yticklabels=labels,
                cmap='RdYlGn', annot=True, fmt='.2f', linewidths=0.5,
                vmin=0, vmax=1, ax=ax, cbar_kws={'label': 'Expression Level'})
    ax.set_title('Gene Expression Profiles: Disease → Optimized → Healthy', fontweight='bold')
    ax.set_xlabel('Genes', fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'expression_heatmap.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_network_graph(adjacency_matrix: np.ndarray, gene_names: list,
                       save_path: str = None):
    """Visualize the GRN topology with activation/inhibition edges."""
    try:
        import networkx as nx
    except ImportError:
        print("  networkx not available, skipping network graph")
        return None

    fig, ax = plt.subplots(figsize=(12, 10))
    G = nx.DiGraph()
    for name in gene_names:
        G.add_node(name)

    edge_colors, edge_widths = [], []
    for i in range(len(gene_names)):
        for j in range(len(gene_names)):
            w = adjacency_matrix[i, j]
            if abs(w) > 0.01:
                G.add_edge(gene_names[j], gene_names[i], weight=w)
                edge_colors.append('#2ECC71' if w > 0 else '#E74C3C')
                edge_widths.append(abs(w) * 3)

    # Node categories
    node_colors = []
    cat_colors = {'therapeutic': '#27AE60', 'disease': '#E74C3C',
                  'toxicity': '#E67E22', 'autophagy': '#3498DB',
                  'survival': '#9B59B6', 'other': '#95A5A6'}
    th = set(grn_config.therapeutic_genes)
    dm = set(grn_config.disease_markers)
    tx = set(grn_config.toxicity_genes)
    au = set(grn_config.autophagy_genes)
    sv = set(grn_config.survival_genes)

    for idx in range(len(gene_names)):
        if idx in th: node_colors.append(cat_colors['therapeutic'])
        elif idx in dm: node_colors.append(cat_colors['disease'])
        elif idx in tx: node_colors.append(cat_colors['toxicity'])
        elif idx in au: node_colors.append(cat_colors['autophagy'])
        elif idx in sv: node_colors.append(cat_colors['survival'])
        else: node_colors.append(cat_colors['other'])

    pos = nx.spring_layout(G, seed=42, k=2.5)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=800,
                           alpha=0.9, ax=ax, edgecolors='black', linewidths=1.5)
    nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths,
                           alpha=0.7, arrows=True, arrowsize=15,
                           connectionstyle='arc3,rad=0.1', ax=ax)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=n.title()) for n, c in cat_colors.items()]
    legend_elements += [Patch(facecolor='#2ECC71', label='Activation (edge)'),
                        Patch(facecolor='#E74C3C', label='Inhibition (edge)')]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9)
    ax.set_title('Gene Regulatory Network Topology (GAA/Pompe Pathway)', fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'network_graph.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_pareto_front(archive_objectives: np.ndarray, save_path: str = None):
    """Visualize Pareto front for 2 selected objectives."""
    if archive_objectives is None or len(archive_objectives) == 0:
        print("  No Pareto front data to plot")
        return None

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    obj_names = ['Disease Marker', 'Therapeutic (1-act)', 'Toxicity', 'Stability']
    pairs = [(0, 1), (0, 2), (1, 2)]

    for ax, (i, j) in zip(axes, pairs):
        ax.scatter(archive_objectives[:, i], archive_objectives[:, j],
                   c='#E74C3C', s=40, alpha=0.7, edgecolors='black', linewidth=0.5)
        ax.set_xlabel(obj_names[i], fontweight='bold')
        ax.set_ylabel(obj_names[j], fontweight='bold')
        ax.set_title(f'{obj_names[i]} vs {obj_names[j]}', fontweight='bold')
        ax.grid(True, alpha=0.3)

    fig.suptitle('Pareto Front (MO-SSA)', fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'pareto_front.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_sensitivity_analysis(param_name: str, param_values: list,
                               fitness_results: list, save_path: str = None):
    """Bar chart for sensitivity analysis of a parameter."""
    fig, ax = plt.subplots(figsize=(8, 5))
    means = [np.mean(f) for f in fitness_results]
    stds = [np.std(f) for f in fitness_results]
    x = range(len(param_values))

    bars = ax.bar(x, means, yerr=stds, capsize=5, color='#3498DB',
                  alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in param_values])
    ax.set_xlabel(param_name, fontweight='bold')
    ax.set_ylabel('Mean Best Fitness', fontweight='bold')
    ax.set_title(f'Sensitivity Analysis: {param_name}', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, f'sensitivity_{param_name.lower().replace(" ", "_")}.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def plot_radar_chart(metrics_dict: dict, save_path: str = None):
    """Radar chart for multi-criteria algorithm comparison."""
    categories = list(list(metrics_dict.values())[0].keys())
    n_cats = len(categories)
    angles = np.linspace(0, 2 * np.pi, n_cats, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    colors = {'SSA': '#E74C3C', 'GA': '#3498DB', 'PSO': '#2ECC71'}

    for name, metrics in metrics_dict.items():
        values = [metrics[cat] for cat in categories]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=name,
                color=colors.get(name, '#333'))
        ax.fill(angles, values, alpha=0.1, color=colors.get(name, '#333'))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_title('Multi-Criteria Algorithm Comparison', fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    plt.tight_layout()
    path = save_path or os.path.join(RESULTS_DIR, 'radar_chart.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")
    return path
