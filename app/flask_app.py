"""
Flask Web Interface for SSA Gene Therapy Optimization
======================================================
Interactive dashboard for configuring parameters, running optimizations,
and visualizing results in real-time.
"""

import sys, os, io, base64, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify
from config import (RANDOM_SEED, grn_config, fitness_config,
                    SSAConfig, GAConfig, PSOConfig)
from src.grn_model import GeneRegulatoryNetwork
from src.fitness import FitnessEvaluator
from src.ssa import SalpSwarmAlgorithm
from src.ga import GeneticAlgorithm
from src.pso import ParticleSwarmOptimization

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


app = Flask(__name__)


def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string for embedding."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_str


@app.route('/')
def index():
    """Render the main dashboard."""
    return render_template('index.html', gene_names=grn_config.gene_names)


@app.route('/run', methods=['POST'])
def run_optimization():
    """Run optimization with user-specified parameters."""
    try:
        data = request.get_json()
        pop_size = int(data.get('pop_size', 50))
        max_iter = int(data.get('max_iter', 100))
        algorithm = data.get('algorithm', 'SSA')
        seed = int(data.get('seed', RANDOM_SEED))

        # Setup
        grn = GeneRegulatoryNetwork()
        evaluator = FitnessEvaluator(grn=grn)

        configs = {
            'SSA': (SalpSwarmAlgorithm, SSAConfig(pop_size=pop_size, max_iter=max_iter)),
            'GA':  (GeneticAlgorithm, GAConfig(pop_size=pop_size, max_iter=max_iter)),
            'PSO': (ParticleSwarmOptimization, PSOConfig(pop_size=pop_size, max_iter=max_iter))
        }

        algo_class, config = configs[algorithm]
        optimizer = algo_class(config=config, seed=seed)
        best_pos, best_fit, conv_curve = optimizer.optimize(evaluator.evaluate)

        # Generate convergence plot
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(range(1, len(conv_curve)+1), conv_curve, color='#E74C3C', linewidth=2)
        ax.set_xlabel('Iteration'); ax.set_ylabel('Fitness')
        ax.set_title(f'{algorithm} Convergence'); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        conv_img = fig_to_base64(fig)

        # Gene expression bar chart
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        colors = ['#27AE60' if i in grn_config.therapeutic_genes
                  else '#E74C3C' if i in grn_config.disease_markers
                  else '#E67E22' if i in grn_config.toxicity_genes
                  else '#3498DB' for i in range(len(grn_config.gene_names))]
        ax2.bar(grn_config.gene_names, best_pos, color=colors, edgecolor='black', linewidth=0.5)
        ax2.set_ylabel('Expression Level'); ax2.set_title('Optimized Gene Expression')
        ax2.set_ylim(0, 1); plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        expr_img = fig_to_base64(fig2)

        # Component scores
        comps = evaluator.evaluate_components(best_pos)

        return jsonify({
            'success': True,
            'best_fitness': round(best_fit, 6),
            'convergence_image': conv_img,
            'expression_image': expr_img,
            'components': {k: round(v, 6) for k, v in comps.items()},
            'gene_expression': {name: round(float(val), 4)
                              for name, val in zip(grn_config.gene_names, best_pos)}
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)
