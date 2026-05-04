# 🧬 SSA Gene Therapy Optimization Framework

**Salp Swarm Algorithm for Regulatory Pathway Optimization in Translational Gene Therapy**

A computational framework that uses the Salp Swarm Algorithm (SSA) to optimize gene regulatory pathways for therapeutic outcomes, modeled on GAA (acid alpha-glucosidase) gene therapy for Pompe disease.

> ⚠️ **Disclaimer**: This is a computational optimization model. No clinical or therapeutic claims are implied.

## 📁 Project Structure

```
├── config.py              # Centralized configuration
├── main.py                # Run all experiments
├── requirements.txt       # Dependencies
├── src/
│   ├── ssa.py             # Salp Swarm Algorithm
│   ├── mo_ssa.py          # Multi-Objective SSA (Pareto)
│   ├── ga.py              # Genetic Algorithm baseline
│   ├── pso.py             # PSO baseline
│   ├── fitness.py         # Multi-component fitness function
│   ├── grn_model.py       # Gene Regulatory Network
│   ├── data_loader.py     # Synthetic dataset generation
│   └── visualization.py   # Publication-quality plots
├── app/
│   ├── flask_app.py       # Web interface
│   ├── templates/         # HTML templates
│   └── static/            # CSS styles
├── data/                  # Generated datasets
├── results/               # Generated plots & tables
└── paper/                 # Research paper draft
```

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run all experiments
python main.py

# Launch web interface
python app/flask_app.py
```

## 🧬 Gene Regulatory Network

15-gene network based on GAA/Pompe disease pathways:
- **Therapeutic targets**: GAA, TFEB, LAMP1, LAMP2
- **Disease markers**: TNFα, IL-6, GYS1
- **Toxicity indicators**: CASP3, NF-κB
- **Autophagy module**: LC3, BECN1, ATG5
- **Survival signaling**: AKT, mTOR

## 📊 Experiments

1. **Single-objective comparison**: SSA vs GA vs PSO (30 independent runs)
2. **Convergence analysis**: Mean ± std convergence curves
3. **Sensitivity analysis**: Population size impact
4. **Multi-objective optimization**: Pareto front (MO-SSA)

## 📈 Output

- Convergence curves, box plots, heatmaps
- Network graph visualization
- Pareto front plots
- Radar chart comparison
- Statistical summary (Wilcoxon rank-sum tests)

## 📄 Research Paper

Full academic paper draft in `paper/research_paper.md` following IGI Global formatting.

## 🔧 Configuration

All parameters are configurable in `config.py`:
- Algorithm parameters (population, iterations, bounds)
- Fitness weights (disease, therapeutic, toxicity, stability)
- Experimental design (runs, significance level)

## License

Academic use only. See paper for citation information.
