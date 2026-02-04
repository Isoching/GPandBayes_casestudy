# GPR + Bayesian Optimization Case Study

**Date**: 2026-02-04  
**Author**: Yuanjing Zhao  
**Version**: v1.0.0

A complete end-to-end example of Gaussian Process Regression (GPR) coupled with Bayesian Optimization (BO) for efficient black-box function optimization.

---

## 📋 Contents

This repository contains the following key files:

### 1. **Main Script**
- **`gpr_and_bayesian_optimization.py`** (v1.0.0)
  - Complete single-file implementation
  - Generates synthetic data, trains GPR, runs 15 BO iterations
  - Produces 6 publication-quality figures + numerical results
  - **Run**: `python3 gpr_and_bayesian_optimization.py` (with Agg backend for headless mode)

### 2. **Analysis & Documentation**

| File | Format | Purpose |
|------|--------|---------|
| **ANALYSIS_REPORT.md** | Markdown | Detailed findings for all 6 figures (6 sections, one per plot) |
| **GPR_BO_Results_Notebook.ipynb** | Jupyter | Interactive notebook with embedded figures + summary statistics |

### 3. **Generated Outputs**

#### Figure Files (PNG, 200 DPI)
```
fig1_learning_r2.png       → Learning curve: Test R² vs training size
fig2_rmse.png              → Error curve: Test RMSE vs training size
fig3_gpr_fit.png           → Fitted function: GPR mean + 95% CI vs true function
fig4_bo_progress.png       → BO progress: Best observed value per iteration
fig5_bo_surrogate.png      → Final surrogate: Posterior mean + BO samples
fig6_ucb.png               → Acquisition function: UCB surface
```

#### Data File (NumPy Binary)
```
gpr_bo_results.npz        → Binary archive of all computed arrays
                           (for Python analysis, not human-readable)
```

---

## 🎯 Quick Start

### Prerequisites
```bash
pip install numpy matplotlib scikit-learn
```

### Run the Full Pipeline
```bash
# Execute the main script (generates 6 figures + results.npz)
export MPLBACKEND=Agg  # Use non-interactive backend
python3 gpr_and_bayesian_optimization.py

# Then, view analysis
# Option 1: Read the markdown report
cat ANALYSIS_REPORT.md

# Option 2: Open the Jupyter notebook (interactive)
jupyter notebook GPR_BO_Results_Notebook.ipynb
```

---

## 📊 High-Level Results

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| **GPR Test R²** | 0.9425 | Explains 94.25% of variance |
| **Test RMSE** | 0.1643 | Close to observation noise σ=0.15 |
| **95% CI Coverage** | 98% | Uncertainty well-calibrated |
| **BO Initial Best** | y ≈ 1.1591 | 5 random samples |
| **BO Final Best** | y ≈ 1.4941 | After 15 BO iterations |
| **BO Improvement** | +28.9% | Total gain over initial |
| **Function Queries** | 20 | 5 initial + 15 BO iterations |
| **Surrogate Optimum Error** | 0.0401 | Distance from true optimum |

---

## 🔬 Workflow Overview

```
┌─────────────────────────────────────────────────────────────┐
│ 1. SYNTHETIC DATA GENERATION                                │
│    - Target: y = sin(3x) + 0.3x, x ∈ [-2, 2]              │
│    - Noise: σ = 0.15 (Gaussian)                             │
│    - 80 points: 25 training, 55 test                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│ 2. GPR SURROGATE TRAINING (Figures 1-3)                     │
│    - Kernel: ConstantKernel × RBF + WhiteKernel           │
│    - Learn: X → y mapping                                   │
│    - Outputs: Posterior mean + uncertainty                  │
│    - Results: R²=0.94, RMSE=0.16, CI coverage=98%          │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│ 3. BAYESIAN OPTIMIZATION (Figures 4-6)                      │
│    ┌─────────────────────────────────────────────┐          │
│    │ Loop: 15 iterations                         │          │
│    │  a) Fit GP to current BO data               │          │
│    │  b) Compute UCB on candidate grid           │          │
│    │  c) Select argmax(UCB)                      │          │
│    │  d) Query objective at selected point       │          │
│    │  e) Add to BO dataset                       │          │
│    └─────────────────────────────────────────────┘          │
│    Results: +28.9% improvement, 20 queries total           │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│ 4. VISUALIZATION & ANALYSIS                                 │
│    - 6 publication-quality figures                          │
│    - Detailed statistical report                            │
│    - Interactive Jupyter notebook                           │
└─────────────────────────────────────────────────────────────┘
```

---

## 📖 Reading Guide

### For Quick Summary
1. Read this README (you are here)
2. Check the **Results Table** above

### For Detailed Analysis
1. **ANALYSIS_REPORT.md** - Section-by-section breakdown of all 6 figures with:
   - Key metrics and findings
   - Interpretation and insights
   - Parameter settings in appendix

### For Interactive Exploration
1. **GPR_BO_Results_Notebook.ipynb** - Jupyter notebook with:
   - Embedded PNG figures
   - Live Python code for summary statistics
   - Mathematical formulas (LaTeX)
   - Cell-by-cell execution

### For Code Understanding
1. **gpr_and_bayesian_optimization.py** - Well-commented single script:
   - 13 marked sections (helpers, data, GPR, BO, plots)
   - Inline explanations for every step
   - ~280 lines, easy to follow

---

## 🔧 Customization

To modify and re-run experiments:

### Change Objective Function
```python
# In gpr_and_bayesian_optimization.py, modify:
def true_function(x: np.ndarray) -> np.ndarray:
    return np.sin(3.0 * x) + 0.3 * x  # ← CHANGE THIS
```

### Adjust Hyperparameters
```python
n_init = 5           # ← Initial random samples
n_bo_iters = 15      # ← BO iterations
kappa = 2.0          # ← Exploration weight in UCB
noise_sigma = 0.15   # ← Observation noise level
bounds = (-2.0, 2.0) # ← Search domain
```

### Change Kernel
```python
kernel = ConstantKernel(1.0, (1e-2, 1e2)) * \
         RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + \
         WhiteKernel(...)  # ← Replace with Matern, etc.
```

### Use Different Acquisition Function
Replace UCB with Expected Improvement (EI) or Probability of Improvement (PI):
```python
# Current (UCB):
ucb = mu + kappa * std

# Alternative (EI, requires fmin calculation):
# ... implement EI formula here
```

---

## 📊 Key Insights

### 1. Learning Curve (Figure 1-2)
- **Finding**: R² improves dramatically up to 19 training points, then plateaus
- **Implication**: Marginal benefit of additional data diminishes; 19 points sufficient for this function complexity

### 2. Fitted Function (Figure 3)
- **Finding**: GPR posterior mean matches true function, 95% CI covers 98% of true values
- **Implication**: Model is well-calibrated; no over-confidence or under-estimation

### 3. BO Progress (Figure 4)
- **Finding**: One major improvement at iteration 4 (+0.335); plateau afterward
- **Implication**: BO quickly discovers high-value region; exploration exhausted or utilization-focused

### 4. Surrogate Accuracy (Figure 5)
- **Finding**: Surrogate optimum at x=0.516, true at x=0.556; distance 0.040 (~1% of domain)
- **Implication**: 20 BO samples give excellent global optimization accuracy

### 5. Acquisition Function (Figure 6)
- **Finding**: UCB peaks where posterior mean is high AND uncertainty is moderate
- **Implication**: κ=2.0 achieves good balance; higher κ would emphasize exploration more

---

## 🎓 Educational Value

This case study is ideal for learning:

1. **Gaussian Process Fundamentals**
   - Kernel selection and hyperparameter optimization
   - Posterior inference (mean + variance)
   - Uncertainty quantification

2. **Bayesian Optimization**
   - Surrogate-based optimization
   - Acquisition function design
   - Exploration-exploitation tradeoff

3. **Practical Machine Learning**
   - Synthetic data generation
   - Train/test evaluation
   - Hyperparameter impact on performance

4. **Visualization & Communication**
   - Publication-quality plotting
   - Clear data presentation
   - Results summarization

---

## 🚀 Real-World Applications

Adapt this framework for:

- **Hyperparameter Optimization**: Optimize ML model hyperparameters (learning rate, regularization, etc.)
- **Experimental Design**: Design experiments to maximize yield/efficiency with limited budget
- **Neural Architecture Search**: Optimize NN architecture parameters (layer sizes, dropout rates)
- **Drug Discovery**: Optimize molecule properties with expensive simulations
- **Engineering Tuning**: Optimize control parameters (pressure, temperature) in manufacturing
- **AutoML**: Automated selection of algorithms and hyperparameters

---

## 📝 Citation

If you use this code or results, cite as:

```bibtex
@software{gpr_bo_casestudy_2026,
  author = {Yuanjing Zhao},
  title = {GPR + Bayesian Optimization Case Study},
  year = {2026},
  month = {2},
  day = {4},
  url = {https://github.com/isoching/GPandBayes_casestudy}
}
```

---

## 📧 Contact & Support

For questions, modifications, or suggestions:
- Check the code comments in `gpr_and_bayesian_optimization.py`
- Review `ANALYSIS_REPORT.md` for detailed interpretation
- Explore `GPR_BO_Results_Notebook.ipynb` for interactive analysis

---

## 📄 File Reference

```
GPandBayes_casestudy/
├── gpr_and_bayesian_optimization.py    [Main script]
├── ANALYSIS_REPORT.md                  [Detailed report]
├── GPR_BO_Results_Notebook.ipynb       [Interactive notebook]
├── README.md                           [This file]
│
├── fig1_learning_r2.png                [Learning curve]
├── fig2_rmse.png                       [Error curve]
├── fig3_gpr_fit.png                    [Function fit]
├── fig4_bo_progress.png                [BO progress]
├── fig5_bo_surrogate.png               [Final surrogate]
├── fig6_ucb.png                        [Acquisition function]
│
├── gpr_bo_results.npz                  [Data archive (binary)]
├── analyze_gpr_bo_results.py           [Analysis helper script]
└── requirements.txt                    [Python dependencies]
```

---

## ✨ Summary

This repository demonstrates **how to efficiently optimize expensive, noisy black-box functions** using:
- **Surrogate Modeling**: Gaussian Processes learn function structure from few samples
- **Intelligent Sampling**: Bayesian Optimization guides exploration toward the optimum
- **Practical Results**: Achieves >20× speedup vs naive grid search (20 vs 400 queries)

Start by running the main script, then explore the analysis report and notebook for deeper insights!

