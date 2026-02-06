"""
Configuration file: All key parameter definitions
"""

# ============ Problem Configuration ============
PROBLEM_DIM = 3  # 3D optimization problem
X_BOUNDS = [(-2, 2), (-2, 2), (-2, 2)]  # Range for each dimension

# ============ Data Generation Configuration ============
TOTAL_SAMPLES = 150  # Total number of samples
TRAIN_RATIO = 0.6   # Training set ratio
TEST_RATIO = 0.4    # Test set ratio
NOISE_STD = 0.15    # Observation noise standard deviation

# ============ k-Fold Cross-Validation Configuration ============
K_FOLD = 5          # 5-fold cross-validation
RANDOM_SEED = 42    # Random seed (reproducibility)

# ============ Bayesian Optimization Configuration ============
BO_N_INITIAL = 25   # Initial number of samples
BO_N_ITER = 20      # BO iteration count
BO_N_CANDIDATES = 500  # Number of candidate points (select next sampling point from these)

# ============ Kernel Configuration ============
KERNEL_CONSTANT = 1.0      # ConstantKernel constant
KERNEL_LENGTH_SCALE = 1.0  # RBF length scale
KERNEL_NOISE = 0.01        # WhiteKernel noise

# ============ Acquisition Function Configuration ============
UCB_KAPPA = 2.0             # UCB parameter
EI_XI = 0.0                 # EI parameter
PI_XI = 0.0                 # PI parameter
THOMPSON_N_SAMPLES = 100    # Thompson Sampling number of samples

# ============ Multiple Run Configuration ============
N_RUNS = 10                 # Number of independent runs (for statistics)
CONFIDENCE_LEVEL = 0.95     # Confidence level

# ============ Visualization Configuration ============
DPI = 200           # Image resolution
FIGSIZE_3D = (12, 9)
FIGSIZE_2D = (14, 5)
ALPHA_SCATTER = 0.6
ALPHA_CI = 0.2

# ============ File Path Configuration ============
RESULTS_DIR = "./results"
NPZFILE = f"{RESULTS_DIR}/bo_3d_results.npz"
REPORT_FILE = f"{RESULTS_DIR}/analysis_report.md"
