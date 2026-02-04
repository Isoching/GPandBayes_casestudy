# -*- coding: utf-8 -*-  # Declare UTF-8 encoding for Chinese comments.
# A minimal, easy-to-understand example of Gaussian Process Regression (GPR) + Bayesian Optimisation (BO).  # Script purpose.
# This single-file script generates synthetic data, trains a GPR surrogate, runs BO iterations, and plots results.  # High-level overview.
# GPRBAYES version = 1.0.0  # by Yuanjing Zhao.

import numpy as np  # Import NumPy for numerical arrays and vectorised operations.
import matplotlib.pyplot as plt  # Import Matplotlib for plotting (no seaborn, as requested).
from sklearn.gaussian_process import GaussianProcessRegressor  # Import GPR model from scikit-learn.
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel  # Import kernels to build a flexible GP prior.
from sklearn.metrics import r2_score, mean_squared_error  # Import metrics for accuracy reporting.

# ----------------------------- #
# 1) Reproducibility and helpers #
# ----------------------------- #

rng = np.random.default_rng(42)  # Create a random number generator with a fixed seed for reproducibility.

def true_function(x: np.ndarray) -> np.ndarray:  # Define the ground-truth function we want to learn.
    """Ground-truth 1D function. Input x is shape (n, 1) or (n,). Output is shape (n,)."""  # Docstring describing I/O.
    x = np.asarray(x).reshape(-1)  # Ensure x is a flat 1D array.
    return np.sin(3.0 * x) + 0.3 * x  # Return a smooth nonlinear function with a mild linear trend.

def add_noise(y: np.ndarray, sigma: float) -> np.ndarray:  # Define a helper to add Gaussian noise to outputs.
    """Add i.i.d. Gaussian noise with standard deviation sigma."""  # Docstring.
    return y + rng.normal(loc=0.0, scale=sigma, size=y.shape)  # Add noise elementwise.

def standardise(x: np.ndarray, mean: float, std: float) -> np.ndarray:  # Define standardisation for numerical stability.
    """Standardise x using provided mean and std."""  # Docstring.
    return (x - mean) / std  # Apply z-score transform.

# ---------------------------------------- #
# 2) Create synthetic regression dataset    #
# ---------------------------------------- #

bounds = (-2.0, 2.0)  # Define the 1D input domain [low, high].
noise_sigma = 0.15  # Define observation noise standard deviation.

n_total = 80  # Define total number of observed data points.
X_all = rng.uniform(bounds[0], bounds[1], size=(n_total, 1))  # Sample inputs uniformly from the domain.
y_clean_all = true_function(X_all)  # Evaluate the noise-free function.
y_obs_all = add_noise(y_clean_all, noise_sigma)  # Add measurement noise to form observed labels.

idx = rng.permutation(n_total)  # Randomly permute indices for a train/test split.
n_train = 25  # Define the number of training points (small on purpose to show GP benefits).
train_idx = idx[:n_train]  # Take the first part as training indices.
test_idx = idx[n_train:]  # Take the remainder as test indices.

X_train = X_all[train_idx]  # Extract training inputs.
y_train = y_obs_all[train_idx]  # Extract training outputs.
X_test = X_all[test_idx]  # Extract test inputs.
y_test = y_obs_all[test_idx]  # Extract test outputs.

# ---------------------------------------------------- #
# 3) Define and train a Gaussian Process Regression model #
# ---------------------------------------------------- #

# Define a kernel: constant * RBF + white noise.  # Kernel choice comment.
# ConstantKernel handles output scale.  # Kernel component explanation.
# RBF captures smoothness in the underlying function.  # Kernel component explanation.
# WhiteKernel models observation noise.  # Kernel component explanation.
kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e0))  # Build kernel with bounds.

gpr = GaussianProcessRegressor(  # Instantiate a GPR model.
    kernel=kernel,  # Use the kernel defined above.
    alpha=0.0,  # No extra nugget since WhiteKernel handles noise explicitly.
    normalize_y=True,  # Normalise y internally to improve conditioning.
    n_restarts_optimizer=5,  # Use a few restarts to reduce local optimum risk.
    random_state=42  # Fix random state for reproducible hyperparameter optimisation.
)  # End model initialisation.

gpr.fit(X_train, y_train)  # Fit the GPR model to training data by maximising log-marginal likelihood.

# -------------------------------------------------------- #
# 4) Evaluate accuracy and produce prediction on a grid     #
# -------------------------------------------------------- #

y_test_pred, y_test_std = gpr.predict(X_test, return_std=True)  # Predict on test inputs and get predictive uncertainty.
r2 = r2_score(y_test, y_test_pred)  # Compute R2 on test set.
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))  # Compute RMSE on test set.

x_grid = np.linspace(bounds[0], bounds[1], 400).reshape(-1, 1)  # Create a dense grid for plotting the fitted function.
y_grid_mean, y_grid_std = gpr.predict(x_grid, return_std=True)  # Predict mean and std on the grid.
y_grid_true = true_function(x_grid)  # Compute true function on the same grid for reference.

# -------------------------------------------------------- #
# 5) "Training process" curves: learning curve over N       #
# -------------------------------------------------------- #

# We approximate "training process" by training the GP with increasing training set sizes.  # Explain approach.
train_sizes = np.arange(5, n_train + 1, 2)  # Use increasing subset sizes (odd counts) for a learning curve.
r2_curve = []  # Prepare list to store R2 values across subset sizes.
rmse_curve = []  # Prepare list to store RMSE values across subset sizes.

for m in train_sizes:  # Loop over training set sizes.
    sub_idx = train_idx[:m]  # Take the first m training indices from the original split.
    X_sub = X_all[sub_idx]  # Build subset training inputs.
    y_sub = y_obs_all[sub_idx]  # Build subset training outputs.
    gpr_m = GaussianProcessRegressor(  # Instantiate a new GP for this subset size.
        kernel=kernel,  # Reuse the same kernel form.
        alpha=0.0,  # Keep settings consistent.
        normalize_y=True,  # Keep settings consistent.
        n_restarts_optimizer=2,  # Use fewer restarts to keep this curve fast.
        random_state=42  # Keep deterministic behaviour.
    )  # End subset model.
    gpr_m.fit(X_sub, y_sub)  # Fit the subset model.
    y_pred_m = gpr_m.predict(X_test)  # Predict on the fixed test set.
    r2_curve.append(r2_score(y_test, y_pred_m))  # Append test R2 for this subset size.
    rmse_curve.append(np.sqrt(mean_squared_error(y_test, y_pred_m)))  # Append test RMSE for this subset size.

r2_curve = np.asarray(r2_curve)  # Convert list to NumPy array for plotting.
rmse_curve = np.asarray(rmse_curve)  # Convert list to NumPy array for plotting.

# -------------------------------------------------------- #
# 6) Bayesian Optimisation (BO) using the GP surrogate       #
# -------------------------------------------------------- #

# Objective: maximise the true_function (unknown to BO).  # Define BO goal.
# We start from a few initial points, fit GP, then choose next point using UCB.  # Outline BO strategy.

n_init = 5  # Define the number of initial random evaluations.
n_bo_iters = 15  # Define how many BO iterations to run after initial points.
kappa = 2.0  # Define exploration-exploitation parameter for UCB.

X_bo = rng.uniform(bounds[0], bounds[1], size=(n_init, 1))  # Draw initial BO points uniformly.
y_bo = add_noise(true_function(X_bo), noise_sigma)  # Evaluate noisy objective at those points.

best_y_history = []  # Prepare list to store best observed value so far.
selected_x_history = []  # Prepare list to store chosen x values over iterations.

for t in range(n_bo_iters):  # Iterate BO steps.
    gpr_bo = GaussianProcessRegressor(  # Instantiate a fresh GP for BO at each iteration.
        kernel=kernel,  # Use the same kernel form.
        alpha=0.0,  # Keep noise inside WhiteKernel.
        normalize_y=True,  # Normalise outputs for stability.
        n_restarts_optimizer=3,  # A few restarts for robustness.
        random_state=42  # Deterministic.
    )  # End BO GP initialisation.
    gpr_bo.fit(X_bo, y_bo)  # Fit surrogate to current BO data.

    mu, std = gpr_bo.predict(x_grid, return_std=True)  # Predict mean and uncertainty on the candidate grid.
    ucb = mu + kappa * std  # Compute Upper Confidence Bound acquisition scores.

    next_idx = int(np.argmax(ucb))  # Select the index that maximises UCB.
    x_next = x_grid[next_idx].reshape(1, 1)  # Convert chosen grid point to shape (1, 1).
    y_next = add_noise(true_function(x_next), noise_sigma)  # Query the expensive function (simulated) with noise.

    X_bo = np.vstack([X_bo, x_next])  # Append new x to the BO dataset.
    y_bo = np.concatenate([y_bo, y_next.reshape(-1)])  # Append new y to the BO dataset.

    best_y_history.append(np.max(y_bo))  # Record best observed y so far.
    selected_x_history.append(float(x_next[0, 0]))  # Record selected x value for inspection.

best_y_history = np.asarray(best_y_history)  # Convert best-y history to NumPy array.
selected_x_history = np.asarray(selected_x_history)  # Convert selected-x history to NumPy array.

# Fit a final BO GP for plotting its posterior and acquisition.  # Comment.
gpr_bo_final = GaussianProcessRegressor(  # Instantiate final surrogate.
    kernel=kernel,  # Use same kernel.
    alpha=0.0,  # Consistent settings.
    normalize_y=True,  # Consistent settings.
    n_restarts_optimizer=5,  # Slightly more restarts for final fit quality.
    random_state=42  # Deterministic.
)  # End final surrogate definition.
gpr_bo_final.fit(X_bo, y_bo)  # Fit final surrogate.
mu_final, std_final = gpr_bo_final.predict(x_grid, return_std=True)  # Compute final posterior mean and std on grid.
ucb_final = mu_final + kappa * std_final  # Compute final acquisition curve.

# -------------------------------------------------------- #
# 7) Plot 1: Training process curve (R2 vs training size)    #
# -------------------------------------------------------- #

plt.figure()  # Create a new figure.
plt.plot(train_sizes, r2_curve, marker="o")  # Plot R2 as training size increases.
plt.xlabel("Training set size (number of points)")  # Label x-axis.
plt.ylabel("Test R²")  # Label y-axis.
plt.title("Learning curve: GPR test R² vs training set size")  # Add a descriptive title.
plt.grid(True)  # Add a grid for readability.
plt.savefig("fig1_learning_r2.png", dpi=200)

# -------------------------------------------------------- #
# 8) Plot 2: Error curve (RMSE vs training size)             #
# -------------------------------------------------------- #

plt.figure()  # Create another figure.
plt.plot(train_sizes, rmse_curve, marker="o")  # Plot RMSE as training size increases.
plt.xlabel("Training set size (number of points)")  # Label x-axis.
plt.ylabel("Test RMSE")  # Label y-axis.
plt.title("Error curve: GPR test RMSE vs training set size")  # Add title.
plt.grid(True)  # Add grid.
plt.savefig("fig2_rmse.png", dpi=200)

# -------------------------------------------------------- #
# 9) Plot 3: Fitted function (true vs GP mean with CI)       #
# -------------------------------------------------------- #

plt.figure()  # Create a new figure for function fit.
plt.plot(x_grid, y_grid_true, linewidth=2)  # Plot the true function on the grid.
plt.plot(x_grid, y_grid_mean, linewidth=2)  # Plot GP predictive mean on the grid.
plt.scatter(X_train, y_train, marker="o")  # Plot training observations as points.
plt.scatter(X_test, y_test, marker="x")  # Plot test observations as cross markers.
plt.fill_between(  # Shade the 95% confidence interval for GP predictions.
    x_grid.reshape(-1),  # Provide x as 1D array.
    (y_grid_mean - 1.96 * y_grid_std).reshape(-1),  # Lower bound of 95% interval.
    (y_grid_mean + 1.96 * y_grid_std).reshape(-1),  # Upper bound of 95% interval.
    alpha=0.2  # Set transparency for the shaded region.
)  # End fill.
plt.xlabel("x")  # Label x-axis.
plt.ylabel("y")  # Label y-axis.
plt.title("GPR fit: true function, observations, predictive mean, and 95% interval")  # Title.
plt.grid(True)  # Add grid.
plt.legend(["True function", "GPR mean", "Train data", "Test data", "95% interval"])  # Add legend.
plt.savefig("fig3_gpr_fit.png", dpi=200)

# -------------------------------------------------------- #
# 10) Plot 4: Bayesian optimisation progress (best y so far)  #
# -------------------------------------------------------- #

plt.figure()  # Create a figure for BO progress.
plt.plot(np.arange(1, n_bo_iters + 1), best_y_history, marker="o")  # Plot best observed value per iteration.
plt.xlabel("BO iteration")  # Label x-axis.
plt.ylabel("Best observed objective value")  # Label y-axis.
plt.title("Bayesian optimisation progress: best value vs iteration")  # Title.
plt.grid(True)  # Add grid.
plt.savefig("fig4_bo_progress.png", dpi=200)

# -------------------------------------------------------- #
# 11) Plot 5: Final BO surrogate and acquisition              #
# -------------------------------------------------------- #

plt.figure()  # Create a figure for final BO surrogate.
plt.plot(x_grid, true_function(x_grid), linewidth=2)  # Plot the true objective for reference.
plt.plot(x_grid, mu_final, linewidth=2)  # Plot posterior mean from final BO surrogate.
plt.fill_between(  # Shade the 95% posterior interval.
    x_grid.reshape(-1),  # X values.
    (mu_final - 1.96 * std_final).reshape(-1),  # Lower band.
    (mu_final + 1.96 * std_final).reshape(-1),  # Upper band.
    alpha=0.2  # Transparency.
)  # End shading.
plt.scatter(X_bo, y_bo, marker="o")  # Plot all BO samples.
plt.xlabel("x")  # Label x-axis.
plt.ylabel("Objective y")  # Label y-axis.
plt.title("Final BO surrogate: true objective, posterior mean, and samples")  # Title.
plt.grid(True)  # Add grid.
plt.legend(["True objective", "Posterior mean", "95% interval", "BO samples"])  # Add legend.
plt.savefig("fig5_bo_surrogate.png", dpi=200)

plt.figure()  # Create a separate figure for acquisition function.
plt.plot(x_grid, ucb_final, linewidth=2)  # Plot the UCB acquisition across the domain.
plt.xlabel("x")  # Label x-axis.
plt.ylabel("UCB acquisition value")  # Label y-axis.
plt.title("Final acquisition function (UCB)")  # Title.
plt.grid(True)  # Add grid.
plt.savefig("fig6_ucb.png", dpi=200)

# -------------------------------------------------------- #
# 12) Print final accuracy report                             #
# -------------------------------------------------------- #

print("GPR test accuracy report")  # Print header line.
print(f"Test R²  = {r2:.4f}")  # Print R2 metric.
print(f"Test RMSE = {rmse:.4f}")  # Print RMSE metric.
print("")  # Print a blank line for readability.
print("Bayesian optimisation summary")  # Print BO summary header.
print(f"Initial points: {n_init}")  # Print number of initial points.
print(f"BO iterations: {n_bo_iters}")  # Print BO iterations.
print(f"Best observed y after BO: {np.max(y_bo):.4f}")  # Print best observed objective value.
print(f"x at best observed y: {float(X_bo[np.argmax(y_bo)][0]):.4f}")  # Print the x value achieving best observed y.

# -------------------------------------------------------- #
# 13) Show all figures                                        #
# -------------------------------------------------------- #

# Save numeric results for analysis
np.savez(
    "gpr_bo_results.npz",
    train_sizes=train_sizes,
    r2_curve=r2_curve,
    rmse_curve=rmse_curve,
    x_grid=x_grid,
    y_grid_true=y_grid_true,
    y_grid_mean=y_grid_mean,
    y_grid_std=y_grid_std,
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    best_y_history=best_y_history,
    selected_x_history=selected_x_history,
    mu_final=mu_final,
    std_final=std_final,
    ucb_final=ucb_final,
    X_bo=X_bo,
    y_bo=y_bo,
)

plt.show()  # Render all plots to the screen.
