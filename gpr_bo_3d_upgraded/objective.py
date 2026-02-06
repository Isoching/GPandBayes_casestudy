"""
3D objective function definition
"""
import numpy as np


def objective_function_3d(X):
    """
    3D objective function: multi-dimensional nonlinear function
    
    f(x1, x2, x3) = sin(3*x1) + 0.3*x2 + 0.2*x1*x2*x3 + cos(2*x3)
    
    Args:
        X: Input points of shape (n, 3) or (3,)
        
    Returns:
        y: Corresponding function values (single point returns scalar, multiple points return array)
    """
    # Ensure input is at least 2D
    if X.ndim == 1:
        X = X.reshape(1, -1)
    elif X.ndim != 2:
        X = np.atleast_2d(X)
    
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    
    # Multi-term combination objective function
    y = (np.sin(3 * x1) + 
         0.3 * x2 + 
         0.2 * x1 * x2 * x3 + 
         np.cos(2 * x3))
    
    # Return scalar for single point, array for multiple points
    if len(y) == 1:
        return float(y[0])
    else:
        return y


def generate_synthetic_data(n_samples=150, noise_std=0.15, seed=42):
    """
    Generate 3D synthetic data
    
    Args:
        n_samples: Number of samples
        noise_std: Noise standard deviation
        seed: Random seed
        
    Returns:
        X: (n_samples, 3) input matrix
        y_true: (n_samples,) true function values
        y_noisy: (n_samples,) noisy observations
    """
    np.random.seed(seed)
    
    # Uniform sampling in [-2, 2]³
    X = np.random.uniform(-2, 2, size=(n_samples, 3))
    
    # Compute true function values
    y_true = np.array([objective_function_3d(x) for x in X])
    
    # Add Gaussian noise
    noise = np.random.normal(0, noise_std, size=n_samples)
    y_noisy = y_true + noise
    
    return X, y_true, y_noisy


def get_ground_truth_maximum():
    """
    Find the global maximum of 3D problem via grid search (approximation)
    Used for evaluating BO optimization effectiveness
    """
    # Evaluate on dense grid
    x_grid = np.linspace(-2, 2, 30)
    y_grid = np.linspace(-2, 2, 30)
    z_grid = np.linspace(-2, 2, 30)
    
    max_val = -np.inf
    max_point = None
    
    for x in x_grid[::2]:  # Reduce computation
        for y in y_grid[::2]:
            for z in z_grid[::2]:
                point = np.array([x, y, z])
                val = objective_function_3d(point)  # Single point returns scalar
                if val > max_val:
                    max_val = val
                    max_point = np.array([x, y, z])
    
    return max_point, max_val


if __name__ == "__main__":
    # Test
    X, y_true, y_noisy = generate_synthetic_data(n_samples=10)
    print(f"Sample count: {len(X)}")
    print(f"True function value range: [{y_true.min():.3f}, {y_true.max():.3f}]")
    print(f"Noisy function value range: [{y_noisy.min():.3f}, {y_noisy.max():.3f}]")
    print(f"Noise standard deviation: {np.std(y_noisy - y_true):.3f}")
    
    max_point, max_val = get_ground_truth_maximum()
    print(f"\nEstimated global maximum location: {max_point}")
    print(f"Estimated global maximum: {max_val:.4f}")
