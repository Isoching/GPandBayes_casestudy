"""
GPR + BO core module
"""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler


class BayesianOptimizer:
    """3D Bayesian Optimizer"""
    
    def __init__(self, objective_fn, bounds, kernel=None, acq_function=None, 
                 n_initial=25, n_candidates=500, random_state=42):
        """
        Initialize Bayesian Optimizer
        
        Args:
            objective_fn: Objective function (callable)
            bounds: Search space boundaries, list of tuples
            kernel: scikit-learn kernel function
            acq_function: Acquisition function (callable)
            n_initial: Number of initial samples
            n_candidates: Number of candidate points
            random_state: Random seed
        """
        self.objective_fn = objective_fn
        self.bounds = bounds
        self.n_dims = len(bounds)
        self.n_candidates = n_candidates
        self.random_state = random_state
        
        np.random.seed(random_state)
        
        if kernel is None:
            kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.01)
        self.kernel = kernel
        
        if acq_function is None:
            from acquisition import UCB
            acq_function = UCB(kappa=2.0)
        self.acq_function = acq_function
        
        # Initialize history records
        self.X_history = None
        self.y_history = None
        self.gpr = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
    
    def _sample_candidates(self, n_candidates=None):
        """Uniformly sample candidate points in search space"""
        if n_candidates is None:
            n_candidates = self.n_candidates
        
        candidates = np.zeros((n_candidates, self.n_dims))
        for i, (low, high) in enumerate(self.bounds):
            candidates[:, i] = np.random.uniform(low, high, n_candidates)
        
        return candidates
    
    def _initialize_with_lhs(self, n_initial=25):
        """
        Initialize using Latin Hypercube Sampling
        More uniformly cover search space
        """
        from scipy.stats import qmc
        
        sampler = qmc.LatinHypercube(d=self.n_dims, seed=self.random_state)
        samples = sampler.random(n_initial)
        
        # Scale to actual boundaries
        X_initial = np.zeros((n_initial, self.n_dims))
        for i, (low, high) in enumerate(self.bounds):
            X_initial[:, i] = low + samples[:, i] * (high - low)
        
        y_initial = np.array([self.objective_fn(x) for x in X_initial])
        
        self.X_history = X_initial
        self.y_history = y_initial
    
    def _select_next_point(self, iteration=0):
        """
        Use acquisition function to select next sampling point
        """
        # Evaluate acquisition function on candidate points
        candidates = self._sample_candidates()
        
        # Normalize input
        X_scaled = self.scaler_X.transform(candidates)
        
        # GPR prediction
        mu, sigma = self.gpr.predict(X_scaled, return_std=True)
        
        # Acquisition function scores
        acq_scores = self.acq_function(
            mu, sigma, self.y_history.max(), 
            iteration=iteration
        )
        
        # Select candidate point with highest score
        best_idx = np.argmax(acq_scores)
        next_point = candidates[best_idx]
        
        return next_point, acq_scores
    
    def optimize(self, n_iterations=20, verbose=True):
        """
        Execute Bayesian optimization
        
        Args:
            n_iterations: Number of BO iterations
            verbose: Whether to print progress
            
        Returns:
            best_x: Optimal point found
            best_y: Optimal value
            history: Optimization history
        """
        # Initialize
        self._initialize_with_lhs(n_initial=25)
        
        history = {
            'X': [self.X_history.copy()],
            'y': [self.y_history.copy()],
            'best_y': [np.max(self.y_history)],
            'acq_scores': []
        }
        
        if verbose:
            print(f"Initialization complete: {len(self.X_history)} samples")
            print(f"Initial maximum value: {self.y_history.max():.4f}")
            print("\nStarting BO iterations...\n")
        
        # BO iterations
        for iteration in range(n_iterations):
            # Train GPR
            X_scaled = self.scaler_X.fit_transform(self.X_history)
            y_scaled = self.scaler_y.fit_transform(self.y_history.reshape(-1, 1)).ravel()
            
            self.gpr = GaussianProcessRegressor(
                kernel=self.kernel,
                alpha=0,
                normalize_y=False,  # Already manually normalized
                n_restarts_optimizer=5,
                random_state=self.random_state
            )
            self.gpr.fit(X_scaled, y_scaled)
            
            # Select next point
            next_point, acq_scores = self._select_next_point(iteration=iteration)
            
            # Evaluate
            next_y = self.objective_fn(next_point)
            
            # Update history
            self.X_history = np.vstack([self.X_history, next_point])
            self.y_history = np.append(self.y_history, next_y)
            
            history['X'].append(self.X_history.copy())
            history['y'].append(self.y_history.copy())
            history['best_y'].append(np.max(self.y_history))
            history['acq_scores'].append(acq_scores)
            
            if verbose and (iteration + 1) % 5 == 0:
                print(f"Iteration {iteration + 1}/{n_iterations}: "
                      f"y={next_y:.4f}, best_y={self.y_history.max():.4f}")
        
        if verbose:
            print(f"\nBO complete!")
            print(f"Optimal point: {self.X_history[np.argmax(self.y_history)]}")
            print(f"Optimal value: {self.y_history.max():.4f}")
        
        return {
            'best_x': self.X_history[np.argmax(self.y_history)],
            'best_y': self.y_history.max(),
            'history': history
        }


if __name__ == "__main__":
    from objective import objective_function_3d
    from acquisition import UCB
    
    # Test
    bounds = [(-2, 2), (-2, 2), (-2, 2)]
    acq_fn = UCB(kappa=2.0)
    
    optimizer = BayesianOptimizer(
        objective_function_3d,
        bounds,
        acq_function=acq_fn,
        n_initial=25,
        n_candidates=500
    )
    
    result = optimizer.optimize(n_iterations=10, verbose=True)
    print(f"\nOptimal value: {result['best_y']:.4f}")
