"""
Multiple acquisition functions implementation
"""
import numpy as np
from scipy.stats import norm


class AcquisitionFunction:
    """Base class for acquisition functions"""
    
    def __call__(self, mu, sigma, f_max, **kwargs):
        raise NotImplementedError
    
    def name(self):
        raise NotImplementedError


class UCB(AcquisitionFunction):
    """
    Upper Confidence Bound
    ACQ(x) = μ(x) + κ * σ(x)
    """
    
    def __init__(self, kappa=2.0):
        self.kappa = kappa
    
    def __call__(self, mu, sigma, f_max, **kwargs):
        return mu + self.kappa * sigma
    
    def name(self):
        return f"UCB (κ={self.kappa})"


class EI(AcquisitionFunction):
    """
    Expected Improvement
    EI(x) = (μ(x) - f_max - ξ) * Φ(Z) + σ(x) * φ(Z)
    where Z = (μ(x) - f_max - ξ) / σ(x)
    """
    
    def __init__(self, xi=0.0):
        self.xi = xi
    
    def __call__(self, mu, sigma, f_max, **kwargs):
        # Avoid numerical issues when sigma = 0
        with np.errstate(divide='warn'):
            imp = mu - f_max - self.xi
            Z = imp / (sigma + 1e-9)
            
            # Expected improvement formula
            ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
            ei[sigma == 0.0] = 0.0
        
        return ei
    
    def name(self):
        return f"EI (ξ={self.xi})"


class PI(AcquisitionFunction):
    """
    Probability of Improvement
    PI(x) = Φ((μ(x) - f_max - ξ) / σ(x))
    """
    
    def __init__(self, xi=0.0):
        self.xi = xi
    
    def __call__(self, mu, sigma, f_max, **kwargs):
        with np.errstate(divide='warn'):
            imp = mu - f_max - self.xi
            Z = imp / (sigma + 1e-9)
            pi = norm.cdf(Z)
        
        return pi
    
    def name(self):
        return f"PI (ξ={self.xi})"


class ThompsonSampling(AcquisitionFunction):
    """
    Thompson Sampling
    Sample from posterior distribution and directly optimize sampled function values
    """
    
    def __init__(self, n_samples=100):
        self.n_samples = n_samples
    
    def __call__(self, mu, sigma, f_max, **kwargs):
        """
        Return average sampled value
        (In practice, typically need to sample separately for each candidate point)
        """
        # Generate samples
        samples = np.random.normal(mu, sigma, size=(self.n_samples, len(mu)))
        
        # Return maximum of samples (conservative estimate)
        # Or return mean value (more aggressive)
        return np.mean(samples, axis=0)
    
    def name(self):
        return f"Thompson Sampling (n={self.n_samples})"


class DynamicUCB(AcquisitionFunction):
    """
    Dynamic UCB: κ varies with iteration count
    κ(t) = 2 * sqrt(log(t))
    Early: more exploration, Later: more exploitation
    """
    
    def __call__(self, mu, sigma, f_max, iteration=0, **kwargs):
        # Adaptive kappa
        kappa = 2.0 * np.sqrt(np.log(max(iteration, 2)))
        return mu + kappa * sigma
    
    def name(self):
        return "Dynamic UCB"


# Create instances of all acquisition functions
ACQUISITION_FUNCTIONS = {
    'ucb_low': UCB(kappa=0.5),
    'ucb_medium': UCB(kappa=2.0),
    'ucb_high': UCB(kappa=5.0),
    'ei': EI(xi=0.0),
    'pi': PI(xi=0.0),
    'thompson': ThompsonSampling(n_samples=100),
    'dynamic_ucb': DynamicUCB(),
}


if __name__ == "__main__":
    # Test acquisition functions
    mu = np.array([1.0, 2.0, 1.5])
    sigma = np.array([0.5, 0.3, 0.8])
    f_max = 2.0
    
    print("Test acquisition functions:")
    print(f"μ = {mu}")
    print(f"σ = {sigma}")
    print(f"f_max = {f_max}\n")
    
    for name, acq_fn in ACQUISITION_FUNCTIONS.items():
        values = acq_fn(mu, sigma, f_max, iteration=5)
        print(f"{acq_fn.name()}: {values}")
