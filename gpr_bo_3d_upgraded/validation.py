"""
k-Fold cross-validation module
"""
import numpy as np
from sklearn.model_selection import KFold
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


class CrossValidator:
    """k-Fold cross-validation manager"""
    
    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    def validate(self, X, y, kernel=None, verbose=True):
        """
        Perform k-Fold cross-validation
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (n_samples,)
            kernel: scikit-learn kernel function
            verbose: Whether to print detailed info
            
        Returns:
            scores: Dictionary containing fold scores and statistics
        """
        if kernel is None:
            kernel = ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.01)
        
        # Store results for each fold
        train_scores = []
        test_scores = []
        train_rmse = []
        test_rmse = []
        train_mae = []
        test_mae = []
        
        fold_idx = 0
        for train_idx, test_idx in self.kfold.split(X):
            fold_idx += 1
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Train GPR
            gpr = GaussianProcessRegressor(
                kernel=kernel,
                alpha=0,  # Noise already in kernel
                normalize_y=True,
                n_restarts_optimizer=10,
                random_state=42
            )
            gpr.fit(X_train, y_train)
            
            # Predict
            y_train_pred = gpr.predict(X_train)
            y_test_pred = gpr.predict(X_test)
            
            # Calculate metrics
            train_r2 = r2_score(y_train, y_train_pred)
            test_r2 = r2_score(y_test, y_test_pred)
            train_rmse_val = np.sqrt(mean_squared_error(y_train, y_train_pred))
            test_rmse_val = np.sqrt(mean_squared_error(y_test, y_test_pred))
            train_mae_val = mean_absolute_error(y_train, y_train_pred)
            test_mae_val = mean_absolute_error(y_test, y_test_pred)
            
            train_scores.append(train_r2)
            test_scores.append(test_r2)
            train_rmse.append(train_rmse_val)
            test_rmse.append(test_rmse_val)
            train_mae.append(train_mae_val)
            test_mae.append(test_mae_val)
            
            if verbose:
                print(f"Fold {fold_idx}/{self.n_splits}:")
                print(f"  Train R²={train_r2:.4f}, Test R²={test_r2:.4f}")
                print(f"  Train RMSE={train_rmse_val:.4f}, Test RMSE={test_rmse_val:.4f}")
                print(f"  Train MAE={train_mae_val:.4f}, Test MAE={test_mae_val:.4f}")
        
        # Calculate statistics
        scores = {
            'train_r2': np.array(train_scores),
            'test_r2': np.array(test_scores),
            'train_rmse': np.array(train_rmse),
            'test_rmse': np.array(test_rmse),
            'train_mae': np.array(train_mae),
            'test_mae': np.array(test_mae),
            # Mean
            'mean_train_r2': np.mean(train_scores),
            'mean_test_r2': np.mean(test_scores),
            'mean_train_rmse': np.mean(train_rmse),
            'mean_test_rmse': np.mean(test_rmse),
            'mean_train_mae': np.mean(train_mae),
            'mean_test_mae': np.mean(test_mae),
            # Standard deviation
            'std_train_r2': np.std(train_scores),
            'std_test_r2': np.std(test_scores),
            'std_train_rmse': np.std(train_rmse),
            'std_test_rmse': np.std(test_rmse),
            'std_train_mae': np.std(train_mae),
            'std_test_mae': np.std(test_mae),
        }
        
        if verbose:
            print("\n" + "="*60)
            print("K-Fold Cross-Validation Summary:")
            print(f"Test R² = {scores['mean_test_r2']:.4f} ± {scores['std_test_r2']:.4f}")
            print(f"Test RMSE = {scores['mean_test_rmse']:.4f} ± {scores['std_test_rmse']:.4f}")
            print(f"Test MAE = {scores['mean_test_mae']:.4f} ± {scores['std_test_mae']:.4f}")
            print("="*60 + "\n")
        
        return scores


def plot_cv_results(scores, save_path=None):
    """
    Plot cross-validation results
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # R²
    axes[0].bar(['Train', 'Test'], 
                [scores['mean_train_r2'], scores['mean_test_r2']],
                yerr=[scores['std_train_r2'], scores['std_test_r2']],
                capsize=5, color=['skyblue', 'coral'])
    axes[0].set_ylabel('R² Score')
    axes[0].set_title('R² (higher is better)')
    axes[0].set_ylim([0, 1])
    
    # RMSE
    axes[1].bar(['Train', 'Test'],
                [scores['mean_train_rmse'], scores['mean_test_rmse']],
                yerr=[scores['std_train_rmse'], scores['std_test_rmse']],
                capsize=5, color=['skyblue', 'coral'])
    axes[1].set_ylabel('RMSE')
    axes[1].set_title('RMSE (lower is better)')
    
    # MAE
    axes[2].bar(['Train', 'Test'],
                [scores['mean_train_mae'], scores['mean_test_mae']],
                yerr=[scores['std_train_mae'], scores['std_test_mae']],
                capsize=5, color=['skyblue', 'coral'])
    axes[2].set_ylabel('MAE')
    axes[2].set_title('MAE (lower is better)')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig
