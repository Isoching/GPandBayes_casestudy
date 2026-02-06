"""
Visualization module
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns


def plot_convergence_curves(comparison_results, save_path=None):
    """
    Plot convergence curves comparison of different acquisition functions
    
    Args:
        comparison_results: Comparison results dictionary
        save_path: Save path
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = sns.color_palette("husl", len(comparison_results))
    
    for idx, (acq_name, result) in enumerate(comparison_results.items()):
        mean_curve = result['convergence_mean']
        std_curve = result['convergence_std']
        acq_fn_name = result['acq_function'].name()
        
        iterations = np.arange(len(mean_curve))
        
        # Left plot: Convergence curve
        axes[0].plot(iterations, mean_curve, label=acq_fn_name, 
                    color=colors[idx], linewidth=2)
        axes[0].fill_between(iterations, 
                            mean_curve - std_curve, 
                            mean_curve + std_curve,
                            alpha=0.2, color=colors[idx])
        
        # Right plot: Improvement
        improvement = mean_curve - mean_curve[0]
        axes[1].plot(iterations, improvement, label=acq_fn_name,
                    color=colors[idx], linewidth=2, marker='o', markersize=4)
    
    axes[0].set_xlabel('Iteration', fontsize=12)
    axes[0].set_ylabel('Best Value', fontsize=12)
    axes[0].set_title('BO Convergence Curves Comparison', fontsize=13, fontweight='bold')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Iteration', fontsize=12)
    axes[1].set_ylabel('Improvement', fontsize=12)
    axes[1].set_title('Improvement Relative to Initial Value', fontsize=13, fontweight='bold')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig


def plot_performance_comparison(comparison_results, save_path=None):
    """
    Plot performance metric comparison (box plot)
    
    Args:
        comparison_results: Comparison results dictionary
        save_path: Save path
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    acq_names = []
    best_y_values = []
    cv_values = []
    
    for acq_name, result in comparison_results.items():
        runner = result['runner']
        best_y_all = np.array([r['best_y'] for r in runner.results])
        
        acq_names.append(result['acq_function'].name())
        best_y_values.append(best_y_all)
        cv_values.append(result['statistics']['cv_best_y'])
    
    # Left plot: Best value box plot
    bp = axes[0].boxplot(best_y_values, labels=acq_names, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    axes[0].set_ylabel('Best Value', fontsize=12)
    axes[0].set_title('Best Value Distribution Comparison', fontsize=13, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Right plot: Stability (Coefficient of Variation) comparison
    colors = sns.color_palette("husl", len(acq_names))
    axes[1].bar(acq_names, cv_values, color=colors)
    axes[1].set_ylabel('Coefficient of Variation (CV)', fontsize=12)
    axes[1].set_title('Stability Comparison (Lower is Better)', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig


def plot_3d_optimization_result(best_x, best_y, X_history, y_history, 
                                 objective_fn, bounds, save_path=None):
    """
    Plot 3D optimization results
    
    Args:
        best_x: Best point
        best_y: Best value
        X_history: Sampling point history
        y_history: Function value history
        objective_fn: Objective function
        bounds: Search space boundaries
        save_path: Save path
    """
    fig = plt.figure(figsize=(15, 5))
    
    # First subplot: 3D scatter plot (first two dimensions)
    ax1 = fig.add_subplot(131, projection='3d')
    
    # Plot sampling points
    scatter = ax1.scatter(X_history[:, 0], X_history[:, 1], y_history,
                         c=y_history, cmap='viridis', s=50, alpha=0.6)
    
    # Highlight best point
    best_idx = np.argmax(y_history)
    ax1.scatter(X_history[best_idx, 0], X_history[best_idx, 1], y_history[best_idx],
               color='red', s=200, marker='*', edgecolors='black', linewidth=2,
               label='Best Point')
    
    ax1.set_xlabel('$x_1$', fontsize=11)
    ax1.set_ylabel('$x_2$', fontsize=11)
    ax1.set_zlabel('$f(x)$', fontsize=11)
    ax1.set_title('3D Sampling Points Distribution (x1-x2 Projection)', fontsize=12, fontweight='bold')
    ax1.legend()
    plt.colorbar(scatter, ax=ax1, label='f(x)')
    
    # Second subplot: Iteration history
    ax2 = fig.add_subplot(132)
    
    iterations = np.arange(len(y_history))
    ax2.plot(iterations, y_history, 'o-', color='steelblue', alpha=0.6, label='Sample Values')
    ax2.plot(iterations, np.maximum.accumulate(y_history), 'r-', linewidth=2, label='Best Value')
    ax2.scatter([best_idx], [y_history[best_idx]], color='red', s=100, marker='*', 
               edgecolors='black', linewidth=1.5, zorder=5)
    
    ax2.set_xlabel('Sample Index', fontsize=11)
    ax2.set_ylabel('Function Value', fontsize=11)
    ax2.set_title('Optimization Process', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Third subplot: Dimension distribution
    ax3 = fig.add_subplot(133)
    
    box_data = [X_history[:, i] for i in range(3)]
    bp = ax3.boxplot(box_data, labels=['$x_1$', '$x_2$', '$x_3$'], patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightcoral')
    
    # Mark best point coordinates
    for i in range(3):
        ax3.scatter([i+1], [best_x[i]], color='green', s=100, marker='D', 
                   edgecolors='black', linewidth=1.5, zorder=5)
    
    ax3.set_ylabel('Coordinate Value', fontsize=11)
    ax3.set_title('Sampling Points Distribution vs Best Point', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig


def plot_2d_slices(objective_fn, best_x, bounds, save_path=None):
    """
    Plot 2D slices of objective function (at best point)
    
    Args:
        objective_fn: Objective function
        best_x: Best point
        bounds: Search space boundaries
        save_path: Save path
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Three 2D slices
    pairs = [(0, 1), (0, 2), (1, 2)]
    
    for idx, (i, j) in enumerate(pairs):
        # Create grid
        x_range = np.linspace(bounds[i][0], bounds[i][1], 50)
        y_range = np.linspace(bounds[j][0], bounds[j][1], 50)
        X_grid, Y_grid = np.meshgrid(x_range, y_range)
        
        # Evaluate function
        Z = np.zeros_like(X_grid)
        for row in range(len(x_range)):
            for col in range(len(y_range)):
                point = best_x.copy()
                point[i] = X_grid[row, col]
                point[j] = Y_grid[row, col]
                Z[row, col] = objective_fn(point)
        
        # Plot contour
        contour = axes[idx].contourf(X_grid, Y_grid, Z, levels=20, cmap='RdYlGn')
        axes[idx].plot(best_x[i], best_x[j], 'r*', markersize=15, 
                      markeredgecolor='black', markeredgewidth=1)
        
        axes[idx].set_xlabel(f'$x_{i+1}$', fontsize=11)
        axes[idx].set_ylabel(f'$x_{j+1}$', fontsize=11)
        axes[idx].set_title(f'2D Slice: $x_{i+1}$ vs $x_{j+1}$', fontsize=12, fontweight='bold')
        
        plt.colorbar(contour, ax=axes[idx], label='f(x)')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig


def plot_statistical_summary(comparison_results, ground_truth_max=None, save_path=None):
    """
    Plot statistical summary
    
    Args:
        comparison_results: Comparison results dictionary
        ground_truth_max: True global maximum (if known)
        save_path: Save path
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    acq_names = []
    means = []
    stds = []
    cvs = []
    
    for acq_name, result in comparison_results.items():
        stats = result['statistics']
        acq_names.append(result['acq_function'].name())
        means.append(stats['best_y_mean'])
        stds.append(stats['best_y_std'])
        cvs.append(stats['cv_best_y'])
    
    # Top left: Mean ± Standard Deviation
    axes[0, 0].bar(range(len(acq_names)), means, yerr=stds, capsize=5,
                  color=sns.color_palette("husl", len(acq_names)), alpha=0.7)
    if ground_truth_max is not None:
        axes[0, 0].axhline(ground_truth_max, color='red', linestyle='--', 
                          linewidth=2, label='Ground Truth Max')
    axes[0, 0].set_ylabel('Best Value', fontsize=11)
    axes[0, 0].set_title('Mean Best Value ± Standard Deviation', fontsize=12, fontweight='bold')
    axes[0, 0].set_xticks(range(len(acq_names)))
    axes[0, 0].set_xticklabels(acq_names, rotation=45, ha='right')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    if ground_truth_max is not None:
        axes[0, 0].legend()
    
    # Top right: Stability Comparison
    colors = sns.color_palette("husl", len(acq_names))
    axes[0, 1].barh(acq_names, cvs, color=colors, alpha=0.7)
    axes[0, 1].set_xlabel('Coefficient of Variation', fontsize=11)
    axes[0, 1].set_title('Stability Comparison (Lower is Better)', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # Bottom left: Best value gain
    gains = np.array(means) - means[0]
    colors_gain = ['green' if g >= 0 else 'red' for g in gains]
    axes[1, 0].bar(range(len(acq_names)), gains, color=colors_gain, alpha=0.7)
    axes[1, 0].axhline(0, color='black', linestyle='-', linewidth=0.8)
    axes[1, 0].set_ylabel('Relative Gain', fontsize=11)
    axes[1, 0].set_title(f'Gain Relative to {acq_names[0]}', fontsize=12, fontweight='bold')
    axes[1, 0].set_xticks(range(len(acq_names)))
    axes[1, 0].set_xticklabels(acq_names, rotation=45, ha='right')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Bottom right: Performance ranking
    performance_score = np.array(means) * (1 - np.array(cvs))  # Combine effectiveness and stability
    rank = np.argsort(-performance_score) + 1
    colors_rank = plt.cm.RdYlGn(np.linspace(0, 1, len(acq_names))[::-1])
    axes[1, 1].barh(acq_names, rank[::-1], color=colors_rank, alpha=0.7)
    axes[1, 1].set_xlabel('Rank', fontsize=11)
    axes[1, 1].set_title('Overall Performance Ranking (Effectiveness × Stability)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlim([len(acq_names) + 0.5, 0.5])
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    
    return fig
