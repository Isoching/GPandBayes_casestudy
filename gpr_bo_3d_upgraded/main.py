"""
Main run script: Complete 3D GPR + BO workflow
Includes:
  1. k-Fold cross-validation
  2. Multiple acquisition function comparison
  3. Multiple run experiments
  4. Detailed visualizations
"""

import numpy as np
import os
import sys
from datetime import datetime

# Import modules
from config import *
from objective import objective_function_3d, generate_synthetic_data, get_ground_truth_maximum
from model import BayesianOptimizer
from acquisition import ACQUISITION_FUNCTIONS
from experiments import ExperimentRunner, compare_acquisition_functions
from validation import CrossValidator, plot_cv_results
from visualization import (
    plot_convergence_curves, 
    plot_performance_comparison,
    plot_3d_optimization_result,
    plot_2d_slices,
    plot_statistical_summary
)
from utils import save_results, generate_report, ensure_results_dir


def main():
    """Main function: Execute complete optimization workflow"""
    
    print("\n" + "="*70)
    print("3D Gaussian Process Regression + Bayesian Optimization - Upgraded System")
    print("="*70 + "\n")
    
    # ========== Step 1: Create results directory ==========
    ensure_results_dir(RESULTS_DIR)
    print("[✓] Results directory created\n")
    
    # ========== Step 2: Generate data ==========
    print("[*] Generating synthetic data...")
    X, y_true, y_noisy = generate_synthetic_data(
        n_samples=TOTAL_SAMPLES,
        noise_std=NOISE_STD,
        seed=RANDOM_SEED
    )
    print(f"  ✓ Generated {len(X)} samples")
    print(f"  ✓ 真实函数值范围: [{y_true.min():.4f}, {y_true.max():.4f}]")
    print(f"  ✓ 观测值范围: [{y_noisy.min():.4f}, {y_noisy.max():.4f}]\n")
    
    # ========== 步骤 3：k-Fold 交叉验证 ==========
    print("[*] 执行 k-Fold 交叉验证...")
    validator = CrossValidator(n_splits=K_FOLD, random_state=RANDOM_SEED)
    cv_scores = validator.validate(X, y_noisy, verbose=True)
    
    # 保存 CV 结果图
    cv_fig = plot_cv_results(cv_scores, save_path=f"{RESULTS_DIR}/cv_results.png")
    print(f"  ✓ CV 结果图已保存到: {RESULTS_DIR}/cv_results.png\n")
    
    # ========== 步骤 4：估计全局最优值 ==========
    print("[*] 估计全局最优值...")
    ground_truth_x, ground_truth_max = get_ground_truth_maximum()
    print(f"  ✓ 估计全局最大值: {float(ground_truth_max):.4f}")
    print(f"  ✓ 最优点位置: [{float(ground_truth_x[0]):.2f}, {float(ground_truth_x[1]):.2f}, {float(ground_truth_x[2]):.2f}]\n")
    
    # ========== 步骤 5：收购函数对比 ==========
    print("[*] 比较不同的收购函数...")
    print("  这将运行多次优化实验，请耐心等待...\n")
    
    def optimizer_factory(random_state):
        return BayesianOptimizer(
            objective_fn=objective_function_3d,
            bounds=X_BOUNDS,
            n_initial=BO_N_INITIAL,
            n_candidates=BO_N_CANDIDATES,
            random_state=random_state
        )
    
    # 使用精选的收购函数
    selected_acq_functions = {
        'ucb_low': ACQUISITION_FUNCTIONS['ucb_low'],
        'ucb_medium': ACQUISITION_FUNCTIONS['ucb_medium'],
        'ucb_high': ACQUISITION_FUNCTIONS['ucb_high'],
        'ei': ACQUISITION_FUNCTIONS['ei'],
        'pi': ACQUISITION_FUNCTIONS['pi'],
        'thompson': ACQUISITION_FUNCTIONS['thompson'],
    }
    
    comparison_results = compare_acquisition_functions(
        objective_fn=objective_function_3d,
        bounds=X_BOUNDS,
        acquisition_functions=selected_acq_functions,
        n_runs_per_acq=N_RUNS,
        n_iterations=BO_N_ITER
    )
    
    print(f"  ✓ 完成了 {len(selected_acq_functions) * N_RUNS} 次优化实验\n")
    
    # ========== 步骤 6：生成可视化 ==========
    print("[*] 生成可视化结果...")
    
    # 收敛曲线对比
    fig1 = plot_convergence_curves(comparison_results, 
                                   save_path=f"{RESULTS_DIR}/convergence_curves.png")
    print(f"  ✓ 收敛曲线已保存到: {RESULTS_DIR}/convergence_curves.png")
    
    # 性能指标对比
    fig2 = plot_performance_comparison(comparison_results,
                                       save_path=f"{RESULTS_DIR}/performance_comparison.png")
    print(f"  ✓ 性能对比已保存到: {RESULTS_DIR}/performance_comparison.png")
    
    # 统计总结
    fig3 = plot_statistical_summary(comparison_results, 
                                    ground_truth_max=ground_truth_max,
                                    save_path=f"{RESULTS_DIR}/statistical_summary.png")
    print(f"  ✓ 统计总结已保存到: {RESULTS_DIR}/statistical_summary.png")
    
    # 3D 优化结果（使用最好的方法）
    best_acq_name = max(comparison_results.items(), 
                       key=lambda x: x[1]['statistics']['best_y_mean'])[0]
    best_result = comparison_results[best_acq_name]['runner'].results[-1]
    
    fig4 = plot_3d_optimization_result(
        best_result['best_x'],
        best_result['best_y'],
        best_result['history']['X'][-1],
        best_result['history']['y'][-1],
        objective_function_3d,
        X_BOUNDS,
        save_path=f"{RESULTS_DIR}/3d_optimization_result.png"
    )
    print(f"  ✓ 3D 优化结果已保存到: {RESULTS_DIR}/3d_optimization_result.png")
    
    # 2D 切片图
    fig5 = plot_2d_slices(
        objective_function_3d,
        best_result['best_x'],
        X_BOUNDS,
        save_path=f"{RESULTS_DIR}/2d_slices.png"
    )
    print(f"  ✓ 2D 切片图已保存到: {RESULTS_DIR}/2d_slices.png\n")
    
    # ========== 步骤 7：生成分析报告 ==========
    print("[*] 生成分析报告...")
    generate_report(comparison_results, cv_scores, 
                   ground_truth_max=ground_truth_max,
                   report_path=f"{RESULTS_DIR}/analysis_report.md")
    print(f"  ✓ 分析报告已保存到: {RESULTS_DIR}/analysis_report.md\n")
    
    # ========== 步骤 8：总结结果 ==========
    print("\n" + "="*70)
    print("优化结果总结")
    print("="*70 + "\n")
    
    for acq_name, result in comparison_results.items():
        stats = result['statistics']
        print(f"{result['acq_function'].name()}:")
        print(f"  最优值: {stats['best_y_mean']:.4f} ± {stats['best_y_std']:.4f}")
        print(f"  稳定性: {stats['cv_best_y']:.4f}")
        print(f"  改进度: {stats['mean_improvement']:.4f}")
        print()
    
    print("="*70)
    print(f"✓ 所有结果已保存到: {RESULTS_DIR}/")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
        print("\n✓ 程序执行成功!\n")
    except Exception as e:
        print(f"\n✗ 出现错误: {str(e)}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)
