"""
快速启动脚本：快速演示 BO 的工作流程
（简化版，用于快速测试）
"""

import numpy as np
from objective import objective_function_3d
from model import BayesianOptimizer
from acquisition import ACQUISITION_FUNCTIONS
import matplotlib.pyplot as plt


def quick_demo():
    """快速演示"""
    
    print("\n" + "="*60)
    print("3D 贝叶斯优化 - 快速演示")
    print("="*60 + "\n")
    
    # 创建优化器
    print("[*] 初始化优化器...")
    optimizer = BayesianOptimizer(
        objective_fn=objective_function_3d,
        bounds=[(-2, 2), (-2, 2), (-2, 2)],
        acq_function=ACQUISITION_FUNCTIONS['ucb_medium'],
        n_initial=15,
        n_candidates=300,
        random_state=42
    )
    
    # 运行优化
    print("[*] 运行贝叶斯优化...")
    result = optimizer.optimize(n_iterations=10, verbose=True)
    
    # 结果
    print("\n" + "="*60)
    print("优化结果")
    print("="*60)
    print(f"最优点: {result['best_x']}")
    print(f"最优值: {result['best_y']:.4f}")
    print(f"采样总数: {len(result['history']['y'][-1])}")
    
    # 绘制收敛曲线
    print("\n[*] 绘制收敛曲线...")
    fig, ax = plt.subplots(figsize=(10, 5))
    
    y_history = result['history']['y'][-1]
    best_y_curve = np.maximum.accumulate(y_history)
    iterations = np.arange(len(y_history))
    
    ax.plot(iterations, y_history, 'o-', alpha=0.5, label='采样值')
    ax.plot(iterations, best_y_curve, 'r-', linewidth=2, label='最优值')
    ax.set_xlabel('采样序号')
    ax.set_ylabel('函数值')
    ax.set_title('3D BO 收敛曲线')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./results/quick_demo_convergence.png', dpi=150)
    print(f"  ✓ 图表已保存到: ./results/quick_demo_convergence.png\n")
    
    plt.close()
    
    print("✓ 快速演示完成!\n")


def compare_two_methods():
    """对比两种收购函数"""
    
    print("\n" + "="*60)
    print("对比两种收购函数")
    print("="*60 + "\n")
    
    acq_functions = {
        'UCB (κ=2)': ACQUISITION_FUNCTIONS['ucb_medium'],
        'EI': ACQUISITION_FUNCTIONS['ei']
    }
    
    results = {}
    
    for name, acq_fn in acq_functions.items():
        print(f"[*] 测试 {name}...")
        
        optimizer = BayesianOptimizer(
            objective_fn=objective_function_3d,
            bounds=[(-2, 2), (-2, 2), (-2, 2)],
            acq_function=acq_fn,
            n_initial=15,
            n_candidates=300,
            random_state=42
        )
        
        result = optimizer.optimize(n_iterations=10, verbose=False)
        results[name] = result
        
        print(f"  ✓ 最优值: {result['best_y']:.4f}\n")
    
    # 绘制对比
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for name, result in results.items():
        y_history = result['history']['y'][-1]
        best_y_curve = np.maximum.accumulate(y_history)
        iterations = np.arange(len(y_history))
        ax.plot(iterations, best_y_curve, '-o', label=name, linewidth=2)
    
    ax.set_xlabel('迭代次数')
    ax.set_ylabel('最优值')
    ax.set_title('收购函数对比')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./results/quick_acq_comparison.png', dpi=150)
    print(f"  ✓ 对比图表已保存到: ./results/quick_acq_comparison.png\n")
    
    plt.close()


if __name__ == "__main__":
    import os
    
    # 创建结果目录
    if not os.path.exists('./results'):
        os.makedirs('./results')
    
    # 运行演示
    quick_demo()
    compare_two_methods()
    
    print("✓ 所有演示完成!\n")
