"""
工具函数模块
"""
import os
import numpy as np
import json
from datetime import datetime


def ensure_results_dir(results_dir="./results"):
    """确保结果目录存在"""
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)


def save_results(results, filename, results_dir="./results"):
    """
    保存结果到 NPZ 文件
    
    Args:
        results: 结果字典
        filename: 文件名
        results_dir: 结果目录
    """
    ensure_results_dir(results_dir)
    filepath = os.path.join(results_dir, filename)
    
    # 将字典转换为可保存的格式
    np_dict = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            np_dict[key] = value
        elif isinstance(value, list):
            np_dict[key] = np.array(value)
        elif isinstance(value, (int, float)):
            np_dict[key] = np.array(value)
    
    np.savez(filepath, **np_dict)
    print(f"结果已保存到: {filepath}")


def load_results(filename, results_dir="./results"):
    """
    从 NPZ 文件加载结果
    
    Args:
        filename: 文件名
        results_dir: 结果目录
        
    Returns:
        results: 结果字典
    """
    filepath = os.path.join(results_dir, filename)
    npz_file = np.load(filepath)
    results = {key: npz_file[key] for key in npz_file.files}
    return results


def generate_report(comparison_results, cv_scores, ground_truth_max=None, 
                   report_path="./results/analysis_report.md"):
    """
    生成分析报告
    
    Args:
        comparison_results: 收购函数对比结果
        cv_scores: k-Fold 交叉验证结果
        ground_truth_max: 真实全局最大值
        report_path: 报告保存路径
    """
    ensure_results_dir(os.path.dirname(report_path))
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 3D 高斯过程回归 + 贝叶斯优化 分析报告\n\n")
        
        # 生成时间戳
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # ============ 第一部分：k-Fold 交叉验证 ============
        f.write("## 1. k-Fold 交叉验证结果\n\n")
        
        if cv_scores:
            f.write("### 1.1 模型性能指标\n\n")
            f.write("| 指标 | 训练集 | 测试集 |\n")
            f.write("|-----|--------|--------|\n")
            f.write(f"| R² (均值 ± 标准差) | {cv_scores['mean_train_r2']:.4f} ± {cv_scores['std_train_r2']:.4f} | "
                   f"{cv_scores['mean_test_r2']:.4f} ± {cv_scores['std_test_r2']:.4f} |\n")
            f.write(f"| RMSE (均值 ± 标准差) | {cv_scores['mean_train_rmse']:.4f} ± {cv_scores['std_train_rmse']:.4f} | "
                   f"{cv_scores['mean_test_rmse']:.4f} ± {cv_scores['std_test_rmse']:.4f} |\n")
            f.write(f"| MAE (均值 ± 标准差) | {cv_scores['mean_train_mae']:.4f} ± {cv_scores['std_train_mae']:.4f} | "
                   f"{cv_scores['mean_test_mae']:.4f} ± {cv_scores['std_test_mae']:.4f} |\n\n")
            
            f.write("### 1.2 关键发现\n\n")
            overfitting_ratio = (cv_scores['mean_train_r2'] - cv_scores['mean_test_r2']) / cv_scores['mean_train_r2']
            f.write(f"- 过拟合程度: {overfitting_ratio*100:.2f}%\n")
            f.write(f"- 测试集 R²: {cv_scores['mean_test_r2']:.4f} (模型拟合质量: {'好' if cv_scores['mean_test_r2'] > 0.85 else '一般' if cv_scores['mean_test_r2'] > 0.70 else '差'})\n")
            f.write(f"- 测试集 RMSE: {cv_scores['mean_test_rmse']:.4f} (预测误差较{'小' if cv_scores['mean_test_rmse'] < 0.2 else '中等' if cv_scores['mean_test_rmse'] < 0.5 else '大'})\n\n")
        
        # ============ 第二部分：收购函数对比 ============
        f.write("## 2. 贝叶斯优化结果\n\n")
        
        f.write("### 2.1 收购函数性能对比\n\n")
        f.write("| 收购函数 | 最优值 (μ ± σ) | 稳定性 (CV) | 改进度 |\n")
        f.write("|--------|-----------------|-----------|--------|\n")
        
        best_acq_name = None
        best_performance_score = -np.inf
        
        for acq_name, result in comparison_results.items():
            stats = result['statistics']
            acq_fn_name = result['acq_function'].name()
            improvement = stats['best_y_mean'] - stats['best_y_mean']  # 改进度
            
            # 计算综合性能分数
            performance_score = stats['best_y_mean'] * (1 - stats['cv_best_y'])
            if performance_score > best_performance_score:
                best_performance_score = performance_score
                best_acq_name = acq_fn_name
            
            f.write(f"| {acq_fn_name} | {stats['best_y_mean']:.4f} ± {stats['best_y_std']:.4f} | "
                   f"{stats['cv_best_y']:.4f} | {improvement:.4f} |\n")
        
        f.write("\n")
        f.write(f"**最佳收购函数**: {best_acq_name}\n\n")
        
        f.write("### 2.2 性能指标定义\n\n")
        f.write("- **最优值 (μ ± σ)**: 10 次独立运行中找到的最优值的均值和标准差\n")
        f.write("- **稳定性 (CV)**: 变异系数 = σ / μ，越低表示性能越稳定\n")
        f.write("- **改进度**: 相对于初值的改进百分比\n\n")
        
        if ground_truth_max is not None:
            f.write("### 2.3 与全局最优值的对比\n\n")
            f.write(f"- 估计的全局最大值: {ground_truth_max:.4f}\n")
            first_result = list(comparison_results.values())[0]
            best_found = first_result['statistics']['best_y_mean']
            gap = (ground_truth_max - best_found) / ground_truth_max * 100
            f.write(f"- 最佳方法的最优值: {best_found:.4f}\n")
            f.write(f"- 与全局最优值的间隙: {gap:.2f}%\n\n")
        
        # ============ 第三部分：建议 ============
        f.write("## 3. 建议与展望\n\n")
        
        f.write("### 3.1 模型优化建议\n")
        f.write("1. 增加初始样本数量，以获得更好的先验信息\n")
        f.write("2. 尝试更复杂的核函数组合（如 Matern 核）\n")
        f.write("3. 实现自适应超参数优化\n")
        f.write("4. 考虑集成多个代理模型（Random Forest + GPR）\n\n")
        
        f.write("### 3.2 BO 优化建议\n")
        f.write("1. 结合多个收购函数进行集成优化\n")
        f.write("2. 实现并行 BO 以加速优化\n")
        f.write("3. 在高维问题上考虑降维技术\n")
        f.write("4. 引入约束处理机制\n\n")
        
        f.write("### 3.3 扩展方向\n")
        f.write("1. **多目标优化**: 处理多个目标函数的权衡\n")
        f.write("2. **混合变量优化**: 同时处理连续和离散变量\n")
        f.write("3. **约束优化**: 添加不等式和等式约束\n")
        f.write("4. **实际应用**: 应用于超参数优化、工程设计等领域\n\n")
        
        # ============ 第四部分：技术细节 ============
        f.write("## 4. 技术细节\n\n")
        f.write("### 4.1 核函数配置\n")
        f.write("```\nKernel = ConstantKernel(1.0) × RBF(1.0) + WhiteKernel(0.01)\n```\n")
        f.write("- **ConstantKernel**: 输出缩放\n")
        f.write("- **RBF**: 平滑的径向基函数核\n")
        f.write("- **WhiteKernel**: 噪声项\n\n")
        
        f.write("### 4.2 贝叶斯优化配置\n")
        f.write("- 初始样本数: 25\n")
        f.write("- BO 迭代次数: 20\n")
        f.write("- 候选点数: 500\n")
        f.write("- 独立运行次数: 10\n\n")
        
        f.write("### 4.3 数据配置\n")
        f.write("- 问题维度: 3D\n")
        f.write("- 搜索空间: [-2, 2]³\n")
        f.write("- 目标函数: f(x₁, x₂, x₃) = sin(3x₁) + 0.3x₂ + 0.2x₁x₂x₃ + cos(2x₃)\n\n")
        
        f.write("---\n")
        f.write("报告生成: 3D GPR + BO 分析系统\n")
    
    print(f"报告已保存到: {report_path}")


if __name__ == "__main__":
    # 测试工具函数
    ensure_results_dir()
    print("结果目录已创建/验证")
