"""
多重运行实验和统计分析
"""
import numpy as np
import pandas as pd
from datetime import datetime


class ExperimentRunner:
    """多重运行实验管理器"""
    
    def __init__(self, optimizer_factory, n_runs=10, random_seeds=None):
        """
        初始化实验运行器
        
        Args:
            optimizer_factory: 返回新优化器的可调用对象
            n_runs: 运行次数
            random_seeds: 随机种子列表（如果为None，自动生成）
        """
        self.optimizer_factory = optimizer_factory
        self.n_runs = n_runs
        self.random_seeds = random_seeds or list(range(42, 42 + n_runs))
        self.results = []
    
    def run_experiments(self, n_iterations=20, verbose=True):
        """
        执行多重运行实验
        
        Args:
            n_iterations: 每次运行的 BO 迭代次数
            verbose: 是否打印进度
            
        Returns:
            results_df: pandas DataFrame，包含所有运行的结果
        """
        for run_idx in range(self.n_runs):
            if verbose:
                print(f"\n{'='*60}")
                print(f"运行 {run_idx + 1}/{self.n_runs}")
                print(f"{'='*60}")
            
            # 创建优化器
            optimizer = self.optimizer_factory(
                random_state=self.random_seeds[run_idx]
            )
            
            # 优化
            result = optimizer.optimize(n_iterations=n_iterations, verbose=False)
            
            # 保存结果
            run_result = {
                'run_id': run_idx + 1,
                'random_seed': self.random_seeds[run_idx],
                'best_y': result['best_y'],
                'best_x': result['best_x'],
                'final_y': result['history']['y'][-1][-1],  # 最后一次迭代的值
                'n_samples': len(result['history']['y'][-1]),
                'history': result['history']
            }
            
            # 计算学习曲线
            best_y_curve = np.array(result['history']['best_y'])
            run_result['best_y_curve'] = best_y_curve
            run_result['improvement'] = best_y_curve - best_y_curve[0]
            
            self.results.append(run_result)
            
            if verbose:
                print(f"最优值: {result['best_y']:.4f}")
                print(f"样本总数: {len(result['history']['y'][-1])}")
        
        return self._compile_results()
    
    def _compile_results(self):
        """编译所有运行的结果"""
        if not self.results:
            return None
        
        # 创建基本结果 DataFrame
        df_data = {
            'Run ID': [r['run_id'] for r in self.results],
            'Random Seed': [r['random_seed'] for r in self.results],
            'Best Y': [r['best_y'] for r in self.results],
            'Final Y': [r['final_y'] for r in self.results],
            'Total Samples': [r['n_samples'] for r in self.results],
        }
        
        df = pd.DataFrame(df_data)
        return df
    
    def get_statistics(self, confidence_level=0.95):
        """
        计算统计量
        
        Args:
            confidence_level: 置信水平（默认95%）
            
        Returns:
            stats: 字典，包含各种统计量
        """
        if not self.results:
            return None
        
        best_y_values = np.array([r['best_y'] for r in self.results])
        final_y_values = np.array([r['final_y'] for r in self.results])
        
        # 置信区间
        alpha = 1 - confidence_level
        z_score = 1.96  # 95% 置信度
        
        stats = {
            # 最优值统计
            'best_y_mean': np.mean(best_y_values),
            'best_y_std': np.std(best_y_values),
            'best_y_min': np.min(best_y_values),
            'best_y_max': np.max(best_y_values),
            'best_y_ci_lower': np.mean(best_y_values) - z_score * np.std(best_y_values) / np.sqrt(len(best_y_values)),
            'best_y_ci_upper': np.mean(best_y_values) + z_score * np.std(best_y_values) / np.sqrt(len(best_y_values)),
            
            # 最终值统计
            'final_y_mean': np.mean(final_y_values),
            'final_y_std': np.std(final_y_values),
            
            # 改进度
            'mean_improvement': np.mean([r['improvement'][-1] for r in self.results]),
            'std_improvement': np.std([r['improvement'][-1] for r in self.results]),
            
            # 稳定性（系数变异）
            'cv_best_y': np.std(best_y_values) / np.mean(best_y_values),
        }
        
        return stats
    
    def get_convergence_curve(self):
        """
        获取平均收敛曲线
        
        Returns:
            mean_curve: 平均最优值曲线
            std_curve: 标准差曲线
        """
        if not self.results:
            return None, None
        
        # 所有曲线应该长度相同
        curves = np.array([r['best_y_curve'] for r in self.results])
        
        mean_curve = np.mean(curves, axis=0)
        std_curve = np.std(curves, axis=0)
        
        return mean_curve, std_curve


def compare_acquisition_functions(objective_fn, bounds, acquisition_functions,
                                  n_runs_per_acq=5, n_iterations=20):
    """
    比较不同的收购函数性能
    
    Args:
        objective_fn: 目标函数
        bounds: 搜索空间边界
        acquisition_functions: 收购函数字典 {name: acq_fn}
        n_runs_per_acq: 每个收购函数的运行次数
        n_iterations: 每次运行的迭代数
        
    Returns:
        comparison_results: 字典，包含各收购函数的性能指标
    """
    from model import BayesianOptimizer
    
    comparison_results = {}
    
    for acq_name, acq_fn in acquisition_functions.items():
        print(f"\n{'='*60}")
        print(f"评估收购函数: {acq_fn.name()}")
        print(f"{'='*60}")
        
        def optimizer_factory(random_state):
            return BayesianOptimizer(
                objective_fn=objective_fn,
                bounds=bounds,
                acq_function=acq_fn,
                n_initial=25,
                n_candidates=500,
                random_state=random_state
            )
        
        runner = ExperimentRunner(
            optimizer_factory=optimizer_factory,
            n_runs=n_runs_per_acq,
            random_seeds=list(range(42, 42 + n_runs_per_acq))
        )
        
        results_df = runner.run_experiments(n_iterations=n_iterations, verbose=False)
        stats = runner.get_statistics()
        mean_curve, std_curve = runner.get_convergence_curve()
        
        comparison_results[acq_name] = {
            'acq_function': acq_fn,
            'results_df': results_df,
            'statistics': stats,
            'convergence_mean': mean_curve,
            'convergence_std': std_curve,
            'runner': runner
        }
        
        print(f"最优值: {stats['best_y_mean']:.4f} ± {stats['best_y_std']:.4f}")
        print(f"稳定性 (CV): {stats['cv_best_y']:.4f}")
    
    return comparison_results


if __name__ == "__main__":
    from objective import objective_function_3d
    from acquisition import ACQUISITION_FUNCTIONS
    from model import BayesianOptimizer
    
    # 测试单个优化器的多重运行
    def optimizer_factory(random_state):
        return BayesianOptimizer(
            objective_function_3d,
            [(-2, 2), (-2, 2), (-2, 2)],
            acq_function=ACQUISITION_FUNCTIONS['ucb_medium'],
            random_state=random_state
        )
    
    runner = ExperimentRunner(optimizer_factory, n_runs=3)
    results_df = runner.run_experiments(n_iterations=5, verbose=True)
    print("\n结果 DataFrame:")
    print(results_df)
    
    stats = runner.get_statistics()
    print("\n统计量:")
    for key, value in stats.items():
        print(f"  {key}: {value:.4f}")
