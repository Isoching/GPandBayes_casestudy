"""
测试脚本：验证所有模块是否正常工作
"""

import sys
import numpy as np


def test_imports():
    """测试模块导入"""
    print("\n[TEST 1] 测试模块导入...")
    try:
        from config import PROBLEM_DIM, X_BOUNDS, K_FOLD
        from objective import objective_function_3d, generate_synthetic_data
        from acquisition import ACQUISITION_FUNCTIONS
        from model import BayesianOptimizer
        from validation import CrossValidator
        from experiments import ExperimentRunner
        from visualization import plot_convergence_curves
        from utils import ensure_results_dir
        
        print("  ✓ 所有模块导入成功")
        return True
    except Exception as e:
        print(f"  ✗ 导入失败: {e}")
        return False


def test_objective():
    """测试目标函数"""
    print("\n[TEST 2] 测试目标函数...")
    try:
        from objective import objective_function_3d, generate_synthetic_data, get_ground_truth_maximum
        
        # 测试单点评估
        x = np.array([0.5, -1.0, 0.3])
        y = objective_function_3d(x)
        assert isinstance(y, (float, np.floating, int, np.integer)), f"输出类型错误: {type(y)}"
        
        # 测试批量评估
        X = np.random.uniform(-2, 2, (10, 3))
        Y = objective_function_3d(X)
        assert len(Y) == 10, "批量评估失败"
        
        # 测试数据生成
        X, y_true, y_noisy = generate_synthetic_data(n_samples=50, noise_std=0.15)
        assert len(X) == 50 and len(y_true) == 50 and len(y_noisy) == 50
        
        # 测试全局最优
        max_point, max_val = get_ground_truth_maximum()
        assert len(max_point) == 3, "最优点维度错误"
        
        print(f"  ✓ 目标函数测试通过")
        print(f"    - 单点评估: {y}")
        print(f"    - 批量评估: 10 个点")
        print(f"    - 数据生成: 50 个样本")
        print(f"    - 全局最优值: {max_val:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ 目标函数测试失败: {e}")
        return False


def test_acquisition():
    """测试收购函数"""
    print("\n[TEST 3] 测试收购函数...")
    try:
        from acquisition import ACQUISITION_FUNCTIONS
        
        mu = np.array([1.0, 2.0, 1.5])
        sigma = np.array([0.5, 0.3, 0.8])
        f_max = 2.0
        
        for name, acq_fn in ACQUISITION_FUNCTIONS.items():
            values = acq_fn(mu, sigma, f_max)
            assert len(values) == 3, f"{name} 输出维度错误"
        
        print(f"  ✓ 收购函数测试通过 ({len(ACQUISITION_FUNCTIONS)} 种)")
        return True
    except Exception as e:
        print(f"  ✗ 收购函数测试失败: {e}")
        return False


def test_model():
    """测试 GPR + BO 模型"""
    print("\n[TEST 4] 测试 GPR + BO 模型...")
    try:
        from objective import objective_function_3d
        from model import BayesianOptimizer
        from acquisition import ACQUISITION_FUNCTIONS
        
        optimizer = BayesianOptimizer(
            objective_fn=objective_function_3d,
            bounds=[(-2, 2), (-2, 2), (-2, 2)],
            acq_function=ACQUISITION_FUNCTIONS['ucb_medium'],
            n_initial=10,
            n_candidates=100,
            random_state=42
        )
        
        result = optimizer.optimize(n_iterations=3, verbose=False)
        
        assert 'best_x' in result and 'best_y' in result
        assert result['best_y'] is not None
        assert len(result['best_x']) == 3
        
        print(f"  ✓ GPR + BO 测试通过")
        print(f"    - 采样点数: {len(result['history']['y'][-1])}")
        print(f"    - 最优值: {result['best_y']:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ GPR + BO 测试失败: {e}")
        return False


def test_validation():
    """测试交叉验证"""
    print("\n[TEST 5] 测试 k-Fold 交叉验证...")
    try:
        from objective import generate_synthetic_data
        from validation import CrossValidator
        
        X, y_true, y_noisy = generate_synthetic_data(n_samples=50, seed=42)
        
        validator = CrossValidator(n_splits=3, random_state=42)
        cv_scores = validator.validate(X, y_noisy, verbose=False)
        
        assert 'mean_test_r2' in cv_scores
        assert cv_scores['mean_test_r2'] > 0
        
        print(f"  ✓ k-Fold 交叉验证测试通过")
        print(f"    - 测试集 R²: {cv_scores['mean_test_r2']:.4f}")
        print(f"    - 测试集 RMSE: {cv_scores['mean_test_rmse']:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ k-Fold 交叉验证测试失败: {e}")
        return False


def test_experiments():
    """测试多重运行"""
    print("\n[TEST 6] 测试多重运行实验...")
    try:
        from objective import objective_function_3d
        from model import BayesianOptimizer
        from acquisition import ACQUISITION_FUNCTIONS
        from experiments import ExperimentRunner
        
        def optimizer_factory(random_state):
            return BayesianOptimizer(
                objective_fn=objective_function_3d,
                bounds=[(-2, 2), (-2, 2), (-2, 2)],
                acq_function=ACQUISITION_FUNCTIONS['ucb_medium'],
                n_initial=10,
                n_candidates=100,
                random_state=random_state
            )
        
        runner = ExperimentRunner(optimizer_factory, n_runs=2)
        results_df = runner.run_experiments(n_iterations=2, verbose=False)
        
        assert len(results_df) == 2
        
        stats = runner.get_statistics()
        assert 'best_y_mean' in stats
        
        print(f"  ✓ 多重运行实验测试通过")
        print(f"    - 运行次数: 2")
        print(f"    - 平均最优值: {stats['best_y_mean']:.4f}")
        print(f"    - 稳定性 (CV): {stats['cv_best_y']:.4f}")
        return True
    except Exception as e:
        print(f"  ✗ 多重运行实验测试失败: {e}")
        return False


def test_utils():
    """测试工具函数"""
    print("\n[TEST 7] 测试工具函数...")
    try:
        from utils import ensure_results_dir
        import os
        
        test_dir = "./test_results"
        ensure_results_dir(test_dir)
        
        assert os.path.exists(test_dir)
        
        # 清理
        os.rmdir(test_dir)
        
        print(f"  ✓ 工具函数测试通过")
        return True
    except Exception as e:
        print(f"  ✗ 工具函数测试失败: {e}")
        return False


def main():
    """运行所有测试"""
    print("="*60)
    print("3D GPR + BO 系统 - 单元测试")
    print("="*60)
    
    tests = [
        test_imports,
        test_objective,
        test_acquisition,
        test_model,
        test_validation,
        test_experiments,
        test_utils,
    ]
    
    results = []
    for test in tests:
        try:
            results.append(test())
        except Exception as e:
            print(f"\n✗ 测试异常: {e}")
            results.append(False)
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("\n✓ 所有测试通过! 系统正常工作。\n")
        return 0
    else:
        print(f"\n✗ {total - passed} 个测试失败。\n")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
