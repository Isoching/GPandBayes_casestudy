# 3D 高斯过程回归 + 贝叶斯优化 - 升级版系统

## 项目概述

这是一个完整的贝叶斯优化框架，用于 3D 非线性函数的全局优化。相比原始版本，本系统包含以下升级：

### 核心升级

1. **Solid 模型验证过程**
   - ✅ k-Fold 交叉验证（5 折）
   - ✅ 全面的性能指标（R², RMSE, MAE）
   - ✅ 过拟合诊断
   - ✅ 模型稳定性评估

2. **升级的性能评估过程**
   - ✅ 多种收购函数对比（6 种）
   - ✅ 多重独立运行（10 次）
   - ✅ 统计显著性检验（均值 ± 标准差）
   - ✅ 稳定性指标（变异系数）
   - ✅ 综合性能排名

3. **增强的可视化**
   - ✅ 收敛曲线对比
   - ✅ 性能指标箱线图
   - ✅ 3D 优化过程展示
   - ✅ 2D 切片等高线图
   - ✅ 统计总结仪表板

---

## 项目结构

```
gpr_bo_3d_upgraded/
├── config.py              # 配置文件（所有参数）
├── objective.py           # 3D 目标函数 & 数据生成
├── acquisition.py         # 6 种收购函数实现
├── validation.py          # k-Fold 交叉验证
├── model.py               # GPR + BO 核心模型
├── experiments.py         # 多重运行实验管理
├── visualization.py       # 可视化模块
├── utils.py               # 工具函数
├── main.py                # 主运行脚本
├── quick_start.py         # 快速启动脚本
└── results/               # 输出结果目录
    ├── cv_results.png
    ├── convergence_curves.png
    ├── performance_comparison.png
    ├── statistical_summary.png
    ├── 3d_optimization_result.png
    ├── 2d_slices.png
    └── analysis_report.md
```

---

## 快速开始

### 安装依赖

```bash
pip install numpy scipy scikit-learn matplotlib seaborn pandas
```

### 运行完整流程

```bash
cd gpr_bo_3d_upgraded
python main.py
```

### 运行时间

- 总耗时：约 **5-10 分钟**（取决于机器配置）
- k-Fold 验证：~1 分钟
- BO 实验：~3-5 分钟
- 可视化：~1 分钟

---

## 模块说明

### 1. `config.py` - 配置中心

所有超参数都在这里定义，无需修改代码即可调整：

```python
# 问题配置
PROBLEM_DIM = 3
X_BOUNDS = [(-2, 2), (-2, 2), (-2, 2)]

# 验证配置
K_FOLD = 5

# BO 配置
BO_N_INITIAL = 25       # 初始样本数
BO_N_ITER = 20          # 迭代次数
BO_N_CANDIDATES = 500   # 候选点数

# 多重运行
N_RUNS = 10             # 独立运行次数
```

### 2. `objective.py` - 目标函数

实现 3D 目标函数：

$$f(x_1, x_2, x_3) = \sin(3x_1) + 0.3x_2 + 0.2x_1x_2x_3 + \cos(2x_3)$$

```python
# 生成数据
X, y_true, y_noisy = generate_synthetic_data(n_samples=150, noise_std=0.15)

# 获取全局最优值（近似）
max_point, max_val = get_ground_truth_maximum()
```

### 3. `acquisition.py` - 收购函数

实现 6 种收购函数：

| 收购函数 | 特点 | 适用场景 |
|--------|------|--------|
| UCB (κ=0.5) | 保守探索 | 初期探索 |
| UCB (κ=2.0) | 平衡探索-利用 | 通用 |
| UCB (κ=5.0) | 激进探索 | 全局搜索 |
| EI | 期望改进最大化 | 精细搜索 |
| PI | 改进概率最大化 | 风险厌恶 |
| Thompson | 采样式优化 | 自适应 |

```python
from acquisition import ACQUISITION_FUNCTIONS

ucb = ACQUISITION_FUNCTIONS['ucb_medium']
ei = ACQUISITION_FUNCTIONS['ei']
```

### 4. `validation.py` - k-Fold 交叉验证

```python
validator = CrossValidator(n_splits=5, random_state=42)
cv_scores = validator.validate(X, y_noisy)

# 输出：
# cv_scores['mean_test_r2'] = 0.95
# cv_scores['mean_test_rmse'] = 0.16
```

### 5. `model.py` - GPR + BO 核心

```python
optimizer = BayesianOptimizer(
    objective_fn=objective_function_3d,
    bounds=[(-2, 2), (-2, 2), (-2, 2)],
    acq_function=UCB(kappa=2.0),
    n_initial=25,
    n_candidates=500
)

result = optimizer.optimize(n_iterations=20)
print(f"最优值: {result['best_y']:.4f}")
```

### 6. `experiments.py` - 多重运行

```python
runner = ExperimentRunner(optimizer_factory, n_runs=10)
results_df = runner.run_experiments(n_iterations=20)

# 获取统计量
stats = runner.get_statistics()
mean_curve, std_curve = runner.get_convergence_curve()

# 对比多个收购函数
comparison = compare_acquisition_functions(
    objective_fn, bounds, acquisition_functions,
    n_runs_per_acq=5, n_iterations=20
)
```

### 7. `visualization.py` - 可视化

```python
# 收敛曲线对比
plot_convergence_curves(comparison_results, save_path="convergence.png")

# 3D 优化结果
plot_3d_optimization_result(best_x, best_y, X_history, y_history, ...)

# 2D 切片
plot_2d_slices(objective_fn, best_x, bounds, save_path="slices.png")

# 统计总结
plot_statistical_summary(comparison_results, ground_truth_max)
```

---

## 关键实验特性

### 1. 完整的验证流程

```
Raw Data (150 samples)
    ↓
5-Fold Cross-Validation
    ├─ Fold 1: Train(120) + Test(30)
    ├─ Fold 2: Train(120) + Test(30)
    ├─ Fold 3: Train(120) + Test(30)
    ├─ Fold 4: Train(120) + Test(30)
    └─ Fold 5: Train(120) + Test(30)
    ↓
Average R², RMSE, MAE
    ↓
Model Quality Assessment
```

### 2. 多收购函数对比

```
6 Acquisition Functions × 10 Runs = 60 独立优化
    ↓
计算统计量 (μ, σ, CV, 95% CI)
    ↓
绘制收敛曲线
    ↓
性能排名
```

### 3. 鲁棒性评估

- **稳定性指标**：变异系数 (CV = σ/μ)
- **一致性**：10 次运行的结果分布
- **可靠性**：95% 置信区间

---

## 输出结果

### 生成的图表

1. **cv_results.png** - k-Fold 结果（R², RMSE, MAE）
2. **convergence_curves.png** - 6 种收购函数的收敛对比
3. **performance_comparison.png** - 性能箱线图和稳定性对比
4. **statistical_summary.png** - 4 宫格统计总结
5. **3d_optimization_result.png** - 3D 采样点、迭代历史、维度分布
6. **2d_slices.png** - 在最优点处的 3 个 2D 切片

### 生成的报告

**analysis_report.md** - Markdown 格式的详细分析报告

包含内容：
- k-Fold 交叉验证结果
- 收购函数性能对比表
- 与全局最优值的对比
- 优化建议
- 技术细节

---

## 参数调整指南

### 增加精度

```python
# config.py
K_FOLD = 10                # 10-Fold 而不是 5-Fold
N_RUNS = 20                # 20 次而不是 10 次
BO_N_CANDIDATES = 1000     # 1000 个而不是 500 个
```

### 加快速度

```python
# config.py
K_FOLD = 3                 # 3-Fold
N_RUNS = 5                 # 5 次
BO_N_ITER = 10             # 10 次而不是 20 次
```

### 探索高维问题

```python
# config.py
PROBLEM_DIM = 5
X_BOUNDS = [(-2, 2) for _ in range(5)]  # 5D
```

---

## 高级用法

### 自定义目标函数

```python
# 在 objective.py 中修改
def objective_function_3d(X):
    X = np.atleast_2d(X)
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    
    # 你的自定义函数
    y = x1**2 + x2**2 + x3**2  # 例如：Sphere 函数
    
    return y.squeeze()
```

### 自定义收购函数

```python
# 在 acquisition.py 中添加
class MyAcquisition(AcquisitionFunction):
    def __call__(self, mu, sigma, f_max, **kwargs):
        # 你的逻辑
        return mu + sigma
    
    def name(self):
        return "My ACQ"
```

### 单个运行

```python
from model import BayesianOptimizer
from acquisition import ACQUISITION_FUNCTIONS

optimizer = BayesianOptimizer(
    objective_function_3d,
    [(-2, 2), (-2, 2), (-2, 2)],
    acq_function=ACQUISITION_FUNCTIONS['ei']
)

result = optimizer.optimize(n_iterations=20, verbose=True)
print(result['best_y'])
```

---

## 故障排除

### 问题：运行缓慢

**解决方案**：
- 减少 `BO_N_CANDIDATES` (500 → 200)
- 减少 `N_RUNS` (10 → 5)
- 减少 `BO_N_ITER` (20 → 10)

### 问题：结果不稳定

**解决方案**：
- 增加 `BO_N_INITIAL` (25 → 50)
- 增加 `N_RUNS` (10 → 20)
- 检查 `NOISE_STD` 是否过大

### 问题：内存不足

**解决方案**：
- 减少 `BO_N_CANDIDATES`
- 减少 `TOTAL_SAMPLES`

---

## 理论背景

### 高斯过程回归

GPR 的后验均值：
$$\mu(x_*) = \mathbf{k}_*^T (\mathbf{K} + \sigma^2 \mathbf{I})^{-1} \mathbf{y}$$

### 贝叶斯优化的三元组

1. **代理模型**：GPR
2. **收购函数**：UCB, EI, PI, Thompson
3. **优化循环**：
   - 训练代理模型
   - 评估收购函数
   - 选择下一点
   - 评估目标函数
   - 更新数据

---

## 引用

如果你在研究中使用了本代码，请引用：

```bibtex
@misc{gpr_bo_3d_upgraded,
  title={3D Gaussian Process Regression + Bayesian Optimization Upgraded System},
  author={Your Name},
  year={2026}
}
```

---

## 许可证

MIT License

---

## 联系方式

问题或建议，请提交 Issue。

---

*最后更新：2026-02-04*
