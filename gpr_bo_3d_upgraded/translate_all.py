#!/usr/bin/env python3
"""Batch translate all files from Chinese to English"""

import os
import glob

# Comprehensive translation dictionary
TRANSLATIONS = {
    'GPR + BO 核心模块': 'GPR + BO core module',
    '3D 贝叶斯优化器': '3D Bayesian Optimizer',
    '初始化贝叶斯优化器': 'Initialize Bayesian Optimizer',
    '目标函数（可调用）': 'Objective function (callable)',
    '搜索空间边界': 'Search space boundaries',
    'scikit-learn 核函数': 'scikit-learn kernel function',
    '收购函数（可调用）': 'Acquisition function (callable)',
    '初始样本数': 'Number of initial samples',
    '候选点数': 'Number of candidate points',
    '随机种子': 'Random seed',
    '初始化历史记录': 'Initialize history records',
    '在搜索空间内均匀采样候选点': 'Uniformly sample candidate points in search space',
    '使用 Latin Hypercube Sampling 初始化': 'Initialize using Latin Hypercube Sampling',
    '更均匀地覆盖搜索空间': 'More uniformly cover search space',
    '缩放到实际边界': 'Scale to actual boundaries',
    '使用收购函数选择下一个采样点': 'Use acquisition function to select next sampling point',
    '在候选点上评估收购函数': 'Evaluate acquisition function on candidate points',
    '标准化输入': 'Normalize input',
    'GPR 预测': 'GPR prediction',
    '收购函数评分': 'Acquisition function scores',
    '执行优化': 'Execute optimization',
    '添加新观察': 'Add new observation',
    '返回最优点': 'Return best point',
    '最优点': 'Best point',
    '最优值': 'Best value',
    '优化历史': 'Optimization history',
    '搜索空间': 'Search space',
    '评估目标函数': 'Evaluate objective function',
    '迭代优化': 'Iterative optimization',
    '并行实验': 'Parallel experiments',
    '统计分析': 'Statistical analysis',
    '性能评估': 'Performance evaluation',
    '结果分析': 'Result analysis',
    '绘制图表': 'Plot charts',
    '生成报告': 'Generate report',
    '单元测试': 'Unit tests',
    '测试用例': 'Test cases',
    '验证功能': 'Verify functionality',
    '快速开始': 'Quick start',
    '系统演示': 'System demo',
    '完整流程': 'Complete workflow',
    '详细说明': 'Detailed instructions',
}

def translate_file(filepath):
    """Translate a single file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original = content
        for cn, en in TRANSLATIONS.items():
            content = content.replace(cn, en)
        
        if content != original:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return True
        return False
    except Exception as e:
        print(f"Error {filepath}: {e}")
        return False

if __name__ == '__main__':
    os.chdir('/Users/isoching/Documents/GitHub/GPandBayes_casestudy/gpr_bo_3d_upgraded')
    
    # Translate Python files
    py_files = ['model.py', 'experiments.py', 'utils.py', 'main.py', 'quick_start.py', 'test_system.py', 'visualization.py']
    
    count = 0
    for fname in py_files:
        if os.path.exists(fname):
            if translate_file(fname):
                print(f'✓ {fname}')
                count += 1
    
    print(f'\nTranslated {count} Python files')
