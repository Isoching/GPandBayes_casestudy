#!/usr/bin/env python3
"""
Batch translate all Chinese comments to English
"""
import os
import glob

# Comprehensive translation dictionary
TRANS = {
    # File headers and docstrings
    '"""\\n配置文件：所有关键参数定义\\n"""': '"""\\nConfiguration file: All key parameter definitions\\n"""',
    # validation.py
    '"""\\nk-Fold 交叉验证模块\\n"""': '"""\\nk-Fold cross-validation module\\n"""',
    '"""k-Fold 交叉验证管理器"""': '"""k-Fold cross-validation manager"""',
    '"""\\n执行 k-Fold 交叉验证': '"""\\nPerform k-Fold cross-validation',
    '特征矩阵': 'Feature matrix',
    '目标向量': 'Target vector',
    'scikit-learn 核函数': 'scikit-learn kernel',
    '是否打印详细信息': 'Whether to print detailed info',
    '字典，包含各折的评分和统计': 'Dict containing fold scores and stats',
    '存储各折的结果': 'Store results for each fold',
    '噪声已在核中': 'Noise already in kernel',
    '训练 GPR': 'Train GPR',
    '预测': 'Predict',
    '计算指标': 'Calculate metrics',
    '计算统计量': 'Calculate stats',
    '均值': 'Mean',
    '标准差': 'Std Dev',
    '交叉验证总结': 'Cross-Validation Summary',
    # General terms
    '模块': 'module',
    '类': 'class',
    '函数': 'function',
    '参数': 'parameter',
    '返回': 'returns',
    '测试': 'test',
    '示例': 'example',
    '错误': 'error',
    '警告': 'warning',
    '提示': 'tip',
}

def translate_file(filepath):
    """Translate a single file"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        original_content = content
        
        # Apply translations
        for chinese, english in TRANS.items():
            content = content.replace(chinese, english)
        
        # Only write if changed
        if content != original_content:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return True
        return False
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return False

def main():
    os.chdir('/Users/isoching/Documents/GitHub/GPandBayes_casestudy/gpr_bo_3d_upgraded')
    
    # Find all Python and Markdown files
    files = glob.glob('*.py') + glob.glob('*.md')
    
    translated = 0
    for filepath in files:
        if os.path.isfile(filepath):
            if translate_file(filepath):
                translated += 1
                print(f"✓ Translated: {filepath}")
    
    print(f"\nTranslated {translated} files")

if __name__ == '__main__':
    main()
