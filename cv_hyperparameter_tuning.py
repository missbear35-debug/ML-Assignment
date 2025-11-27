"""
Cross-Validation Hyperparameter Tuning for Fashion-MNIST
=========================================================

使用K-fold交叉验证进行系统的超参数调优。

两阶段策略：
1. 粗搜索：3-fold CV, 15 epochs, 快速筛选
2. 精搜索：5-fold CV, 25 epochs, 确认最优

Usage:
    python cv_hyperparameter_tuning.py --stage coarse   # 粗搜索
    python cv_hyperparameter_tuning.py --stage fine     # 精搜索
    python cv_hyperparameter_tuning.py --stage both     # 两阶段都运行
"""

import os
import sys
import json
import argparse
import itertools
from datetime import datetime

import torch
import torchvision
import numpy as np

# 确保能找到submission模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from submission.fashion_model import Net
from submission.fashion_training import get_transforms, set_seed
from submission import engine
from torch.optim.lr_scheduler import OneCycleLR


# ======================================================
# 交叉验证核心函数
# ======================================================
def cross_validate_config(config, k_folds=3, n_epochs=15, verbose=True):
    """
    对单个超参数配置进行K-fold交叉验证
    
    Args:
        config: dict, 包含 lr, weight_decay, batch_size, dropout_rate
        k_folds: int, 折数
        n_epochs: int, 每折训练轮数
        verbose: bool, 是否打印详细信息
    
    Returns:
        mean_acc: float, 平均验证准确率
        std_acc: float, 标准差
        fold_accs: list, 各折准确率
    """
    # 设置随机种子
    set_seed(42)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据集
    dataset = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=get_transforms(mode='train')
    )
    
    # 计算fold大小
    fold_size = len(dataset) // k_folds
    fold_accuracies = []
    
    for fold in range(k_folds):
        if verbose:
            print(f"  Fold {fold + 1}/{k_folds}...", end=" ", flush=True)
        
        # 创建索引
        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < k_folds - 1 else len(dataset)
        
        all_indices = list(range(len(dataset)))
        val_indices = all_indices[val_start:val_end]
        train_indices = all_indices[:val_start] + all_indices[val_end:]
        
        # 创建数据子集
        train_subset = torch.utils.data.Subset(dataset, train_indices)
        val_subset = torch.utils.data.Subset(dataset, val_indices)
        
        # 创建数据加载器
        train_loader = torch.utils.data.DataLoader(
            train_subset,
            batch_size=config['batch_size'],
            shuffle=True
        )
        
        val_loader = torch.utils.data.DataLoader(
            val_subset,
            batch_size=config['batch_size'],
            shuffle=False
        )
        
        # 初始化模型
        model = Net(num_classes=10, dropout_rate=config['dropout_rate']).to(device)
        
        # 损失函数和优化器
        criterion = torch.nn.CrossEntropyLoss().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
        
        # 学习率调度器
        scheduler = OneCycleLR(
            optimizer,
            max_lr=config['lr'],
            epochs=n_epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.3
        )
        
        # 训练循环
        best_val_acc = 0.0
        
        for epoch in range(n_epochs):
            train_loss = engine.train(model, train_loader, criterion,
                                      optimizer, device, scheduler)
            val_loss, val_acc = engine.eval(model, val_loader, criterion, device)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
        
        fold_accuracies.append(best_val_acc)
        
        if verbose:
            print(f"Acc: {best_val_acc:.4f}")
    
    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    
    return mean_acc, std_acc, fold_accuracies


# ======================================================
# 阶段一：粗搜索
# ======================================================
def coarse_search():
    """
    粗搜索：使用3-fold CV快速筛选有潜力的参数组合
    """
    print("=" * 70)
    print("阶段一：粗搜索 (Coarse Search)")
    print("=" * 70)
    print("配置: 3-fold CV, 15 epochs per fold")
    print("=" * 70 + "\n")
    
    # 定义搜索空间 (包含报告中最终选择的参数)
    search_space = {
        'lr': [0.001, 0.0015, 0.002],
        'weight_decay': [0.00015, 0.0002, 0.00025],
        'batch_size': [64, 128],
        'dropout_rate': [0.3]  # 先固定dropout，减少搜索空间
    }

    # 生成所有组合
    keys = list(search_space.keys())
    combinations = list(itertools.product(*[search_space[k] for k in keys]))

    print(f"总共 {len(combinations)} 个参数组合需要测试\n")

    results = []
    best_acc = 0.0
    best_config = None

    for i, combo in enumerate(combinations):
        config = dict(zip(keys, combo))

        print(f"\n[{i+1}/{len(combinations)}] 测试配置:")
        print(f"  LR={config['lr']}, WD={config['weight_decay']}, "
              f"BS={config['batch_size']}, DR={config['dropout_rate']}")

        try:
            mean_acc, std_acc, fold_accs = cross_validate_config(
                config, k_folds=3, n_epochs=15, verbose=True
            )

            result = {
                **config,
                'mean_acc': mean_acc,
                'std_acc': std_acc,
                'fold_accs': fold_accs
            }
            results.append(result)

            print(f"  结果: {mean_acc:.4f} ± {std_acc:.4f}")

            if mean_acc > best_acc:
                best_acc = mean_acc
                best_config = config.copy()
                print(f"  ★ 新的最佳配置!")

        except Exception as e:
            print(f"  错误: {e}")
            continue

    # 排序结果
    results_sorted = sorted(results, key=lambda x: x['mean_acc'], reverse=True)

    # 打印结果摘要
    print("\n" + "=" * 70)
    print("粗搜索结果摘要 (Top 5)")
    print("=" * 70)
    print(f"{'Rank':<6}{'LR':<10}{'WD':<12}{'BS':<8}{'Mean Acc':<12}{'Std':<10}")
    print("-" * 70)

    for i, res in enumerate(results_sorted[:5]):
        print(f"{i+1:<6}{res['lr']:<10.4f}{res['weight_decay']:<12.5f}"
              f"{res['batch_size']:<8}{res['mean_acc']:<12.4f}{res['std_acc']:<10.4f}")

    print("\n" + "=" * 70)
    print(f"最佳配置: LR={best_config['lr']}, WD={best_config['weight_decay']}, "
          f"BS={best_config['batch_size']}")
    print(f"最佳CV准确率: {best_acc:.4f}")
    print("=" * 70)

    # 保存结果
    save_results(results_sorted, 'coarse_search_results.json')

    return best_config, results_sorted


# ======================================================
# 阶段二：精搜索
# ======================================================
def fine_search(base_config=None):
    """
    精搜索：在最佳配置附近进行细粒度搜索

    Args:
        base_config: 粗搜索得到的最佳配置，如果为None则使用默认值
    """
    print("\n" + "=" * 70)
    print("阶段二：精搜索 (Fine Search)")
    print("=" * 70)
    print("配置: 5-fold CV, 25 epochs per fold")
    print("=" * 70 + "\n")

    # 如果没有提供base_config，使用默认值
    if base_config is None:
        base_config = {
            'lr': 0.0015,
            'weight_decay': 0.0002,
            'batch_size': 64,
            'dropout_rate': 0.3
        }

    base_lr = base_config['lr']
    base_wd = base_config['weight_decay']

    # 在最佳值附近进行细粒度搜索
    search_space = {
        'lr': [base_lr * 0.8, base_lr, base_lr * 1.2],
        'weight_decay': [base_wd * 0.5, base_wd, base_wd * 1.5],
        'batch_size': [base_config['batch_size']],
        'dropout_rate': [0.25, 0.3, 0.35]
    }

    # 去重并生成组合
    keys = list(search_space.keys())
    combinations = list(itertools.product(*[search_space[k] for k in keys]))

    print(f"基于最佳配置进行细粒度搜索")
    print(f"基准: LR={base_lr}, WD={base_wd}, BS={base_config['batch_size']}")
    print(f"总共 {len(combinations)} 个参数组合需要测试\n")

    results = []
    best_acc = 0.0
    best_config = None

    for i, combo in enumerate(combinations):
        config = dict(zip(keys, combo))

        print(f"\n[{i+1}/{len(combinations)}] 测试配置:")
        print(f"  LR={config['lr']:.5f}, WD={config['weight_decay']:.6f}, "
              f"BS={config['batch_size']}, DR={config['dropout_rate']}")

        try:
            mean_acc, std_acc, fold_accs = cross_validate_config(
                config, k_folds=5, n_epochs=25, verbose=True
            )

            result = {
                'lr': config['lr'],
                'weight_decay': config['weight_decay'],
                'batch_size': config['batch_size'],
                'dropout_rate': config['dropout_rate'],
                'mean_acc': mean_acc,
                'std_acc': std_acc,
                'fold_accs': fold_accs
            }
            results.append(result)

            print(f"  结果: {mean_acc:.4f} ± {std_acc:.4f}")

            if mean_acc > best_acc:
                best_acc = mean_acc
                best_config = config.copy()
                print(f"  ★ 新的最佳配置!")

        except Exception as e:
            print(f"  错误: {e}")
            continue

    # 排序结果
    results_sorted = sorted(results, key=lambda x: x['mean_acc'], reverse=True)

    # 打印结果摘要
    print("\n" + "=" * 70)
    print("精搜索结果摘要 (Top 5)")
    print("=" * 70)
    print(f"{'Rank':<6}{'LR':<12}{'WD':<14}{'DR':<8}{'Mean Acc':<12}{'Std':<10}")
    print("-" * 70)

    for i, res in enumerate(results_sorted[:5]):
        print(f"{i+1:<6}{res['lr']:<12.5f}{res['weight_decay']:<14.6f}"
              f"{res['dropout_rate']:<8.2f}{res['mean_acc']:<12.4f}{res['std_acc']:<10.4f}")

    print("\n" + "=" * 70)
    print("最终最佳配置:")
    print(f"  Learning Rate:  {best_config['lr']:.5f}")
    print(f"  Weight Decay:   {best_config['weight_decay']:.6f}")
    print(f"  Batch Size:     {best_config['batch_size']}")
    print(f"  Dropout Rate:   {best_config['dropout_rate']}")
    print(f"  CV Accuracy:    {best_acc:.4f}")
    print("=" * 70)

    # 保存结果
    save_results(results_sorted, 'fine_search_results.json')

    return best_config, results_sorted


# ======================================================
# 辅助函数
# ======================================================
def save_results(results, filename):
    """保存搜索结果到JSON文件"""
    output_dir = 'cv_tuning_results'
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"{timestamp}_{filename}")

    # 转换numpy类型为Python原生类型
    results_serializable = []
    for r in results:
        r_copy = r.copy()
        r_copy['fold_accs'] = [float(x) for x in r_copy['fold_accs']]
        r_copy['mean_acc'] = float(r_copy['mean_acc'])
        r_copy['std_acc'] = float(r_copy['std_acc'])
        results_serializable.append(r_copy)

    with open(filepath, 'w') as f:
        json.dump(results_serializable, f, indent=2)

    print(f"\n结果已保存至: {filepath}")


def quick_validation():
    """
    快速验证：仅测试当前配置的CV性能
    """
    print("=" * 70)
    print("快速验证：测试当前配置")
    print("=" * 70 + "\n")

    # 当前报告中的配置 (与 ML_Report_V2 一致)
    current_config = {
        'lr': 0.0015,
        'weight_decay': 0.0002,
        'batch_size': 64,
        'dropout_rate': 0.3
    }

    print(f"当前配置 (来自报告):")
    print(f"  Learning Rate:  {current_config['lr']}")
    print(f"  Weight Decay:   {current_config['weight_decay']}")
    print(f"  Batch Size:     {current_config['batch_size']}")
    print(f"  Dropout Rate:   {current_config['dropout_rate']}")
    print("\n运行 3-fold CV, 20 epochs per fold...\n")

    mean_acc, std_acc, fold_accs = cross_validate_config(
        current_config, k_folds=3, n_epochs=20, verbose=True
    )

    print("\n" + "=" * 70)
    print("验证结果")
    print("=" * 70)
    print(f"  各折准确率: {[f'{acc:.4f}' for acc in fold_accs]}")
    print(f"  平均准确率: {mean_acc:.4f}")
    print(f"  标准差:     {std_acc:.4f}")
    print(f"  95% CI:     [{mean_acc - 1.96*std_acc:.4f}, {mean_acc + 1.96*std_acc:.4f}]")
    print("=" * 70)

    return mean_acc, std_acc


# ======================================================
# 主函数
# ======================================================
def main():
    parser = argparse.ArgumentParser(description='Cross-Validation Hyperparameter Tuning')
    parser.add_argument('--stage', type=str, default='quick',
                        choices=['quick', 'coarse', 'fine', 'both'],
                        help='搜索阶段: quick(快速验证), coarse(粗搜索), fine(精搜索), both(两阶段)')

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("Fashion-MNIST 交叉验证超参数调优")
    print("=" * 70)
    print(f"设备: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU:  {torch.cuda.get_device_name(0)}")
    print(f"阶段: {args.stage}")
    print("=" * 70 + "\n")

    if args.stage == 'quick':
        quick_validation()

    elif args.stage == 'coarse':
        coarse_search()

    elif args.stage == 'fine':
        # 尝试加载粗搜索结果
        fine_search()

    elif args.stage == 'both':
        # 运行两个阶段
        best_config, _ = coarse_search()
        print("\n" + "=" * 70)
        print("粗搜索完成，开始精搜索...")
        print("=" * 70 + "\n")
        fine_search(best_config)

    print("\n调优完成！")
    print("\n建议的下一步:")
    print("  1. 查看 cv_tuning_results/ 目录中的结果文件")
    print("  2. 使用最佳配置更新 fashion_training.py 中的 Config 类")
    print("  3. 运行完整训练: python -m submission.fashion_training")
    print("  4. 测试模型: python model_calls.py")


if __name__ == "__main__":
    main()