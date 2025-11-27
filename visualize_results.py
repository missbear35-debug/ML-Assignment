"""
可视化与分析工具 - 用于生成报告所需的图表

使用方法:
    python visualize_results.py
"""

import torch
import torchvision
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
from submission.fashion_model import Net
from submission.fashion_training import get_transforms


class TrainingVisualizer:
    """训练可视化辅助类"""

    def __init__(self):
        self.classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                       'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    def plot_training_curves(self, log_file='logs/training_latest.json', save_path='report_figures/training_curves.png'):
        """
        从训练日志生成训练曲线图

        Args:
            log_file: 训练日志JSON文件路径
            save_path: 保存图片的路径
        """
        # 读取训练日志
        if not Path(log_file).exists():
            # 尝试查找最新的日志文件
            log_dir = Path('submission/logs')
            if log_dir.exists():
                log_files = sorted(log_dir.glob('training_*.json'))
                if log_files:
                    log_file = log_files[-1]
                    print(f"使用日志文件: {log_file}")
                else:
                    print("错误: 没有找到训练日志文件!")
                    return
            else:
                print("错误: logs目录不存在!")
                return

        with open(log_file, 'r') as f:
            data = json.load(f)

        train_losses = data['train_losses']
        val_losses = data['val_losses']
        val_accs = data['val_accs']
        learning_rates = data['learning_rates']

        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        epochs = range(1, len(train_losses) + 1)

        # 左上: 损失曲线
        axes[0, 0].plot(epochs, train_losses, 'b-', label='Train', linewidth=2)
        axes[0, 0].plot(epochs, val_losses, 'r-', label='Validation', linewidth=2)
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Loss', fontsize=12)
        axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)

        # 右上: 准确率曲线
        axes[0, 1].plot(epochs, val_accs, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('Accuracy', fontsize=12)
        axes[0, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0.88, color='r', linestyle='--', label='Target (88%)', linewidth=1)
        axes[0, 1].legend(fontsize=10)

        # 左下: 学习率曲线
        axes[1, 0].plot(epochs, learning_rates, 'purple', linewidth=2)
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('Learning Rate', fontsize=12)
        axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')

        # 右下: 过拟合指标
        gap = [abs(t - v) for t, v in zip(train_losses, val_losses)]
        axes[1, 1].plot(epochs, gap, 'orange', linewidth=2)
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Loss Gap (|Train - Val|)', fontsize=12)
        axes[1, 1].set_title('Overfitting Indicator', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线已保存至: {save_path}")
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred, save_path='report_figures/confusion_matrix.png'):
        """
        绘制混淆矩阵

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            save_path: 保存路径
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.classes, yticklabels=self.classes,
                   cbar_kws={'label': 'Count'})
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.title('Confusion Matrix - Fashion-MNIST', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"混淆矩阵已保存至: {save_path}")
        plt.close()

    def plot_class_accuracy(self, y_true, y_pred, save_path='report_figures/class_accuracy.png'):
        """
        绘制每类准确率

        Args:
            y_true: 真实标签
            y_pred: 预测标签
            save_path: 保存路径
        """
        cm = confusion_matrix(y_true, y_pred)
        per_class_acc = cm.diagonal() / cm.sum(axis=1)

        plt.figure(figsize=(12, 6))
        bars = plt.bar(range(len(self.classes)), per_class_acc, color='skyblue', edgecolor='navy')
        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
        plt.xticks(range(len(self.classes)), self.classes, rotation=45, ha='right')
        plt.ylim(0, 1)
        plt.grid(axis='y', alpha=0.3)

        # 在柱子上添加数值标签
        for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"逐类准确率图已保存至: {save_path}")
        plt.close()

    def plot_sample_predictions(self, model, dataset, num_samples=20,
                                save_path='report_figures/sample_predictions.png'):
        """
        绘制样本预测结果

        Args:
            model: 训练好的模型
            dataset: 测试数据集
            num_samples: 显示样本数量
            save_path: 保存路径
        """
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        # 随机选择样本
        indices = np.random.choice(len(dataset), num_samples, replace=False)

        fig, axes = plt.subplots(4, 5, figsize=(15, 12))
        axes = axes.ravel()

        with torch.no_grad():
            for idx, ax in zip(indices, axes):
                image, true_label = dataset[idx]

                # 预测
                image_tensor = image.unsqueeze(0).to(device)
                output = model(image_tensor)
                pred_label = output.argmax(dim=1).item()

                # 绘图
                if image.shape[0] == 1:  # 灰度图
                    img_display = image.squeeze().cpu().numpy()
                else:
                    img_display = image.permute(1, 2, 0).cpu().numpy()

                ax.imshow(img_display, cmap='gray')

                # 根据正确性设置颜色
                color = 'green' if pred_label == true_label else 'red'
                ax.set_title(f'True: {self.classes[true_label]}\n'
                           f'Pred: {self.classes[pred_label]}',
                           color=color, fontsize=9)
                ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"样本预测图已保存至: {save_path}")
        plt.close()

    def print_classification_report(self, y_true, y_pred):
        """打印详细分类报告"""
        print("\n" + "="*70)
        print("分类报告")
        print("="*70)
        print(classification_report(y_true, y_pred, target_names=self.classes))


def evaluate_and_visualize(model_path='submission/model_weights.pth'):
    """
    评估模型并生成所有可视化图表

    Args:
        model_path: 模型权重路径
    """
    print("="*70)
    print("开始生成可视化图表")
    print("="*70)

    viz = TrainingVisualizer()

    # 1. 生成训练曲线（从日志文件）
    print("\n[1/4] 生成训练曲线...")
    viz.plot_training_curves()

    # 2. 加载模型和数据
    print("\n[2/4] 加载模型和测试数据...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    transform = get_transforms(mode='eval')
    test_dataset = torchvision.datasets.FashionMNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False
    )

    # 3. 评估模型
    print("\n[3/4] 评估模型性能...")
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = (y_true == y_pred).mean()
    print(f"测试准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # 4. 生成其他可视化
    print("\n[4/4] 生成可视化图表...")
    viz.plot_confusion_matrix(y_true, y_pred)
    viz.plot_class_accuracy(y_true, y_pred)
    viz.plot_sample_predictions(model, test_dataset)
    viz.print_classification_report(y_true, y_pred)

    print("\n" + "="*70)
    print("所有可视化图表生成完成！")
    print("="*70)
    print("\n生成的文件:")
    print("  - training_curves.png     (训练曲线)")
    print("  - confusion_matrix.png    (混淆矩阵)")
    print("  - class_accuracy.png      (逐类准确率)")
    print("  - sample_predictions.png  (样本预测)")
    print("="*70)


if __name__ == "__main__":
    evaluate_and_visualize()