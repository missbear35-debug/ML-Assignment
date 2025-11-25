import os
import sys
import json
import torch
import torchvision
import random
import numpy as np
from datetime import datetime
from torch.optim.lr_scheduler import OneCycleLR
from torchvision import transforms

# 确保能找到submission模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from submission import engine
from submission.fashion_model import Net


# ======================================================
# 训练日志记录器 (新增)
# ======================================================
class TrainingLogger:
    """记录训练过程中的所有指标"""

    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.val_accs = []
        self.learning_rates = []

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f'training_{timestamp}.json')
        print(f"日志将保存至: {self.log_file}\n")

    def log_epoch(self, train_loss, val_loss, val_acc, lr):
        """记录单个epoch的数据"""
        self.train_losses.append(float(train_loss))
        self.val_losses.append(float(val_loss))
        self.val_accs.append(float(val_acc))
        self.learning_rates.append(float(lr))

    def save_log(self, config, best_epoch, best_acc, total_epochs):
        """保存完整的训练日志到JSON文件"""
        log_data = {
            'config': {
                'n_epochs': config.n_epochs,
                'batch_size': config.batch_size,
                'learning_rate': config.learning_rate,
                'weight_decay': config.weight_decay,
                'dropout_rate': config.dropout_rate,
                'label_smoothing': config.label_smoothing,
                'optimizer': config.optimizer_name,
                'scheduler': config.scheduler_name,
                'patience': config.patience,
                'seed': config.seed
            },
            'best_epoch': best_epoch,
            'best_val_acc': best_acc,
            'total_epochs_trained': total_epochs,  # 实际训练的轮数
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'learning_rates': self.learning_rates
        }

        with open(self.log_file, 'w') as f:
            json.dump(log_data, f, indent=2)

        print(f"\n✓ 训练日志已保存: {self.log_file}")
        return self.log_file


# ======================================================
# 超参数配置
# ======================================================
class Config:
    """统一的超参数配置"""
    # 训练配置
    n_epochs = 70
    batch_size = 128
    learning_rate = 0.0015
    weight_decay = 0.0002
    dropout_rate = 0.3

    # 优化器和调度器
    optimizer_name = 'AdamW'
    scheduler_name = 'OneCycleLR'
    pct_start = 0.3

    # 正则化
    label_smoothing = 0.1

    # 早停
    patience = 12

    # 随机种子
    seed = 3

    # 设备
    use_gpu = True

    def print_config(self):
        """打印所有超参数"""
        print("=" * 70)
        print("训练配置")
        print("=" * 70)
        print(f"  训练轮数:        {self.n_epochs}")
        print(f"  批次大小:        {self.batch_size}")
        print(f"  学习率:          {self.learning_rate}")
        print(f"  权重衰减:        {self.weight_decay}")
        print(f"  Dropout率:       {self.dropout_rate}")
        print(f"  Label Smoothing: {self.label_smoothing}")
        print(f"  优化器:          {self.optimizer_name}")
        print(f"  调度器:          {self.scheduler_name}")
        print(f"  早停patience:    {self.patience}")
        print(f"  随机种子:        {self.seed}")
        print("=" * 70 + "\n")


# ======================================================
# 随机种子设置
# ======================================================
def set_seed(seed):
    """设置所有随机种子以确保可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 确保CUDA操作的确定性
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    print(f"随机种子已设置为: {seed}")


# ======================================================
# TRAINING FUNCTION (修改版 - 添加日志记录)
# ======================================================
def train_fashion_model(
        fashion_mnist,
        n_epochs=70,
        batch_size=128,
        learning_rate=0.0015,
        USE_GPU=True,
        weight_decay=0.0002,
        dropout_rate=0.3
):
    """
    训练Fashion-MNIST分类模型 (带完整日志记录)

    Args:
        fashion_mnist: 训练数据集
        n_epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        USE_GPU: 是否使用GPU
        weight_decay: 权重衰减
        dropout_rate: Dropout率

    Returns:
        best_state: 最佳模型权重
    """
    # 创建config对象
    config = Config()
    config.n_epochs = n_epochs
    config.batch_size = batch_size
    config.learning_rate = learning_rate
    config.use_gpu = USE_GPU
    config.weight_decay = weight_decay
    config.dropout_rate = dropout_rate

    # 设置随机种子
    set_seed(config.seed)

    # 打印配置
    config.print_config()

    # 🆕 创建日志记录器
    logger = TrainingLogger()

    # Device setup
    if config.use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用设备: GPU - {torch.cuda.get_device_name(0)}\n")
    else:
        device = torch.device('cpu')
        print(f"使用设备: CPU\n")

    # Train/val split
    train_size = int(0.8 * len(fashion_mnist))
    val_size = len(fashion_mnist) - train_size

    # 使用固定的生成器确保可复现
    generator = torch.Generator().manual_seed(config.seed)
    train_data, val_data = torch.utils.data.random_split(
        fashion_mnist,
        [train_size, val_size],
        generator=generator
    )

    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=config.batch_size,
        shuffle=False
    )

    # Model
    model = Net(num_classes=10, dropout_rate=config.dropout_rate).to(device)
    num_params = model.get_num_params()
    print(f"模型参数量: {num_params:,}")

    if num_params > 100000:
        print("⚠ 警告: 模型超过100K参数限制!")
    else:
        print(f"✓ 参数量符合要求 (剩余: {100000 - num_params:,})\n")

    # Loss & optimizer
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=config.label_smoothing
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # Scheduler
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        epochs=config.n_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=config.pct_start
    )

    # 准备保存路径
    save_path = os.path.join(os.path.dirname(__file__), "model_weights.pth")

    # Early stopping
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_cnt = 0

    print("开始训练...\n" + "-" * 70)

    for epoch in range(config.n_epochs):

        train_loss = engine.train(model, train_loader, criterion,
                                  optimizer, device, scheduler)

        val_loss, val_acc = engine.eval(model, val_loader,
                                        criterion, device)

        # 🆕 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']

        # 🆕 记录到日志
        logger.log_epoch(train_loss, val_loss, val_acc, current_lr)

        print(f"Epoch [{epoch + 1}/{config.n_epochs}]")
        print(f"  训练损失: {train_loss:.4f}")
        print(f"  验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.4f} ({val_acc * 100:.2f}%)")
        print(f"  学习率:   {current_lr:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = model.state_dict()
            patience_cnt = 0

            # 立即保存最佳模型
            torch.save(best_state, save_path)
            print(f"  ✓ 新的最佳验证准确率! 模型已保存")
        else:
            patience_cnt += 1
            if patience_cnt >= config.patience:
                print(f"\n早停触发于第 {epoch + 1} 轮 (patience={config.patience})")
                # 🆕 保存日志（包含实际训练的轮数）
                logger.save_log(config, best_epoch, best_val_acc, epoch + 1)
                break

        print("-" * 70)
    else:
        # 如果完整训练了所有epoch（没有早停）
        logger.save_log(config, best_epoch, best_val_acc, config.n_epochs)

    print("\n训练完成!")
    print(f"最佳验证准确率: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)")
    print(f"最佳epoch: {best_epoch + 1}")
    print(f"模型权重保存在: {save_path}")

    return best_state if best_state is not None else model.state_dict()


# ======================================================
# TRANSFORMS (MARKING-SAFE VERSION)
# ======================================================
def get_transforms(mode='train'):
    """
    Marking-safe transforms - no augmentation.
    只使用 ToTensor + Normalize 确保兼容性。
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2860], std=[0.3530])
    ])


# ======================================================
# DATA LOADING
# ======================================================
def load_training_data():
    """加载Fashion-MNIST训练数据"""
    print("正在加载Fashion-MNIST数据集...")

    dataset = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True
    )

    dataset.transform = get_transforms(mode='train')
    return dataset


# ======================================================
# MAIN TRAINING ENTRY
# ======================================================
def main():
    """主训练函数"""
    # 加载数据
    fashion_mnist = load_training_data()

    # 训练模型（使用默认参数）
    weights = train_fashion_model(fashion_mnist)

    print("\n" + "=" * 70)
    print("训练完成！")
    print("=" * 70)
    print("\n下一步:")
    print("  1. 运行 'python model_calls.py' 测试模型")
    print("  2. 运行 'python visualize_results.py' 生成可视化图表")
    print("=" * 70)


if __name__ == "__main__":
    main()