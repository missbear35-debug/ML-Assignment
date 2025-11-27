"""
Fashion-MNIST Training Module

This module provides training utilities for Fashion-MNIST classification,
including model training, cross-validation, and logging functionality.
"""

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

# Ensure submission module is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from submission import engine
from submission.fashion_model import Net


class TrainingLogger:
    """Logger for recording training metrics to JSON file."""

    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        self.train_losses = []
        self.val_losses = []
        self.val_accs = []
        self.learning_rates = []

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f'training_{timestamp}.json')
        print(f"Log file: {self.log_file}\n")

    def log_epoch(self, train_loss, val_loss, val_acc, lr):
        """Record metrics for a single epoch."""
        self.train_losses.append(float(train_loss))
        self.val_losses.append(float(val_loss))
        self.val_accs.append(float(val_acc))
        self.learning_rates.append(float(lr))

    def save_log(self, config, best_epoch, best_acc, total_epochs):
        """Save complete training log to JSON file."""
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
            'total_epochs_trained': total_epochs,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'learning_rates': self.learning_rates
        }

        with open(self.log_file, 'w') as f:
            json.dump(log_data, f, indent=2)

        print(f"Training log saved: {self.log_file}")
        return self.log_file


class Config:
    """Hyperparameter configuration for training."""

    # Training configuration
    n_epochs = 80
    batch_size = 64
    learning_rate = 0.0015
    weight_decay = 0.0002
    dropout_rate = 0.3

    # Optimizer and scheduler
    optimizer_name = 'AdamW'
    scheduler_name = 'OneCycleLR'
    pct_start = 0.3

    # Regularization
    label_smoothing = 0.1

    # Early stopping
    patience = 12

    # Random seed
    seed = 3

    # Device
    use_gpu = True

    def print_config(self):
        """Print all hyperparameters."""
        print("Training Configuration:")
        print(f"  Epochs:          {self.n_epochs}")
        print(f"  Batch size:      {self.batch_size}")
        print(f"  Learning rate:   {self.learning_rate}")
        print(f"  Weight decay:    {self.weight_decay}")
        print(f"  Dropout rate:    {self.dropout_rate}")
        print(f"  Label smoothing: {self.label_smoothing}")
        print(f"  Optimizer:       {self.optimizer_name}")
        print(f"  Scheduler:       {self.scheduler_name}")
        print(f"  Patience:        {self.patience}")
        print(f"  Seed:            {self.seed}\n")


def set_seed(seed):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def cross_validate(k_folds=5, n_epochs=20, batch_size=128, learning_rate=0.001,
                   weight_decay=1e-4, dropout_rate=0.3):
    """
    Perform k-fold cross-validation for hyperparameter tuning.

    Args:
        k_folds: Number of folds for cross-validation
        n_epochs: Number of training epochs per fold
        batch_size: Batch size for training
        learning_rate: Learning rate
        weight_decay: Weight decay for regularization
        dropout_rate: Dropout rate

    Returns:
        mean_acc: Mean validation accuracy across all folds
        std_acc: Standard deviation of validation accuracy
    """
    print(f"K-Fold Cross Validation (K={k_folds})")
    print(f"  Epochs per fold: {n_epochs}")
    print(f"  Batch size:      {batch_size}")
    print(f"  Learning rate:   {learning_rate}")
    print(f"  Weight decay:    {weight_decay}")
    print(f"  Dropout rate:    {dropout_rate}\n")

    set_seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    dataset = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=get_transforms(mode='train')
    )

    fold_size = len(dataset) // k_folds
    fold_accuracies = []

    for fold in range(k_folds):
        print(f"Fold {fold + 1}/{k_folds}...", end=" ", flush=True)

        val_start = fold * fold_size
        val_end = val_start + fold_size if fold < k_folds - 1 else len(dataset)

        all_indices = list(range(len(dataset)))
        val_indices = all_indices[val_start:val_end]
        train_indices = all_indices[:val_start] + all_indices[val_end:]

        train_subset = torch.utils.data.Subset(dataset, train_indices)
        val_subset = torch.utils.data.Subset(dataset, val_indices)

        train_loader = torch.utils.data.DataLoader(
            train_subset, batch_size=batch_size, shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_subset, batch_size=batch_size, shuffle=False
        )

        model = Net(num_classes=10, dropout_rate=dropout_rate).to(device)
        criterion = torch.nn.CrossEntropyLoss().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = OneCycleLR(
            optimizer, max_lr=learning_rate, epochs=n_epochs,
            steps_per_epoch=len(train_loader), pct_start=0.3
        )

        best_val_acc = 0.0
        for epoch in range(n_epochs):
            train_loss = engine.train(model, train_loader, criterion,
                                      optimizer, device, scheduler)
            val_loss, val_acc = engine.eval(model, val_loader, criterion, device)
            if val_acc > best_val_acc:
                best_val_acc = val_acc

        fold_accuracies.append(best_val_acc)
        print(f"Acc: {best_val_acc:.4f}")

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)

    print(f"\nCross-Validation Results:")
    print(f"  Fold Accuracies: {[f'{acc:.4f}' for acc in fold_accuracies]}")
    print(f"  Mean Accuracy:   {mean_acc:.4f} (+/- {std_acc:.4f})")
    print(f"  95% CI:          [{mean_acc - 1.96*std_acc:.4f}, {mean_acc + 1.96*std_acc:.4f}]\n")

    return mean_acc, std_acc


def train_fashion_model(
        fashion_mnist,
        n_epochs=80,
        batch_size=128,
        learning_rate=0.0015,
        USE_GPU=True,
        weight_decay=0.0002,
        dropout_rate=0.3
):
    """
    Train Fashion-MNIST classification model with logging.

    Args:
        fashion_mnist: Training dataset
        n_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        USE_GPU: Whether to use GPU
        weight_decay: Weight decay
        dropout_rate: Dropout rate

    Returns:
        best_state: Best model weights (state_dict)
    """
    # Create config object
    config = Config()
    config.n_epochs = n_epochs
    config.batch_size = batch_size
    config.learning_rate = learning_rate
    config.use_gpu = USE_GPU
    config.weight_decay = weight_decay
    config.dropout_rate = dropout_rate

    set_seed(config.seed)
    config.print_config()

    logger = TrainingLogger()

    # Device setup
    if config.use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using device: GPU - {torch.cuda.get_device_name(0)}\n")
    else:
        device = torch.device('cpu')
        print(f"Using device: CPU\n")

    # Train/val split
    train_size = int(0.8 * len(fashion_mnist))
    val_size = len(fashion_mnist) - train_size

    generator = torch.Generator().manual_seed(config.seed)
    train_data, val_data = torch.utils.data.random_split(
        fashion_mnist, [train_size, val_size], generator=generator
    )

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=config.batch_size, shuffle=True, generator=generator
    )
    val_loader = torch.utils.data.DataLoader(
        val_data, batch_size=config.batch_size, shuffle=False
    )

    # Model
    model = Net(num_classes=10, dropout_rate=config.dropout_rate).to(device)
    num_params = model.get_num_params()
    print(f"Model parameters: {num_params:,}")

    if num_params > 100000:
        print("WARNING: Model exceeds 100K parameter limit!")
    else:
        print(f"Parameter budget remaining: {100000 - num_params:,}\n")

    # Loss & optimizer
    criterion = torch.nn.CrossEntropyLoss(
        label_smoothing=config.label_smoothing
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        epochs=config.n_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=config.pct_start
    )

    save_path = os.path.join(os.path.dirname(__file__), "model_weights.pth")

    # Early stopping
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    patience_cnt = 0

    print("Starting training...\n")

    for epoch in range(config.n_epochs):
        train_loss = engine.train(model, train_loader, criterion,
                                  optimizer, device, scheduler)
        val_loss, val_acc = engine.eval(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]['lr']
        logger.log_epoch(train_loss, val_loss, val_acc, current_lr)

        # Print epoch summary
        status = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = model.state_dict()
            patience_cnt = 0
            torch.save(best_state, save_path)
            status = " [BEST]"
        else:
            patience_cnt += 1

        print(f"Epoch [{epoch + 1:3d}/{config.n_epochs}] "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} ({val_acc * 100:.2f}%) | "
              f"LR: {current_lr:.6f}{status}")

        if patience_cnt >= config.patience:
            print(f"\nEarly stopping at epoch {epoch + 1} (patience={config.patience})")
            logger.save_log(config, best_epoch, best_val_acc, epoch + 1)
            break
    else:
        logger.save_log(config, best_epoch, best_val_acc, config.n_epochs)

    print(f"\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)")
    print(f"Best epoch: {best_epoch + 1}")
    print(f"Model saved to: {save_path}")

    return best_state if best_state is not None else model.state_dict()


def get_transforms(mode='train'):
    """
    Get image transforms for training or evaluation.

    Marking-safe version using only ToTensor and Normalize.
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.2860], std=[0.3530])
    ])


def load_training_data():
    """Load Fashion-MNIST training dataset."""
    print("Loading Fashion-MNIST dataset...")

    dataset = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True
    )

    dataset.transform = get_transforms(mode='train')
    return dataset


def main():
    """Main training entry point."""
    fashion_mnist = load_training_data()
    weights = train_fashion_model(fashion_mnist)

    print("\nNext steps:")
    print("  1. Run 'python model_calls.py' to test the model")
    print("  2. Run 'python visualize_results.py' to generate plots")


if __name__ == "__main__":
    main()