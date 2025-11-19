"""
Advanced training script with logging and visualization.
Use this for your final model training to record all metrics.
"""

import os
import json
import torch
import torchvision
from datetime import datetime
from submission.fashion_model import Net
from submission.fashion_training import get_transforms
from submission import engine
from torch.optim.lr_scheduler import OneCycleLR
import matplotlib.pyplot as plt


class TrainingLogger:
    """Log training metrics and create plots"""
    
    def __init__(self, log_dir='logs'):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []
        self.learning_rates = []
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f'training_{timestamp}.json')
    
    def log_epoch(self, epoch, train_loss, val_loss, val_acc, lr):
        """Log metrics for one epoch"""
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.val_accs.append(val_acc)
        self.learning_rates.append(lr)
        
        print(f"Epoch [{epoch+1}]")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val Acc:    {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"  LR:         {lr:.6f}")
        print("-" * 60)
    
    def save_log(self, config, best_epoch, best_acc):
        """Save training log to JSON file"""
        log_data = {
            'config': config,
            'best_epoch': best_epoch,
            'best_val_acc': best_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'learning_rates': self.learning_rates
        }
        
        with open(self.log_file, 'w') as f:
            json.dump(log_data, f, indent=2)
        
        print(f"\nTraining log saved to {self.log_file}")
    
    def plot_metrics(self, save_path='training_curves.png'):
        """Create training curves plot"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss plot
        axes[0, 0].plot(epochs, self.train_losses, 'b-', label='Train', linewidth=2)
        axes[0, 0].plot(epochs, self.val_losses, 'r-', label='Validation', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[0, 1].plot(epochs, self.val_accs, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0.88, color='r', linestyle='--', label='Target (88%)')
        axes[0, 1].legend()
        
        # Learning rate plot
        axes[1, 0].plot(epochs, self.learning_rates, 'purple', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')
        
        # Overfitting detection plot
        gap = [abs(t - v) for t, v in zip(self.train_losses, self.val_losses)]
        axes[1, 1].plot(epochs, gap, 'orange', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss Gap (|Train - Val|)')
        axes[1, 1].set_title('Overfitting Indicator')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
        plt.close()


def train_with_logging(n_epochs=30, batch_size=64, learning_rate=0.001,
                      weight_decay=1e-4, dropout_rate=0.3):
    """
    Train model with detailed logging and visualization.
    
    This is the recommended way to train your final model.
    """
    print("="*70)
    print("TRAINING WITH LOGGING")
    print("="*70)
    
    # Configuration
    config = {
        'n_epochs': n_epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'dropout_rate': dropout_rate,
        'optimizer': 'AdamW',
        'scheduler': 'OneCycleLR',
        'augmentation': 'RandomRotation + RandomAffine'
    }
    
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load data
    print("Loading Fashion-MNIST dataset...")
    train_dataset = torchvision.datasets.FashionMNIST(
        root='./data',
        train=True,
        download=True,
        transform=get_transforms(mode='train')
    )
    
    # Split data
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Data loaders
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Initialize model
    model = Net(num_classes=10, dropout_rate=dropout_rate)
    model.to(device)
    
    num_params = model.get_num_params()
    print(f"Model parameters: {num_params:,}")
    if num_params > 100000:
        print("WARNING: Model exceeds 100K parameter limit!")
    print()
    
    # Loss and optimizer
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=n_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy='cos'
    )
    
    # Training logger
    logger = TrainingLogger()
    
    # Training loop
    best_val_acc = 0.0
    best_epoch = 0
    patience = 7
    patience_counter = 0
    
    print("Starting training...")
    print("="*70)
    
    for epoch in range(n_epochs):
        # Train
        train_loss = engine.train(model, train_loader, criterion, 
                                 optimizer, device, scheduler)
        
        # Validate
        val_loss, val_acc = engine.eval(model, val_loader, criterion, device)
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log metrics
        logger.log_epoch(epoch, train_loss, val_loss, val_acc, current_lr)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            print(f"  ✓ New best validation accuracy: {best_val_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED")
    print("="*70)
    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch + 1}")
    print(f"Total epochs trained: {epoch + 1}")
    
    # Save logs and plots
    logger.save_log(config, best_epoch, best_val_acc)
    logger.plot_metrics()
    
    # Save model
    model_path = 'submission/model_weights.pth'
    torch.save(best_model_state, model_path)
    print(f"\nModel saved to {model_path}")
    
    return best_model_state, logger


if __name__ == "__main__":
    # Train with default hyperparameters
    model_weights, logger = train_with_logging(
        n_epochs=30,
        batch_size=128,
        learning_rate=0.001,
        weight_decay=1e-4,
        dropout_rate=0.3
    )
    
    print("\n" + "="*70)
    print("Next steps:")
    print("  1. Run: uv run model_calls.py (to test your model)")
    print("  2. Run: uv run visualize_results.py (to create report plots)")
    print("="*70)
