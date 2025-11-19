"""
Visualization and analysis tools for Fashion-MNIST model training.

Use this to create plots for your report.
"""

import torch
import torchvision
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from submission.fashion_model import Net
from submission.fashion_training import get_transforms


class TrainingVisualizer:
    """Helper class for creating training visualizations"""
    
    def __init__(self):
        self.classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                       'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    def plot_training_history(self, train_losses, val_losses, val_accs, save_path='training_history.png'):
        """
        Plot training and validation metrics.
        
        Args:
            train_losses: List of training losses per epoch
            val_losses: List of validation losses per epoch
            val_accs: List of validation accuracies per epoch
            save_path: Path to save the figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = range(1, len(train_losses) + 1)
        
        # Loss plot
        ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Accuracy plot
        ax2.plot(epochs, val_accs, 'g-', label='Validation Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path='confusion_matrix.png'):
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the figure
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
        print(f"Confusion matrix saved to {save_path}")
        plt.close()
    
    def plot_class_accuracy(self, y_true, y_pred, save_path='class_accuracy.png'):
        """
        Plot per-class accuracy.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the figure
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
        
        # Add value labels on bars
        for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class accuracy plot saved to {save_path}")
        plt.close()
    
    def plot_sample_predictions(self, model, dataset, num_samples=20, 
                                save_path='sample_predictions.png'):
        """
        Plot sample predictions with correct/incorrect labels.
        
        Args:
            model: Trained model
            dataset: Test dataset
            num_samples: Number of samples to display
            save_path: Path to save the figure
        """
        model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        # Get random samples
        indices = np.random.choice(len(dataset), num_samples, replace=False)
        
        fig, axes = plt.subplots(4, 5, figsize=(15, 12))
        axes = axes.ravel()
        
        with torch.no_grad():
            for idx, ax in zip(indices, axes):
                image, true_label = dataset[idx]
                
                # Predict
                image_tensor = image.unsqueeze(0).to(device)
                output = model(image_tensor)
                pred_label = output.argmax(dim=1).item()
                
                # Plot
                if image.shape[0] == 1:  # Grayscale
                    img_display = image.squeeze().cpu().numpy()
                else:
                    img_display = image.permute(1, 2, 0).cpu().numpy()
                
                ax.imshow(img_display, cmap='gray')
                
                # Color based on correctness
                color = 'green' if pred_label == true_label else 'red'
                ax.set_title(f'True: {self.classes[true_label]}\n'
                           f'Pred: {self.classes[pred_label]}',
                           color=color, fontsize=9)
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample predictions saved to {save_path}")
        plt.close()
    
    def print_classification_report(self, y_true, y_pred):
        """Print detailed classification report"""
        print("\n" + "="*70)
        print("CLASSIFICATION REPORT")
        print("="*70)
        print(classification_report(y_true, y_pred, target_names=self.classes))
    
    def analyze_errors(self, y_true, y_pred, top_k=5):
        """
        Analyze most common misclassifications.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            top_k: Number of top errors to show
        """
        cm = confusion_matrix(y_true, y_pred)
        
        # Find off-diagonal elements (errors)
        errors = []
        for i in range(len(cm)):
            for j in range(len(cm)):
                if i != j and cm[i][j] > 0:
                    errors.append((cm[i][j], i, j))
        
        # Sort by frequency
        errors.sort(reverse=True)
        
        print("\n" + "="*70)
        print(f"TOP {top_k} MISCLASSIFICATIONS")
        print("="*70)
        print(f"{'Count':<8} {'True Class':<20} {'Predicted As':<20}")
        print("-"*70)
        
        for count, true_idx, pred_idx in errors[:top_k]:
            print(f"{count:<8} {self.classes[true_idx]:<20} {self.classes[pred_idx]:<20}")
        print("="*70 + "\n")


def evaluate_model_on_test_set(model_path='submission/model_weights.pth', 
                               visualize=True):
    """
    Evaluate trained model on test set and create visualizations.
    
    Args:
        model_path: Path to saved model weights
        visualize: Whether to create visualization plots
    """
    print("Loading model and test data...")
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Load test data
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
    
    # Evaluate
    print("Evaluating on test set...")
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
    
    # Calculate accuracy
    accuracy = (y_true == y_pred).mean()
    print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Create visualizations
    if visualize:
        print("\nCreating visualizations...")
        viz = TrainingVisualizer()
        
        viz.plot_confusion_matrix(y_true, y_pred)
        viz.plot_class_accuracy(y_true, y_pred)
        viz.plot_sample_predictions(model, test_dataset)
        viz.print_classification_report(y_true, y_pred)
        viz.analyze_errors(y_true, y_pred)
        
        print("\nAll visualizations created successfully!")
    
    return accuracy, y_true, y_pred


if __name__ == "__main__":
    # Evaluate model and create visualizations
    evaluate_model_on_test_set()
