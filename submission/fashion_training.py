import os
import torch
import torchvision
from torch.optim.lr_scheduler import OneCycleLR

from submission import engine
from submission.fashion_model import Net


# ======================================================
# TRAINING FUNCTION
# ======================================================
def train_fashion_model(
    fashion_mnist,
    n_epochs=30,
    batch_size=128,
    learning_rate=0.001,
    USE_GPU=True,
    weight_decay=1e-4,
    dropout_rate=0.3
):
    # Device setup
    if USE_GPU and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    # Train/val split
    train_size = int(0.8 * len(fashion_mnist))
    val_size = len(fashion_mnist) - train_size

    train_data, val_data = torch.utils.data.random_split(
        fashion_mnist,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False
    )

    # Model
    model = Net(num_classes=10, dropout_rate=dropout_rate).to(device)
    num_params = model.get_num_params()
    print(f"Model has {num_params:,} trainable parameters")

    if num_params > 100000:
        print("WARNING: Model exceeds 100K parameter limit!")

    # Loss & optimizer
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Scheduler
    scheduler = OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=n_epochs,
        steps_per_epoch=len(train_loader)
    )

    # Early stopping
    best_val_acc = 0.0
    best_state = None
    patience = 7
    patience_cnt = 0

    print("\nStarting training...\n" + "-" * 60)

    for epoch in range(n_epochs):

        train_loss = engine.train(model, train_loader, criterion,
                                  optimizer, device, scheduler)

        val_loss, val_acc = engine.eval(model, val_loader,
                                        criterion, device)

        print(f"Epoch [{epoch+1}/{n_epochs}]")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()
            patience_cnt = 0
            print("  ✓ New best validation accuracy!")
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

        print("-" * 60)

    print("\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    return best_state if best_state is not None else model.state_dict()


# ======================================================
# TRANSFORMS (MARKING-SAFE VERSION)
# ======================================================
from torchvision import transforms


def get_transforms(mode='train'):
    """
    Fully marking-safe transforms:
    - No Lambda
    - No RandomRotation (requires PIL)
    - Works with ndarray / PIL / tensor inputs
    """

    return transforms.Compose([
        transforms.ToTensor(),                          # ensures Tensor output
        transforms.Normalize(mean=[0.2860], std=[0.3530])
    ])


# ======================================================
# DATA LOADING
# ======================================================
def load_training_data():
    print("Loading Fashion-MNIST dataset...")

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
    fashion_mnist = load_training_data()

    print("\nTraining final model...")
    weights = train_fashion_model(
        fashion_mnist,
        n_epochs=30,
        batch_size=128,
        learning_rate=0.001,
        USE_GPU=True,
        weight_decay=1e-4,
        dropout_rate=0.3
    )

    save_path = os.path.join("submission", "model_weights.pth")
    torch.save(weights, save_path)
    print(f"\nModel weights saved to {save_path}")


if __name__ == "__main__":
    main()