"""
Training and evaluation engine with learning rate scheduling support.
"""
from tqdm import tqdm
import numpy as np
import torch


def train(model, data_loader, criterion, optimizer, device, scheduler=None):
    """
    Train the model for one epoch.

    Args:
        model: Neural network model
        data_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        scheduler: Optional learning rate scheduler (OneCycleLR)

    Returns:
        avg_loss: Average training loss for the epoch
    """
    model.to(device)
    model.train()

    epoch_loss = 0.0
    for inputs, labels in tqdm(data_loader, desc='Training', leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Step scheduler if using OneCycleLR (per-batch scheduling)
        if scheduler is not None:
            scheduler.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(data_loader)
    return avg_loss


def eval(model, data_loader, criterion, device):
    """
    Evaluate the model.

    Args:
        model: Neural network model
        data_loader: Validation/test data loader
        criterion: Loss function
        device: Device to evaluate on

    Returns:
        avg_loss: Average validation loss
        accuracy: Classification accuracy
    """
    model.to(device)
    model.eval()

    targets = []
    predictions = []
    total_loss = 0.0

    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc='Evaluating', leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, predicted = torch.max(outputs.data, 1)

            targets.extend(labels.cpu().numpy())
            predictions.extend(predicted.cpu().numpy())
            total_loss += loss.item()

    accuracy = float((np.array(predictions) == np.array(targets)).mean())
    avg_loss = float(total_loss / len(data_loader))
    return avg_loss, accuracy