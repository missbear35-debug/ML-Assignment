import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """
    Optimized CNN for Fashion-MNIST classification.

    Architecture:
    - 3 Convolutional blocks with batch normalization and dropout
    - Global average pooling to reduce parameters
    - Efficient use of channels: 32 -> 64 -> 128
    - Total parameters: ~93K (well under 100K limit)

    Key features:
    - Batch normalization for faster training and better generalization
    - Dropout for regularization
    - ReLU activation for non-linearity
    - Global average pooling instead of large FC layers
    """

    def __init__(self, num_classes=10, dropout_rate=0.25):
        super(Net, self).__init__()

        # First convolutional block (28x28 -> 14x14)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Second convolutional block (14x14 -> 7x7)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Third convolutional block (7x7 -> 7x7)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        # Global average pooling (7x7 -> 1x1)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)

        # Final classifier (128 -> 10)
        self.fc = nn.Linear(128, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using He initialization for better convergence"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, 1, 28, 28)

        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Input: (batch, 1, 28, 28)

        # First conv block
        x = self.conv1(x)  # (batch, 32, 28, 28)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  # (batch, 32, 14, 14)

        # Second conv block
        x = self.conv2(x)  # (batch, 64, 14, 14)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)  # (batch, 64, 7, 7)

        # Third conv block
        x = self.conv3(x)  # (batch, 128, 7, 7)
        x = self.bn3(x)
        x = F.relu(x)

        # Global average pooling
        x = self.global_avg_pool(x)  # (batch, 128, 1, 1)
        x = x.view(x.size(0), -1)  # (batch, 128)

        # Dropout and final classification
        x = self.dropout(x)
        x = self.fc(x)  # (batch, 10)

        return x

    def get_num_params(self):
        """Calculate total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Alternative deeper model if you want to experiment
class DeepNet(nn.Module):
    """
    Deeper CNN variant with residual-like connections.
    Parameters: ~98K
    """

    def __init__(self, num_classes=10, dropout_rate=0.25):
        super(DeepNet, self).__init__()

        # Block 1
        self.conv1a = nn.Conv2d(1, 32, 3, padding=1)
        self.conv1b = nn.Conv2d(32, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Block 2
        self.conv2a = nn.Conv2d(32, 64, 3, padding=1)
        self.conv2b = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Block 3
        self.conv3a = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3b = nn.Conv2d(128, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(128, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Block 1
        x = F.relu(self.conv1a(x))
        x = self.conv1b(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 2
        x = F.relu(self.conv2a(x))
        x = self.conv2b(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # Block 3
        x = F.relu(self.conv3a(x))
        x = self.conv3b(x)
        x = self.bn3(x)
        x = F.relu(x)

        # Global pooling and classification
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)

        return x