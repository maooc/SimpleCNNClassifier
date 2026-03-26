"""
SimpleCNN model implementation
Compatible with PyTorch 2.x, supports torch.compile
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SimpleCNN(nn.Module):
    """
    A simple CNN for image classification
    
    Architecture:
        - 4 Conv blocks (Conv2d -> ReLU -> MaxPool)
        - 2 Fully connected layers
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        image_size: int = 224,
        dropout: float = 0.5
    ):
        """
        Args:
            in_channels: Number of input channels (3 for RGB)
            num_classes: Number of output classes
            image_size: Input image size (assumes square images)
            dropout: Dropout probability
        """
        super(SimpleCNN, self).__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.image_size = image_size
        
        # Encoder (Convolutional layers)
        # Input: B x in_channels x image_size x image_size
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        # Output: B x 32 x (image_size/2) x (image_size/2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        # Output: B x 64 x (image_size/4) x (image_size/4)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        # Output: B x 128 x (image_size/8) x (image_size/8)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)
        # Output: B x 256 x (image_size/16) x (image_size/16)
        
        # Calculate flattened feature size
        self.feature_size = 256 * (image_size // 16) * (image_size // 16)
        
        # Classifier (Fully connected layers)
        self.fc1 = nn.Linear(self.feature_size, 512)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(512, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            Output tensor of shape (B, num_classes)
        """
        # Encoder
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Classifier
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    in_channels: int = 3,
    num_classes: int = 2,
    image_size: int = 224,
    dropout: float = 0.5,
    compile_model: bool = False,
    device: Optional[torch.device] = None
) -> nn.Module:
    """
    Create and initialize the SimpleCNN model
    
    Args:
        in_channels: Number of input channels
        num_classes: Number of output classes
        image_size: Input image size
        dropout: Dropout probability
        compile_model: Whether to use torch.compile (PyTorch 2.x)
        device: Device to move the model to
    
    Returns:
        Initialized model
    """
    model = SimpleCNN(
        in_channels=in_channels,
        num_classes=num_classes,
        image_size=image_size,
        dropout=dropout
    )
    
    # Move to device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Compile model if requested (PyTorch 2.x feature)
    if compile_model:
        if hasattr(torch, 'compile'):
            try:
                model = torch.compile(model)
                print(f"Model compiled with torch.compile")
            except Exception as e:
                print(f"Failed to compile model: {e}")
        else:
            print("torch.compile not available (requires PyTorch 2.x)")
    
    return model


# Legacy Net class for backward compatibility
class Net(SimpleCNN):
    """Legacy Net class, alias for SimpleCNN"""
    def __init__(self, in_channels: int = 3, out_features: int = 2):
        super().__init__(
            in_channels=in_channels,
            num_classes=out_features,
            image_size=224,
            dropout=0.5
        )


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = create_model(
        in_channels=3,
        num_classes=10,
        image_size=224,
        compile_model=False,
        device=device
    )
    
    print(f"Model parameters: {model.get_num_parameters():,}")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test with torch.compile if available
    if hasattr(torch, 'compile'):
        print("\nTesting with torch.compile...")
        compiled_model = create_model(
            in_channels=3,
            num_classes=10,
            image_size=224,
            compile_model=True,
            device=device
        )
        output_compiled = compiled_model(x)
        print(f"Compiled model output shape: {output_compiled.shape}")
