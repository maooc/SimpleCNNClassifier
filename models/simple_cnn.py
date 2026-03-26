import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNNExample(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels, out_channels=4, kernel_size=(5, 5), padding=2
        )
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(
            in_channels=4, out_channels=8, kernel_size=(5, 5), padding=2
        )
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(
            in_channels=8, out_channels=8, kernel_size=(5, 5), padding=2
        )
        self.pool3 = nn.MaxPool2d(2, 2)
        self.hidden = nn.Linear(in_features=8 * 28 * 28, out_features=50)
        self.final = nn.Linear(in_features=50, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.pool3(x)

        x = x.view(-1, 8 * 28 * 28)
        x = self.hidden(x)
        x = F.relu(x)
        x = self.final(x)

        return x


class SimpleCNN(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels, out_channels=32, kernel_size=(3, 3), padding=1
        )
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(
            in_channels=32, out_channels=64, kernel_size=(3, 3), padding=1
        )
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(
            in_channels=64, out_channels=128, kernel_size=(3, 3), padding=1
        )
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Conv2d(
            in_channels=128, out_channels=256, kernel_size=(3, 3), padding=1
        )
        self.pool4 = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(256 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.pool3(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.pool4(x)

        x = x.view(-1, 256 * 14 * 14)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
