import torch
import torch.nn as nn


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)         
        w = self.fc(w).view(b, c, 1, 1) 
        return x * w
    
class Model(nn.Module):
    def __init__(self, num_classes=4, dropout_p=0.3):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(16)
        self.se1   = SEBlock(16)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        self.se2   = SEBlock(32)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(64)
        self.se3   = SEBlock(64)

        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4   = nn.BatchNorm2d(128)
        self.se4   = SEBlock(128)

        self.pool = nn.MaxPool2d(2, 2)
        self.act  = nn.ELU(inplace=True)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)

        self.dropout = nn.Dropout(dropout_p)
        self.fc1 = nn.Linear(256, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.se1(x)
        x = self.pool(x)

        x = self.act(self.bn2(self.conv2(x)))
        x = self.se2(x)
        x = self.pool(x)

        x = self.act(self.bn3(self.conv3(x)))
        x = self.se3(x)
        x = self.pool(x)

        x = self.act(self.bn4(self.conv4(x)))
        x = self.se4(x)
        x = self.pool(x)

        avg = self.avgpool(x)
        mx  = self.maxpool(x)

        x = torch.cat([avg, mx], dim=1).flatten(1)
        x = self.act(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)
if __name__ == "__main__":
    import torchinfo

    torchinfo.summary(Model(), input_size=(1, 3, 224, 224))
