import torch.nn as nn

def conv_block(c_in, c_out, n_convs=3, activation=nn.ReLU, use_bn=False, dropout=0.0):
    layers = []
    ch = c_in
    for i in range(n_convs):
        layers.append(nn.Conv2d(ch, c_out, kernel_size=3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(c_out))
        layers.append(activation())
        ch = c_out
    layers.append(nn.MaxPool2d(2,2))
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, activation=nn.ReLU, use_bn=False, dropout=0.0):
        super().__init__()
        self.body = conv_block(c_in, c_out, activation=activation, use_bn=use_bn, dropout=dropout)
        self.shortcut = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
            activation()
        )

    def forward(self, x):
        return self.body(x) + self.shortcut(x)

class CNN12(nn.Module):
    def __init__(self, channels=(64, 128, 256, 512), num_classes=10, init="glorot", activation=nn.ReLU, use_bn=False, residual=False, dropout=0.0):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            if residual:
                blocks.append(ResBlock(c_in, c_out, activation=activation, use_bn=use_bn, dropout=dropout))
            else:
                blocks.append(conv_block(c_in, c_out, activation=activation, use_bn=use_bn, dropout=dropout))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        size = 32 // 2 ** len(channels)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1]*size*size, 512),
            activation(),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                if init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "glorot":
                    nn.init.xavier_uniform_(m.weight)
                else:
                    raise ValueError(f"init must be 'glorot' or 'he', got {init!r}")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class LeNetClassifier(nn.Module):

    def __init__(self, num_classes, in_channels=1, img_size=28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5, padding="same")
        self.avg_pool_1 = nn.AvgPool2d(kernel_size=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.avg_pool_2 = nn.AvgPool2d(kernel_size=2)
        self.flatten = nn.Flatten()

        # Spatial size after the feature extractor: same conv -> /2 -> -4 -> /2
        size = ((img_size // 2) - 4) // 2  # 28 -> 5, 150 -> 35
        self.fc_1 = nn.Linear(16 * size * size, 120)
        self.fc_2 = nn.Linear(120, 84)
        self.fc_3 = nn.Linear(84, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.avg_pool_1(self.relu(self.conv1(x)))
        x = self.avg_pool_2(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc_1(x))
        x = self.relu(self.fc_2(x))
        return self.fc_3(x)  # logits, no activation (CrossEntropyLoss applies softmax)


if __name__ == "__main__":
    from torchsummary import summary
    summary(CNN12(residual=True), (3, 32, 32), device="cpu")
    summary(LeNetClassifier(num_classes=10), (1, 28, 28), device="cpu")
    summary(LeNetClassifier(num_classes=5, in_channels=3, img_size=150), (3, 150, 150), device="cpu")