import torch.nn as nn

def conv_block(c_in, c_out, n_convs=3, activation=nn.ReLU, use_bn=False):
    layers = []
    ch = c_in
    for i in range(n_convs):
        layers.append(nn.Conv2d(ch, c_out, kernel_size=3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(c_out))
        layers.append(activation())
        ch = c_out
    layers.append(nn.MaxPool2d(2,2))
    return nn.Sequential(*layers)

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, activation=nn.ReLU, use_bn=False):
        super().__init__()
        self.body = conv_block(c_in, c_out, activation=activation, use_bn=use_bn)
        self.shortcut = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
            activation()
        )

    def forward(self, x):
        return self.body(x) + self.shortcut(x)

class CNN12(nn.Module):
    def __init__(self, channels=(64, 128, 256, 512), num_classes=10, init="glorot", activation=nn.ReLU, use_bn=False, residual=False):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            if residual:
                blocks.append(ResBlock(c_in, c_out, activation=activation, use_bn=use_bn))
            else:
                blocks.append(conv_block(c_in, c_out, activation=activation, use_bn=use_bn))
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

if __name__ == "__main__":
    from torchsummary import summary
    summary(CNN12(residual=True), (3, 32, 32), device="cpu")