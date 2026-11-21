import torch.nn as nn

def conv_block(c_in, c_out, n_convs=3):
    layers = []
    ch = c_in
    for i in range(n_convs):
        layers.append(nn.Conv2d(ch, c_out, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
        ch = c_out
    layers.append(nn.MaxPool2d(2,2))
    return nn.Sequential(*layers)

class CNN12(nn.Module):
    def __init__(self, channels=(64, 128, 256, 512), num_classes=10):
        super().__init__()
        blocks, c_in = [], 3
        for c_out in channels:
            blocks.append(conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        size = 32 // 2 ** len(channels)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1]*size*size, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    from torchsummary import summary
    summary(CNN12(), (3, 32, 32), device="cpu")