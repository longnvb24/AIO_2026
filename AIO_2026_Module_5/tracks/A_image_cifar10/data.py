from pathlib import Path

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Shared data folder for every track: tracks/data/
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Per-channel mean and std of the CIFAR-10 training set (lesson 04, quiz question 2)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_loaders(batch_size=64, z_score=False, data_augmentation=False):
    if z_score:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
        ])
    else:
        transform = transforms.ToTensor()

    if data_augmentation:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transform
        ])
    else:
        train_transform = transform

    train_set = datasets.CIFAR10(root=DATA_DIR, train=True,  download=True, transform=train_transform)
    test_set  = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
