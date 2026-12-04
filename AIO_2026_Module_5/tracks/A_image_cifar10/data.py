from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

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

def get_cifar10_splits(batch_size=64, valid_size=5000, seed=42,
                       z_score=True, crop_flip=False, random_erasing=False):
    """Train / valid / test loaders for lesson 08.

    The 50,000 training images are split into train (45,000) and valid (5,000) with a fixed seed.
    Augmentation is applied to the train split only; valid and test use eval_transform.
    """
    # 1. Transforms
    normalize = [transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)] if z_score else []

    eval_transform = transforms.Compose([transforms.ToTensor(), *normalize])

    train_steps = []
    if crop_flip:   # works on PIL images, so before ToTensor
        train_steps += [transforms.RandomCrop(32, padding=2),
                        transforms.RandomHorizontalFlip()]
    train_steps += [transforms.ToTensor(), *normalize]
    if random_erasing:      # works on tensors, so after ToTensor
        train_steps.append(transforms.RandomErasing(p=0.75, scale=(0.01, 0.3),
                                                    ratio=(1.0, 1.0), value=0))
    train_transform = transforms.Compose(train_steps)

    # 2. Split indices with a fixed seed
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(50000, generator=g)
    valid_idx, train_idx = perm[:valid_size].tolist(), perm[valid_size:].tolist()

    # 3. Base dataset created twice so each split keeps its own transform
    train_data = Subset(datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_transform), train_idx)
    valid_data = Subset(datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=eval_transform), valid_idx)
    test_data = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=eval_transform)

    # 4. Loaders: only train is shuffled
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader, test_loader
