"""Shared training and evaluation loops for every track.

Moved unchanged from 02_From_MLP_to_CNN (CIFAR10_CNN_pooling.ipynb).
Usage from a notebook inside a track folder:

    import sys; sys.path.append("..")
    from common.train import train_one_epoch, evaluate
"""
import torch
import json
from pathlib import Path


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)  # forward
        loss = criterion(logits, labels) # compute loss

        optimizer.zero_grad()   # clear gradient
        loss.backward()         # backprop
        optimizer.step()        # update params

        total_loss += loss.item() * images.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        n += images.size(0)
    return total_loss / n, correct / n


def evaluate(model, loader, criterion, device):
    model.eval()                                   # evaluation mode
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():                          # no gradient tracking
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            n += images.size(0)
    return total_loss / n, correct / n

def fit(model, train_loader, test_loader, criterion, optimizer, device, epochs=20,
        scheduler=None, verbose=False):
    """Train for `epochs` epochs. Pass the validation loader as `test_loader` when tuning.

    If a scheduler is given, it steps once per epoch, after evaluation.
    Each history row also records the learning rate used in that epoch.
    """
    history = []
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]          # lr used during this epoch
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        if scheduler is not None:
            scheduler.step()                          # once per epoch, after training
        history.append({"epoch": epoch, "lr": lr, "train_acc": tr_acc, "test_acc": te_acc,
                        "train_loss": tr_loss, "test_loss": te_loss})
        if verbose:
            print(f"epoch {epoch:2d} | lr {lr:.2e} | train loss {tr_loss:.4f} acc {tr_acc:.4f}"
                  f" | eval loss {te_loss:.4f} acc {te_acc:.4f}")
    return history

def save_history(history, name):
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)          # create results/ if it doesn't exist

    with open(results_dir / f"{name}.json", "w") as f:
        json.dump(history, f, indent=2)

def load_history(name):
    with open(f"results/{name}.json") as f:
        history = json.load(f)
    return history