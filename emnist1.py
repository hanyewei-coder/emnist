import argparse
import os
import time
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import EMNIST


def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def get_dataloaders(batch_size=128, data_root='./data'):
    # EMNIST images are gray-scale 28x28
    train_transform = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = EMNIST(root=data_root, split='letters', train=True, download=True, transform=train_transform)
    test_set = EMNIST(root=data_root, split='letters', train=False, download=True, transform=test_transform)

    # EMNIST 'letters' labels are 1..26; subtract 1 to make them 0..25 for convenience
    train_set.targets = train_set.targets - 1
    test_set.targets = test_set.targets - 1

    # Use num_workers=0 on Windows to avoid multiprocessing issues
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


def evaluate(model, device, loader):
    model.eval()
    correct = 0
    total = 0
    loss_fn = nn.CrossEntropyLoss()
    running_loss = 0.0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs, y)
            running_loss += loss.item() * X.size(0)
            _, preds = outputs.max(1)
            correct += (preds == y).sum().item()
            total += X.size(0)
    acc = 100.0 * correct / total
    avg_loss = running_loss / total
    return acc, avg_loss


def train(args):
    seed_all()
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    print('Using device:', device)

    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size, data_root=args.data_root)

    num_classes = 26
    model = SimpleCNN(num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    acc_history = []
    train_acc_history = []
    epochs_list = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        steps = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = loss_fn(outputs, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = outputs.max(1)
            correct_train += (preds == y).sum().item()
            total_train += X.size(0)
            steps += 1
        avg_train_loss = running_loss / max(1, steps)
        train_acc = 100.0 * correct_train / max(1, total_train)

        test_acc, test_loss = evaluate(model, device, test_loader)
        acc_history.append(test_acc)
        train_acc_history.append(train_acc)
        epochs_list.append(epoch)
        elapsed = time.time() - start_time
        print(f'Epoch {epoch}/{args.epochs} | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | Time: {elapsed:.1f}s')

        scheduler.step()

        # Save best
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), os.path.join(args.work_dir, 'best_model.pt'))

        # Early stop if we reached target
        if test_acc >= args.target_acc:
            print(f'Reached target accuracy {args.target_acc}% at epoch {epoch}')
            break

    # final evaluate and plotting
    final_acc, _ = evaluate(model, device, test_loader)
    print(f'Final test accuracy: {final_acc:.2f}%')

    # plot accuracy curve
    plt.figure(figsize=(7, 4))
    # Plot against explicit epoch numbers so the curve shows all recorded epochs
    if len(epochs_list) == 0:
        # nothing recorded, fall back to simple range
        epochs_list = list(range(1, len(acc_history) + 1))
    plt.plot(epochs_list, acc_history, marker='o', label='Test Acc')
    plt.plot(epochs_list, train_acc_history, marker='x', label='Train Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('EMNIST Accuracy per Epoch')
    plt.grid(True)
    plt.legend()
    out_path = os.path.join(args.work_dir, 'accuracy.png')
    plt.tight_layout()
    plt.savefig(out_path)
    print('Saved accuracy plot to', out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=str, default='./data', help='where to store EMNIST data')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--work-dir', type=str, default='.', help='directory to save model and plots')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--target-acc', type=float, default=85.0, help='stop when test acc reaches this')
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    train(args)


if __name__ == '__main__':
    main()
