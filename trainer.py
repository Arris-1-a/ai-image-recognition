"""Model training script for custom object detection."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    model_path: str = "models/best_detector.pth"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class SimpleDetector(nn.Module):
    """Lightweight detector for demonstration — replace with YOLOv8/YOLOv5 in production."""

    def __init__(self, num_classes: int = 80):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.class_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.class_head(self.features(x))


def train(model: nn.Module, train_loader: DataLoader, config: TrainConfig) -> nn.Module:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate,
                           weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    model = model.to(config.device)
    best_acc = 0.0

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        correct = total = 0

        for images, targets in train_loader:
            images, targets = images.to(config.device), targets.to(config.device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        scheduler.step()
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100.0 * correct / total
        logger.info(f"Epoch {epoch+1}/{config.epochs} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%")

        if epoch_acc > best_acc:
            best_acc = epoch_acc
            Path(config.model_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'accuracy': epoch_acc,
            }, config.model_path)
            logger.info(f"  Best model saved → {config.model_path}")

    logger.info(f"Training complete. Best accuracy: {best_acc:.2f}%")
    return model


def evaluate(model: nn.Module, test_loader: DataLoader, device: str) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, targets in test_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    acc = 100.0 * correct / total
    logger.info(f"Evaluation accuracy: {acc:.2f}%")
    return acc
