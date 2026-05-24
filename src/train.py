"""Training pipeline for Chinese lip-reading model."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import time
import logging
from tqdm import tqdm

from config import (
    EPOCHS, LEARNING_RATE, BATCH_SIZE, CHECKPOINTS_DIR,
    MODELS_DIR, LOG_DIR, DEVICE, WORD_LIST, AUGMENT_EPOCHS,
    WEIGHT_DECAY, LABEL_SMOOTHING
)
from src.model import LipReadingModel, count_parameters

logger = logging.getLogger(__name__)


class LabelSmoothingCE(nn.Module):
    """Cross-entropy with label smoothing."""
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        n_classes = pred.size(1)
        with torch.no_grad():
            smoothed = torch.full_like(pred, self.smoothing / (n_classes - 1))
            smoothed.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        log_probs = torch.log_softmax(pred, dim=1)
        return -(smoothed * log_probs).sum(dim=1).mean()


class Trainer:
    """Handles model training and validation."""

    def __init__(self, model, train_loader, val_loader, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or torch.device(DEVICE)

        self.model = self.model.to(self.device)
        self.criterion = LabelSmoothingCE(smoothing=LABEL_SMOOTHING)
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5, verbose=True
        )

        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []

        logger.info(f"Model has {count_parameters(model):,} trainable parameters")
        logger.info(f"Using device: {self.device}")

    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{100.*correct/total:.1f}%"})

        avg_loss = total_loss / total
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def validate(self):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in tqdm(self.val_loader, desc="Validation", leave=False):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        avg_loss = total_loss / total
        accuracy = 100. * correct / total
        return avg_loss, accuracy

    def run(self, epochs=EPOCHS):
        """Run full training loop."""
        logger.info(f"Starting training for {epochs} epochs")

        for epoch in range(1, epochs + 1):
            start_time = time.time()

            # Gradually increase augmentation strength over first AUGMENT_EPOCHS
            if hasattr(self.train_loader.dataset, 'dataset') and hasattr(self.train_loader.dataset.dataset, 'aug_strength'):
                ds = self.train_loader.dataset.dataset
                ds.aug_strength = min(1.0, epoch / AUGMENT_EPOCHS)

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            self.scheduler.step(val_loss)

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._save_checkpoint(epoch, val_acc, is_best=True)

            # Save checkpoint periodically
            if epoch % 10 == 0:
                self._save_checkpoint(epoch, val_acc)

            elapsed = time.time() - start_time
            logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
                f"Best Val Acc: {self.best_val_acc:.2f}% | "
                f"Time: {elapsed:.1f}s"
            )

        # Save final model
        self._save_model()
        logger.info(f"Training complete. Best validation accuracy: {self.best_val_acc:.2f}%")
        return self.best_val_acc

    def _save_checkpoint(self, epoch, val_acc, is_best=False):
        filename = "best_model.pth" if is_best else f"checkpoint_epoch{epoch}.pth"
        path = CHECKPOINTS_DIR / filename
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
            "word_list": WORD_LIST,
        }, path)
        if is_best:
            logger.info(f"Saved best model checkpoint ({val_acc:.2f}%)")

    def _save_model(self):
        path = MODELS_DIR / "lip_reading_model.pth"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "word_list": WORD_LIST,
            "val_acc": self.best_val_acc,
        }, path)
        logger.info(f"Final model saved to {path}")


def train_model(dataset, epochs=EPOCHS):
    """Convenience function to train model from dataset."""
    from src.dataset import create_dataloaders

    train_loader, val_loader, _ = create_dataloaders(dataset)
    model = LipReadingModel()
    trainer = Trainer(model, train_loader, val_loader)
    best_acc = trainer.run(epochs)
    return trainer, best_acc
