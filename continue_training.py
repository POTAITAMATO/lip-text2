"""Continue training from a checkpoint with improved settings."""
import torch
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("continue_train")

from config import (
    PROCESSED_DIR, CHECKPOINTS_DIR, MODELS_DIR, DEVICE,
    LEARNING_RATE, WEIGHT_DECAY, LABEL_SMOOTHING, AUGMENT_EPOCHS,
    EPOCHS, WORD_LIST
)
from src.dataset import LipReadingDataset, create_dataloaders
from src.model import LipReadingModel, count_parameters
from src.train import Trainer, LabelSmoothingCE
import torch.optim as optim


class FineTuneTrainer(Trainer):
    """Trainer that loads from a checkpoint and continues training."""

    def __init__(self, model, train_loader, val_loader,
                 checkpoint_path=None, device=None, start_epoch=0):
        self.device = device or torch.device(DEVICE)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.start_epoch = start_epoch

        self.criterion = LabelSmoothingCE(smoothing=LABEL_SMOOTHING)
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=LEARNING_RATE * 0.5, weight_decay=WEIGHT_DECAY
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5
        )

        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                try:
                    self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    logger.warning("Could not load optimizer state, starting fresh")
            logger.info(f"Loaded checkpoint: epoch={ckpt.get('epoch', '?')} val_acc={ckpt.get('val_acc', 'N/A')}%")

        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_accs = []

        logger.info(f"Model has {count_parameters(model):,} trainable parameters")
        logger.info(f"Using device: {self.device}")
        logger.info(f"Starting from epoch {start_epoch}, training for {EPOCHS - start_epoch} more epochs")

    def run(self, epochs=EPOCHS):
        """Run full training loop starting from start_epoch."""
        logger.info(f"Continuing training from epoch {self.start_epoch} to {epochs}")

        for epoch in range(self.start_epoch + 1, epochs + 1):
            import time
            start_time = time.time()

            # Gradually increase augmentation strength
            if hasattr(self.train_loader.dataset, 'dataset') and hasattr(self.train_loader.dataset.dataset, 'aug_strength'):
                ds = self.train_loader.dataset.dataset
                ds.aug_strength = min(1.0, (epoch - self.start_epoch) / AUGMENT_EPOCHS)

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)

            self.scheduler.step(val_loss)

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._save_checkpoint(epoch, val_acc, is_best=True)

            if epoch % 10 == 0:
                self._save_checkpoint(epoch, val_acc)

            elapsed = time.time() - start_time
            lr = self.optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
                f"Best: {self.best_val_acc:.2f}% | "
                f"LR: {lr:.2e} | Time: {elapsed:.1f}s"
            )

        self._save_model()
        logger.info(f"Training complete. Best validation accuracy: {self.best_val_acc:.2f}%")
        return self.best_val_acc

    def _save_checkpoint(self, epoch, val_acc, is_best=False):
        filename = "best_model_ft.pth" if is_best else f"checkpoint_ft_epoch{epoch}.pth"
        path = CHECKPOINTS_DIR / filename
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
            "word_list": WORD_LIST,
        }, path)
        if is_best:
            logger.info(f"Saved best checkpoint ({val_acc:.2f}%)")

    def _save_model(self):
        path = MODELS_DIR / "lip_reading_model.pth"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "word_list": WORD_LIST,
            "val_acc": self.best_val_acc,
        }, path)
        logger.info(f"Model saved to {path} (val_acc: {self.best_val_acc:.2f}%)")


def main():
    logger.info("Loading dataset...")
    dataset = LipReadingDataset(processed_dir=PROCESSED_DIR, augment=True)
    logger.info(f"Dataset size: {len(dataset)} samples")

    train_loader, val_loader, _ = create_dataloaders(dataset)

    # Build model with new dropout
    model = LipReadingModel()

    # Load checkpoint
    ckpt_path = CHECKPOINTS_DIR / "checkpoint_epoch40.pth"
    if ckpt_path.exists():
        logger.info(f"Loading checkpoint: {ckpt_path}")
    else:
        logger.warning("Checkpoint not found, using fresh model")
        ckpt_path = None

    trainer = FineTuneTrainer(
        model, train_loader, val_loader,
        checkpoint_path=ckpt_path,
        start_epoch=40
    )
    trainer.run(epochs=200)


if __name__ == "__main__":
    main()
