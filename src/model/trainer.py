"""Training loop with early stopping, checkpointing, and LR scheduling."""

import logging
from dataclasses import dataclass
from pathlib import Path

import optuna
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import TrainConfig

logger = logging.getLogger("spy_predict")


@dataclass
class TrainResult:
    """Result of a training run."""
    train_losses: list[float]
    val_losses: list[float]
    best_epoch: int
    best_val_loss: float


class Trainer:
    """Handles the training loop with early stopping and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        cfg: TrainConfig,
        device: torch.device,
        checkpoint_dir: str = "outputs/models",
    ):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        self.criterion = nn.MSELoss()

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=cfg.scheduler.factor,
            patience=cfg.scheduler.patience,
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        trial: optuna.Trial | None = None,
    ) -> TrainResult:
        """Run the full training loop.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            trial: Optional Optuna trial for pruning.

        Returns:
            TrainResult with loss histories and best epoch info.
        """
        train_losses = []
        val_losses = []
        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0

        for epoch in range(1, self.cfg.max_epochs + 1):
            # Train
            train_loss = self._train_epoch(train_loader)
            train_losses.append(train_loss)

            # Validate
            val_loss = self._validate(val_loader)
            val_losses.append(val_loss)

            # LR scheduling
            self.scheduler.step(val_loss)

            current_lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch}/{self.cfg.max_epochs} | "
                f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                f"LR: {current_lr:.2e}"
            )

            # Optuna pruning
            if trial is not None:
                trial.report(val_loss, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                self._save_checkpoint(epoch, val_loss)
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    logger.info(f"Early stopping at epoch {epoch} (patience={self.cfg.patience})")
                    break

        # Load best checkpoint
        self._load_best_checkpoint()

        return TrainResult(
            train_losses=train_losses,
            val_losses=val_losses,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
        )

    def _train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0

        for x_batch, y_batch in tqdm(loader, desc="Training", leave=False):
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            preds = self.model(x_batch)
            loss = self.criterion(preds, y_batch)
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)

            self.optimizer.step()
            total_loss += loss.item() * len(x_batch)

        return total_loss / len(loader.dataset)

    def _validate(self, loader: DataLoader) -> float:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                preds = self.model(x_batch)
                loss = self.criterion(preds, y_batch)
                total_loss += loss.item() * len(x_batch)

        return total_loss / len(loader.dataset)

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        """Save model checkpoint."""
        path = self.checkpoint_dir / "best_model.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            path,
        )
        logger.info(f"Saved checkpoint: epoch={epoch}, val_loss={val_loss:.6f}")

    def _load_best_checkpoint(self) -> None:
        """Load the best model checkpoint."""
        path = self.checkpoint_dir / "best_model.pt"
        if path.exists():
            checkpoint = torch.load(path, weights_only=True)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(f"Loaded best checkpoint (epoch={checkpoint['epoch']})")
