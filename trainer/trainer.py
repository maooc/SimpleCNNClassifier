import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from utils import Logger, accuracy, compute_metrics


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        logger: Optional[Logger] = None,
        save_dir: str = "./checkpoints",
        compile_model: bool = False,
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.logger = logger or Logger()
        self.save_dir = save_dir
        self.best_acc = 0.0

        os.makedirs(save_dir, exist_ok=True)

        if compile_model:
            self.logger.info("Compiling model with torch.compile...")
            self.model = torch.compile(self.model)

    def train_epoch(
        self, train_loader: DataLoader, epoch: int, log_interval: int = 10
    ) -> Dict[str, float]:
        self.model.train()
        running_loss = 0.0
        all_outputs = []
        all_targets = []
        start_time = time.time()

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            all_outputs.append(outputs.detach().cpu().numpy())
            all_targets.append(targets.cpu().numpy())

            if batch_idx % log_interval == (log_interval - 1):
                avg_loss = running_loss / log_interval
                batch_acc = accuracy(
                    outputs.detach().cpu().numpy(), targets.cpu().numpy()
                )
                self.logger.info(
                    f"[Train] Epoch {epoch} - Batch {batch_idx + 1}: "
                    f"Loss = {avg_loss:.4f}, Acc = {batch_acc:.4f}"
                )
                running_loss = 0.0

        all_outputs = np.concatenate(all_outputs)
        all_targets = np.concatenate(all_targets)
        epoch_acc = accuracy(all_outputs, all_targets)
        epoch_loss = self.criterion(
            torch.tensor(all_outputs), torch.tensor(all_targets)
        ).item()

        elapsed_time = time.time() - start_time
        self.logger.info(
            f"[Train] Epoch {epoch} completed in {elapsed_time:.2f}s - "
            f"Loss = {epoch_loss:.4f}, Acc = {epoch_acc:.4f}"
        )

        return {"loss": epoch_loss, "acc": epoch_acc}

    def val_epoch(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.eval()
        all_outputs = []
        all_targets = []
        start_time = time.time()

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                all_outputs.append(outputs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())

        all_outputs = np.concatenate(all_outputs)
        all_targets = np.concatenate(all_targets)
        epoch_acc = accuracy(all_outputs, all_targets)
        epoch_loss = self.criterion(
            torch.tensor(all_outputs), torch.tensor(all_targets)
        ).item()

        elapsed_time = time.time() - start_time
        self.logger.info(
            f"[Val] Epoch {epoch} completed in {elapsed_time:.2f}s - "
            f"Loss = {epoch_loss:.4f}, Acc = {epoch_acc:.4f}"
        )

        return {"loss": epoch_loss, "acc": epoch_acc}

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        log_interval: int = 10,
        classes: list = None,
    ) -> Tuple[Dict[str, list], Dict[str, list]]:
        train_history = {"loss": [], "acc": []}
        val_history = {"loss": [], "acc": []}

        self.logger.info(f"Starting training for {epochs} epochs...")
        self.logger.info(f"Device: {self.device}")

        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(train_loader, epoch, log_interval)
            val_metrics = self.val_epoch(val_loader, epoch)

            train_history["loss"].append(train_metrics["loss"])
            train_history["acc"].append(train_metrics["acc"])
            val_history["loss"].append(val_metrics["loss"])
            val_history["acc"].append(val_metrics["acc"])

            if val_metrics["acc"] > self.best_acc:
                self.best_acc = val_metrics["acc"]
                self.save_checkpoint(epoch, val_metrics["acc"], is_best=True)

            if epoch % 5 == 0:
                self.save_checkpoint(epoch, val_metrics["acc"], is_best=False)

        self.logger.info(
            f"Training completed! Best validation accuracy: {self.best_acc:.4f}"
        )
        return train_history, val_history

    def save_checkpoint(self, epoch: int, acc: float, is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "acc": acc,
        }

        if is_best:
            path = os.path.join(self.save_dir, "model_best.pth")
            self.logger.info(f"Saving best model (acc: {acc:.4f}) to {path}")
        else:
            path = os.path.join(self.save_dir, f"checkpoint_epoch_{epoch}.pth")
            self.logger.info(f"Saving checkpoint to {path}")

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> Tuple[int, float]:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch = checkpoint["epoch"]
        acc = checkpoint["acc"]
        self.best_acc = acc
        self.logger.info(f"Loaded checkpoint from {path} (epoch: {epoch}, acc: {acc:.4f})")
        return epoch, acc

    def predict(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        with torch.no_grad():
            inputs = inputs.to(self.device)
            outputs = self.model(inputs)
            probabilities = nn.Softmax(dim=1)(outputs)
            _, predictions = torch.max(outputs, 1)
        return predictions, probabilities

    def evaluate(
        self, data_loader: DataLoader, classes: list = None
    ) -> Tuple[list, list, Dict]:
        self.model.eval()
        y_true = []
        y_pred = []

        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)

                y_pred.extend(predicted.cpu().numpy())
                y_true.extend(targets.cpu().numpy())

        cf, cr = compute_metrics(y_true, y_pred, target_names=classes)
        return y_true, y_pred, {"confusion_matrix": cf, "classification_report": cr}
