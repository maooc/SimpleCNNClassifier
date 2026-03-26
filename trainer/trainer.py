import os
import time
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from utils.metrics import compute_accuracy
from utils.logger import get_logger

logger = get_logger(__name__)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[Optimizer] = None,
        criterion: Optional[nn.Module] = None,
        device: str = "auto",
        use_compile: bool = False,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.device = self._get_device(device)
        logger.info(f"Using device: {self.device}")
        
        self.model = model.to(self.device)
        if use_compile and hasattr(torch, "compile"):
            logger.info("Using torch.compile for model acceleration")
            self.model = torch.compile(self.model)
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        self.optimizer = optimizer or torch.optim.SGD(
            self.model.parameters(), lr=0.01, momentum=0.9
        )
        self.criterion = criterion or nn.CrossEntropyLoss()
        
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.best_val_acc = 0.0
        self.global_step = 0

    def _get_device(self, device: str) -> torch.device:
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        start_time = time.time()
        
        for batch_idx, (inputs, labels) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += labels.size(0)
            
            self.global_step += 1
            
            if batch_idx % 10 == 0:
                logger.debug(
                    f"Epoch [{epoch}] Batch [{batch_idx}/{len(self.train_loader)}] "
                    f"Loss: {loss.item():.4f}"
                )
        
        elapsed = time.time() - start_time
        avg_loss = total_loss / len(self.train_loader)
        accuracy = total_correct / total_samples
        
        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "time": elapsed,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for inputs, labels in self.val_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += labels.size(0)
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = total_correct / total_samples
        
        return {
            "val_loss": avg_loss,
            "val_accuracy": accuracy,
        }

    def save_checkpoint(self, epoch: int, metrics: Dict[str, Any], is_best: bool = False):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "metrics": metrics,
        }
        
        checkpoint_path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")

    def train(self, epochs: int, save_every: int = 10):
        logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(1, epochs + 1):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()
            
            metrics = {**train_metrics, **val_metrics}
            
            log_msg = (
                f"Epoch [{epoch}/{epochs}] "
                f"Train Loss: {train_metrics['loss']:.4f} "
                f"Train Acc: {train_metrics['accuracy']:.4f} "
                f"Time: {train_metrics['time']:.2f}s"
            )
            if val_metrics:
                log_msg += (
                    f" | Val Loss: {val_metrics['val_loss']:.4f} "
                    f"Val Acc: {val_metrics['val_accuracy']:.4f}"
                )
            logger.info(log_msg)
            
            is_best = False
            if val_metrics and val_metrics["val_accuracy"] > self.best_val_acc:
                self.best_val_acc = val_metrics["val_accuracy"]
                is_best = True
            
            if epoch % save_every == 0 or is_best:
                self.save_checkpoint(epoch, metrics, is_best)
        
        logger.info("Training completed!")
        return self.model
