"""
Trainer class for SimpleCNNClassifier
Handles training and validation loops with PyTorch 2.x compatibility
"""

import os
import time
from typing import Optional, Dict, Any, List
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
    """
    Trainer class for training and validating CNN models
    
    Features:
        - Training and validation loops
        - Checkpoint saving/loading
        - Early stopping
        - Learning rate scheduling
        - Mixed precision training (optional)
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[optim.Optimizer] = None,
        criterion: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
        epochs: int = 50,
        lr: float = 0.001,
        weight_decay: float = 1e-4,
        save_dir: str = './checkpoints',
        log_interval: int = 10,
        save_best_only: bool = True,
        early_stopping_patience: int = 10,
        use_amp: bool = False
    ):
        """
        Args:
            model: The neural network model
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            optimizer: Optimizer (default: Adam)
            criterion: Loss function (default: CrossEntropyLoss)
            device: Device to use (default: auto-detect)
            epochs: Number of training epochs
            lr: Learning rate
            weight_decay: Weight decay for optimizer
            save_dir: Directory to save checkpoints
            log_interval: Logging interval (batches)
            save_best_only: Only save best model
            early_stopping_patience: Patience for early stopping
            use_amp: Use automatic mixed precision
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.log_interval = log_interval
        self.save_best_only = save_best_only
        self.early_stopping_patience = early_stopping_patience
        self.use_amp = use_amp and torch.cuda.is_available()
        
        # Device setup
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model = self.model.to(self.device)
        
        # Loss function
        self.criterion = criterion if criterion is not None else nn.CrossEntropyLoss()
        
        # Optimizer
        if optimizer is None:
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            self.optimizer = optimizer
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Checkpoint directory
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Training state
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
        self.history: Dict[str, List[float]] = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def train_epoch(self) -> tuple:
        """
        Train for one epoch
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision training
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                loss.backward()
                self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate(self) -> tuple:
        """
        Validate the model
        
        Returns:
            Tuple of (average loss, accuracy)
        """
        if self.val_loader is None:
            return 0.0, 0.0
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            for inputs, targets in pbar:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                # Mixed precision inference
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(inputs)
                        loss = self.criterion(outputs, targets)
                else:
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        Save model checkpoint
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
        
        # Save latest checkpoint
        if not self.save_best_only:
            latest_path = os.path.join(self.save_dir, 'latest_checkpoint.pth')
            torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.save_dir, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Load model checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        
        Returns:
            Starting epoch
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from {checkpoint_path}")
        return checkpoint['epoch'] + 1
    
    def train(self) -> Dict[str, List[float]]:
        """
        Train the model
        
        Returns:
            Training history
        """
        print(f"Training on device: {self.device}")
        print(f"Total epochs: {self.epochs}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        start_epoch = 0
        
        # Try to resume from latest checkpoint
        latest_path = os.path.join(self.save_dir, 'latest_checkpoint.pth')
        if os.path.exists(latest_path):
            start_epoch = self.load_checkpoint(latest_path)
            print(f"Resuming from epoch {start_epoch}")
        
        for epoch in range(start_epoch, self.epochs):
            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            
            # Training
            start_time = time.time()
            train_loss, train_acc = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # Validation
            val_loss, val_acc = self.validate()
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            epoch_time = time.time() - start_time
            
            # Print epoch summary
            print(f"Epoch {epoch + 1} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            if self.val_loader:
                print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"  Time: {epoch_time:.2f}s")
            
            # Learning rate scheduling
            if self.val_loader:
                self.scheduler.step(val_loss)
            
            # Check for improvement
            is_best = False
            if self.val_loader:
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_val_acc = val_acc
                    self.epochs_without_improvement = 0
                    is_best = True
                else:
                    self.epochs_without_improvement += 1
            else:
                if train_loss < self.best_val_loss:
                    self.best_val_loss = train_loss
                    self.epochs_without_improvement = 0
                    is_best = True
                else:
                    self.epochs_without_improvement += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.epochs_without_improvement >= self.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print("\nTraining completed!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        
        return self.history
