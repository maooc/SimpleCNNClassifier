"""
Logging utilities for SimpleCNNClassifier
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional


class ColoredFormatter(logging.Formatter):
    """Colored log formatter for terminal output"""
    
    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record):
        # Add color to levelname
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{self.RESET}"
        
        return super().format(record)


def setup_logger(
    name: str = 'SimpleCNN',
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    use_color: bool = True
) -> logging.Logger:
    """
    Setup logger with file and console handlers
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        use_color: Whether to use colored output
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_formatter = ColoredFormatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    ) if use_color else file_formatter
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = 'SimpleCNN') -> logging.Logger:
    """Get existing logger or create new one"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger


class TensorBoardLogger:
    """
    Simple TensorBoard logger wrapper
    Falls back to console logging if tensorboard is not available
    """
    
    def __init__(self, log_dir: str):
        """
        Args:
            log_dir: Directory for tensorboard logs
        """
        self.log_dir = log_dir
        self.writer = None
        
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir)
            print(f"TensorBoard logging enabled: {log_dir}")
        except ImportError:
            print("TensorBoard not available, using console logging")
    
    def add_scalar(self, tag: str, value: float, step: int):
        """Log scalar value"""
        if self.writer:
            self.writer.add_scalar(tag, value, step)
        else:
            print(f"[Step {step}] {tag}: {value:.4f}")
    
    def add_scalars(self, tag: str, values: dict, step: int):
        """Log multiple scalar values"""
        if self.writer:
            self.writer.add_scalars(tag, values, step)
        else:
            print(f"[Step {step}] {tag}: {values}")
    
    def add_histogram(self, tag: str, values, step: int):
        """Log histogram"""
        if self.writer:
            self.writer.add_histogram(tag, values, step)
    
    def add_image(self, tag: str, image, step: int):
        """Log image"""
        if self.writer:
            self.writer.add_image(tag, image, step)
    
    def close(self):
        """Close the writer"""
        if self.writer:
            self.writer.close()


class MetricLogger:
    """Logger for tracking and logging metrics during training"""
    
    def __init__(self, log_dir: str, use_tensorboard: bool = True):
        """
        Args:
            log_dir: Directory for logs
            use_tensorboard: Whether to use tensorboard
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # Setup file logger
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'training_{timestamp}.log')
        self.logger = setup_logger('Trainer', log_file)
        
        # Setup tensorboard
        self.tb_logger = None
        if use_tensorboard:
            tb_dir = os.path.join(log_dir, 'tensorboard')
            self.tb_logger = TensorBoardLogger(tb_dir)
    
    def log(self, message: str, level: int = logging.INFO):
        """Log message"""
        self.logger.log(level, message)
    
    def log_metrics(self, metrics: dict, step: int, prefix: str = ''):
        """
        Log metrics
        
        Args:
            metrics: Dictionary of metric names and values
            step: Current step/epoch
            prefix: Prefix for metric names
        """
        for name, value in metrics.items():
            tag = f"{prefix}/{name}" if prefix else name
            
            # Log to console/file
            self.logger.info(f"{tag}: {value:.4f}")
            
            # Log to tensorboard
            if self.tb_logger:
                self.tb_logger.add_scalar(tag, value, step)
    
    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: Optional[float] = None,
        val_acc: Optional[float] = None,
        lr: Optional[float] = None
    ):
        """Log epoch summary"""
        msg = f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%"
        
        if val_loss is not None:
            msg += f", Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%"
        
        if lr is not None:
            msg += f", LR={lr:.6f}"
        
        self.logger.info(msg)
        
        # Log to tensorboard
        if self.tb_logger:
            self.tb_logger.add_scalar('Loss/train', train_loss, epoch)
            self.tb_logger.add_scalar('Accuracy/train', train_acc, epoch)
            
            if val_loss is not None:
                self.tb_logger.add_scalar('Loss/val', val_loss, epoch)
                self.tb_logger.add_scalar('Accuracy/val', val_acc, epoch)
            
            if lr is not None:
                self.tb_logger.add_scalar('LearningRate', lr, epoch)
    
    def close(self):
        """Close loggers"""
        if self.tb_logger:
            self.tb_logger.close()
