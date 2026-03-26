"""
Training script for SimpleCNNClassifier
Main entry point for training the model
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from models import create_model
from trainer import Trainer
from utils import setup_logger, plot_training_history, save_training_summary


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train SimpleCNN for Image Classification',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument(
        '--train-dir',
        type=str,
        default='dataset_reduced/train',
        help='Path to training dataset directory'
    )
    parser.add_argument(
        '--val-dir',
        type=str,
        default='dataset_reduced/val',
        help='Path to validation dataset directory'
    )
    parser.add_argument(
        '--image-size',
        type=int,
        default=224,
        help='Input image size'
    )
    
    # Model arguments
    parser.add_argument(
        '--in-channels',
        type=int,
        default=3,
        help='Number of input channels'
    )
    parser.add_argument(
        '--num-classes',
        type=int,
        default=2,
        help='Number of output classes'
    )
    parser.add_argument(
        '--dropout',
        type=float,
        default=0.5,
        help='Dropout probability'
    )
    parser.add_argument(
        '--compile',
        action='store_true',
        help='Use torch.compile for model optimization (PyTorch 2.x)'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=1e-4,
        help='Weight decay'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    # Device arguments
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cpu', 'cuda', 'mps'],
        help='Device to use for training'
    )
    parser.add_argument(
        '--use-amp',
        action='store_true',
        help='Use automatic mixed precision training'
    )
    
    # Checkpoint arguments
    parser.add_argument(
        '--save-dir',
        type=str,
        default='checkpoints',
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--save-best-only',
        action='store_true',
        help='Only save the best model'
    )
    
    # Other arguments
    parser.add_argument(
        '--early-stopping',
        type=int,
        default=10,
        help='Early stopping patience (0 to disable)'
    )
    parser.add_argument(
        '--log-interval',
        type=int,
        default=10,
        help='Logging interval (batches)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed'
    )
    
    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup training device"""
    if device_arg == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device_arg)
    
    return device


def main():
    """Main training function"""
    args = parse_args()
    
    # Setup logger
    logger = setup_logger('SimpleCNN')
    
    # Print configuration
    logger.info("=" * 60)
    logger.info("SimpleCNN Training Configuration")
    logger.info("=" * 60)
    for arg, value in vars(args).items():
        logger.info(f"  {arg}: {value}")
    logger.info("=" * 60)
    
    # Set random seed
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # Setup device
    device = setup_device(args.device)
    logger.info(f"Using device: {device}")
    
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA Version: {torch.version.cuda}")
    
    # Check PyTorch version for torch.compile
    if args.compile:
        if not hasattr(torch, 'compile'):
            logger.warning("torch.compile not available (requires PyTorch 2.x)")
            args.compile = False
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    try:
        train_loader, val_loader, classes = get_dataloaders(
            train_dir=args.train_dir,
            val_dir=args.val_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            image_size=args.image_size,
            augment=True
        )
        logger.info(f"Number of classes: {len(classes)}")
        logger.info(f"Classes: {classes}")
        logger.info(f"Training samples: {len(train_loader.dataset)}")
        if val_loader:
            logger.info(f"Validation samples: {len(val_loader.dataset)}")
    except Exception as e:
        logger.error(f"Failed to create dataloaders: {e}")
        logger.error(f"Please ensure dataset exists at: {args.train_dir}")
        sys.exit(1)
    
    # Update num_classes based on dataset
    args.num_classes = len(classes)
    
    # Create model
    logger.info("Creating model...")
    model = create_model(
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        image_size=args.image_size,
        dropout=args.dropout,
        compile_model=args.compile,
        device=device
    )
    logger.info(f"Model parameters: {model.get_num_parameters():,}")
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_dir=args.save_dir,
        log_interval=args.log_interval,
        save_best_only=args.save_best_only,
        early_stopping_patience=args.early_stopping if args.early_stopping > 0 else float('inf'),
        use_amp=args.use_amp
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        if os.path.exists(args.resume):
            start_epoch = trainer.load_checkpoint(args.resume)
            logger.info(f"Resumed from checkpoint: {args.resume}")
        else:
            logger.warning(f"Checkpoint not found: {args.resume}")
    
    # Train
    logger.info("Starting training...")
    try:
        history = trainer.train()
        
        # Plot training history
        plot_path = os.path.join(args.save_dir, 'training_history.png')
        plot_training_history(history, save_path=plot_path, show=False)
        
        # Save training summary
        best_epoch = history['val_acc'].index(max(history['val_acc'])) + 1 if history['val_acc'] else 0
        best_val_acc = max(history['val_acc']) if history['val_acc'] else 0
        save_training_summary(history, best_epoch, best_val_acc, args.save_dir)
        
        logger.info("Training completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        # Save checkpoint
        trainer.save_checkpoint(start_epoch, is_best=False)
        logger.info(f"Checkpoint saved to {args.save_dir}")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == '__main__':
    main()
