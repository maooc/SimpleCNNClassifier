import argparse
import os

import torch
import torch.nn as nn

from data import create_dataloaders, get_classes
from models import SimpleCNN, SimpleCNNLite
from trainer import Trainer
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="SimpleCNN Training Script")
    parser.add_argument(
        "--train-dir",
        type=str,
        default="dataset_reduced/train",
        help="Training data directory",
    )
    parser.add_argument(
        "--val-dir",
        type=str,
        default="dataset_reduced/val",
        help="Validation data directory",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for training",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of epochs to train",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Learning rate",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="SGD momentum",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to use for training",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="simple_cnn",
        choices=["simple_cnn", "simple_cnn_lite"],
        help="Model architecture to use",
    )
    parser.add_argument(
        "--use-compile",
        action="store_true",
        help="Use torch.compile for acceleration (PyTorch 2.x)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save checkpoint every N epochs",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Log file path",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    logger = setup_logger(log_file=args.log_file)
    logger.info("=" * 50)
    logger.info("SimpleCNN Training Configuration")
    logger.info("=" * 50)
    for arg, value in vars(args).items():
        logger.info(f"{arg}: {value}")
    logger.info("=" * 50)
    
    classes, class_to_idx = get_classes(args.train_dir)
    num_classes = len(classes)
    logger.info(f"Classes: {classes}")
    logger.info(f"Class to index: {class_to_idx}")
    
    train_loader, val_loader = create_dataloaders(
        train_folder=args.train_dir,
        val_folder=args.val_dir if os.path.exists(args.val_dir) else None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    if val_loader:
        logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    if args.model == "simple_cnn":
        model = SimpleCNN(in_channels=3, num_classes=num_classes)
    else:
        model = SimpleCNNLite(in_channels=3, num_classes=num_classes)
    logger.info(f"Model: {args.model}")
    
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
    )
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
        device=args.device,
        use_compile=args.use_compile,
        checkpoint_dir=args.checkpoint_dir,
    )
    
    trainer.train(epochs=args.epochs, save_every=args.save_every)
    
    logger.info("Training finished!")


if __name__ == "__main__":
    main()
