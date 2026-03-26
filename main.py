#!/usr/bin/env python
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders, get_classes
from models import SimpleCNN, SimpleCNNExample
from trainer import Trainer
from utils import Logger


def parse_args():
    parser = argparse.ArgumentParser(description="Simple CNN Classifier Training")
    parser.add_argument(
        "--dataset_folder",
        type=str,
        default="dataset_reduced",
        help="Path to dataset folder",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for training"
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)",
    )
    parser.add_argument(
        "--num_workers", type=int, default=0, help="Number of workers for dataloader"
    )
    parser.add_argument(
        "--image_size", type=int, default=224, help="Input image size"
    )
    parser.add_argument(
        "--num_classes", type=int, default=2, help="Number of classes"
    )
    parser.add_argument(
        "--use_model",
        type=str,
        default="simple",
        choices=["simple", "example"],
        help="Which model to use",
    )
    parser.add_argument(
        "--compile", action="store_true", help="Use torch.compile for acceleration"
    )
    parser.add_argument(
        "--log_interval", type=int, default=10, help="Logging interval"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./checkpoints",
        help="Directory to save checkpoints",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    logger = Logger(log_dir="./logs", name="train")
    logger.info(f"Training arguments: {vars(args)}")

    logger.info("Loading dataset...")
    train_loader, val_loader, classes = get_dataloaders(
        dataset_folder=args.dataset_folder,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )
    logger.info(f"Classes: {classes}")
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")

    logger.info("Creating model...")
    if args.use_model == "simple":
        model = SimpleCNN(num_classes=args.num_classes)
    else:
        model = SimpleCNNExample(num_classes=args.num_classes)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        logger=logger,
        save_dir=args.save_dir,
        compile_model=args.compile,
    )

    train_history, val_history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        log_interval=args.log_interval,
        classes=classes,
    )

    logger.info("Evaluating best model on validation set...")
    best_model_path = f"{args.save_dir}/model_best.pth"
    trainer.load_checkpoint(best_model_path)
    y_true, y_pred, metrics = trainer.evaluate(val_loader, classes=classes)
    logger.info("Classification Report:")
    logger.info(f"\n{metrics['classification_report']}")


if __name__ == "__main__":
    main()
