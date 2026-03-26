"""
Inference script for SimpleCNNClassifier
Main entry point for model inference/prediction
"""

import os
import sys
import argparse
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

from data import get_transforms, get_test_dataloader
from models import SimpleCNN
from utils import (
    setup_logger, ClassificationMetrics,
    plot_confusion_matrix
)


class Predictor:
    """
    Inference class for SimpleCNN
    Supports single image prediction and batch prediction
    """
    
    def __init__(
        self,
        model_path: str,
        num_classes: int = 2,
        in_channels: int = 3,
        image_size: int = 224,
        device: Optional[torch.device] = None,
        class_names: Optional[List[str]] = None
    ):
        """
        Args:
            model_path: Path to model checkpoint
            num_classes: Number of classes
            in_channels: Number of input channels
            image_size: Input image size
            device: Device to use
            class_names: List of class names
        """
        self.image_size = image_size
        self.class_names = class_names
        
        # Setup device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Load model
        self.model = self._load_model(
            model_path,
            num_classes,
            in_channels
        )
        
        # Get transforms
        self.transform = get_transforms(
            image_size=image_size,
            augment=False
        )
    
    def _load_model(
        self,
        model_path: str,
        num_classes: int,
        in_channels: int
    ) -> nn.Module:
        """Load model from checkpoint"""
        # Create model
        model = SimpleCNN(
            in_channels=in_channels,
            num_classes=num_classes,
            image_size=self.image_size
        )
        
        # Load checkpoint
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Handle both full checkpoint and state_dict only
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def predict_image(self, image_path: str) -> Tuple[int, str, np.ndarray]:
        """
        Predict single image
        
        Args:
            image_path: Path to image file
        
        Returns:
            Tuple of (predicted_class_idx, predicted_class_name, probabilities)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            predicted_idx = output.argmax(dim=1).item()
        
        # Get class name
        if self.class_names and predicted_idx < len(self.class_names):
            class_name = self.class_names[predicted_idx]
        else:
            class_name = f"Class_{predicted_idx}"
        
        return predicted_idx, class_name, probabilities.cpu().numpy()[0]
    
    def predict_batch(
        self,
        image_paths: List[str]
    ) -> Tuple[List[int], List[str], np.ndarray]:
        """
        Predict batch of images
        
        Args:
            image_paths: List of image paths
        
        Returns:
            Tuple of (predicted_indices, predicted_names, probabilities)
        """
        # Load and preprocess images
        batch_tensors = []
        for image_path in image_paths:
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image)
            batch_tensors.append(input_tensor)
        
        # Stack into batch
        batch = torch.stack(batch_tensors).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(batch)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_indices = outputs.argmax(dim=1).cpu().numpy()
        
        # Get class names
        predicted_names = []
        for idx in predicted_indices:
            if self.class_names and idx < len(self.class_names):
                predicted_names.append(self.class_names[idx])
            else:
                predicted_names.append(f"Class_{idx}")
        
        return predicted_indices.tolist(), predicted_names, probabilities.cpu().numpy()
    
    def evaluate_dataset(
        self,
        test_dir: str,
        batch_size: int = 32,
        num_workers: int = 4
    ) -> dict:
        """
        Evaluate model on test dataset
        
        Args:
            test_dir: Path to test dataset directory
            batch_size: Batch size
            num_workers: Number of data loading workers
        
        Returns:
            Dictionary of evaluation metrics
        """
        # Create dataloader
        test_loader, classes = get_test_dataloader(
            test_dir=test_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=self.image_size
        )
        
        # Update class names if not provided
        if self.class_names is None:
            self.class_names = classes
        
        # Evaluate
        metrics = ClassificationMetrics(len(classes), classes)
        all_images = []
        all_labels = []
        all_preds = []
        
        print(f"Evaluating on {len(test_loader.dataset)} samples...")
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = self.model(inputs)
                predictions = outputs.argmax(dim=1)
                
                metrics.update(predictions, targets)
                
                # Store for visualization
                all_images.extend(inputs.cpu().numpy())
                all_labels.extend(targets.cpu().numpy())
                all_preds.extend(predictions.cpu().numpy())
        
        # Compute metrics
        results = metrics.compute()
        
        # Print summary
        metrics.print_summary()
        
        return {
            'metrics': results,
            'confusion_matrix': metrics.get_confusion_matrix(),
            'classification_report': metrics.get_classification_report(output_dict=False),
            'images': np.array(all_images),
            'labels': np.array(all_labels),
            'predictions': np.array(all_preds),
            'classes': classes
        }


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='SimpleCNN Inference',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Single image prediction
    single_parser = subparsers.add_parser('single', help='Predict single image')
    single_parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Path to input image'
    )
    
    # Batch prediction
    batch_parser = subparsers.add_parser('batch', help='Predict batch of images')
    batch_parser.add_argument(
        '--images',
        nargs='+',
        required=True,
        help='Paths to input images'
    )
    
    # Dataset evaluation
    eval_parser = subparsers.add_parser('eval', help='Evaluate on test dataset')
    eval_parser.add_argument(
        '--test-dir',
        type=str,
        required=True,
        help='Path to test dataset directory'
    )
    eval_parser.add_argument(
        '--save-plots',
        action='store_true',
        help='Save evaluation plots'
    )
    eval_parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Directory to save results'
    )
    
    # Common arguments
    for p in [single_parser, batch_parser, eval_parser]:
        p.add_argument(
            '--model',
            type=str,
            required=True,
            help='Path to model checkpoint'
        )
        p.add_argument(
            '--num-classes',
            type=int,
            default=2,
            help='Number of classes'
        )
        p.add_argument(
            '--in-channels',
            type=int,
            default=3,
            help='Number of input channels'
        )
        p.add_argument(
            '--image-size',
            type=int,
            default=224,
            help='Input image size'
        )
        p.add_argument(
            '--device',
            type=str,
            default='auto',
            choices=['auto', 'cpu', 'cuda', 'mps'],
            help='Device to use'
        )
        p.add_argument(
            '--class-names',
            nargs='+',
            default=None,
            help='Class names (space-separated)'
        )
    
    # Evaluation specific
    eval_parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size'
    )
    eval_parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup device"""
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
    """Main inference function"""
    args = parse_args()
    
    if args.command is None:
        print("Please specify a command: single, batch, or eval")
        sys.exit(1)
    
    # Setup logger
    logger = setup_logger('Predictor')
    
    # Setup device
    device = setup_device(args.device)
    logger.info(f"Using device: {device}")
    
    # Create predictor
    logger.info(f"Loading model from: {args.model}")
    predictor = Predictor(
        model_path=args.model,
        num_classes=args.num_classes,
        in_channels=args.in_channels,
        image_size=args.image_size,
        device=device,
        class_names=args.class_names
    )
    
    if args.command == 'single':
        # Single image prediction
        logger.info(f"Predicting image: {args.image}")
        
        idx, name, probs = predictor.predict_image(args.image)
        
        print("\n" + "=" * 50)
        print("Prediction Result")
        print("=" * 50)
        print(f"Predicted Class: {name} (Index: {idx})")
        print("\nClass Probabilities:")
        for i, prob in enumerate(probs):
            class_name = args.class_names[i] if args.class_names else f"Class_{i}"
            print(f"  {class_name}: {prob:.4f}")
        print("=" * 50)
    
    elif args.command == 'batch':
        # Batch prediction
        logger.info(f"Predicting {len(args.images)} images")
        
        indices, names, probs = predictor.predict_batch(args.images)
        
        print("\n" + "=" * 50)
        print("Batch Prediction Results")
        print("=" * 50)
        for i, (image_path, idx, name) in enumerate(zip(args.images, indices, names)):
            print(f"\nImage: {image_path}")
            print(f"  Predicted: {name} (Index: {idx})")
            print(f"  Confidence: {probs[i][idx]:.4f}")
        print("=" * 50)
    
    elif args.command == 'eval':
        # Dataset evaluation
        logger.info(f"Evaluating on dataset: {args.test_dir}")
        
        results = predictor.evaluate_dataset(
            test_dir=args.test_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )
        
        # Save plots if requested
        if args.save_plots:
            os.makedirs(args.output_dir, exist_ok=True)
            
            # Confusion matrix
            cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
            plot_confusion_matrix(
                results['labels'],
                results['predictions'],
                results['classes'],
                normalize=True,
                save_path=cm_path,
                show=False
            )
            
            # Save classification report
            report_path = os.path.join(args.output_dir, 'classification_report.txt')
            with open(report_path, 'w') as f:
                f.write(results['classification_report'])
            
            logger.info(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
