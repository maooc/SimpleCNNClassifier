import argparse
import os
from typing import List, Tuple

import torch
from PIL import Image
import torchvision.transforms as transforms

from models import SimpleCNN, SimpleCNNLite
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(description="SimpleCNN Inference Script")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to single image for prediction",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Directory of images for batch prediction",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="simple_cnn",
        choices=["simple_cnn", "simple_cnn_lite"],
        help="Model architecture to use",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to use for inference",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=2,
        help="Number of classes",
    )
    parser.add_argument(
        "--class-names",
        type=str,
        nargs="+",
        default=["cat", "dog"],
        help="Class names in order",
    )
    return parser.parse_args()


def get_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device)


def load_model(checkpoint_path: str, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def get_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def predict_single_image(
    model: torch.nn.Module,
    image_path: str,
    transform: transforms.Compose,
    device: torch.device,
    class_names: List[str],
) -> Tuple[str, float]:
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    predicted_class = class_names[predicted.item()]
    return predicted_class, confidence.item()


def predict_batch(
    model: torch.nn.Module,
    image_dir: str,
    transform: transforms.Compose,
    device: torch.device,
    class_names: List[str],
) -> List[dict]:
    results = []
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    
    for filename in os.listdir(image_dir):
        if os.path.splitext(filename)[1].lower() in image_extensions:
            image_path = os.path.join(image_dir, filename)
            predicted_class, confidence = predict_single_image(
                model, image_path, transform, device, class_names
            )
            results.append({
                "image": filename,
                "predicted_class": predicted_class,
                "confidence": confidence,
            })
    
    return results


def main():
    args = parse_args()
    logger = setup_logger()
    
    device = get_device(args.device)
    logger.info(f"Using device: {device}")
    
    if args.model == "simple_cnn":
        model = SimpleCNN(in_channels=3, num_classes=args.num_classes)
    else:
        model = SimpleCNNLite(in_channels=3, num_classes=args.num_classes)
    
    model = load_model(args.checkpoint, model, device)
    logger.info(f"Loaded model from: {args.checkpoint}")
    
    transform = get_transform()
    
    if args.image:
        predicted_class, confidence = predict_single_image(
            model, args.image, transform, device, args.class_names
        )
        logger.info(f"Image: {args.image}")
        logger.info(f"Predicted class: {predicted_class}")
        logger.info(f"Confidence: {confidence:.4f}")
        
    elif args.image_dir:
        results = predict_batch(
            model, args.image_dir, transform, device, args.class_names
        )
        logger.info(f"Processed {len(results)} images from {args.image_dir}")
        for result in results:
            logger.info(
                f"Image: {result['image']} | "
                f"Class: {result['predicted_class']} | "
                f"Confidence: {result['confidence']:.4f}"
            )
    else:
        logger.error("Please provide either --image or --image-dir")
        return
    
    logger.info("Inference completed!")


if __name__ == "__main__":
    main()
