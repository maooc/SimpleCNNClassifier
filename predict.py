#!/usr/bin/env python
import argparse
import os
from PIL import Image
import torch
import torchvision.transforms as transforms

from data import get_val_transform, get_classes
from models import SimpleCNN, SimpleCNNExample


def parse_args():
    parser = argparse.ArgumentParser(description="Simple CNN Classifier Inference")
    parser.add_argument(
        "--image_path", type=str, required=True, help="Path to input image"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="./checkpoints/model_best.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--dataset_folder",
        type=str,
        default="dataset_reduced",
        help="Path to dataset folder for class names",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (cuda/cpu)",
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
        help="Which model architecture to use",
    )
    parser.add_argument(
        "--topk", type=int, default=2, help="Return top K predictions"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image not found: {args.image_path}")

    if not os.path.exists(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")

    print(f"Loading model from {args.checkpoint_path}")
    if args.use_model == "simple":
        model = SimpleCNN(num_classes=args.num_classes)
    else:
        model = SimpleCNNExample(num_classes=args.num_classes)

    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    transform = get_val_transform(image_size=args.image_size)

    classes, _ = get_classes(args.dataset_folder)

    print(f"Processing image: {args.image_path}")
    image = Image.open(args.image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.Softmax(dim=1)(outputs)
        top_probs, top_indices = torch.topk(probabilities, args.topk)

    print("\nPredictions:")
    print("-" * 50)
    for i in range(args.topk):
        class_idx = top_indices[0][i].item()
        prob = top_probs[0][i].item()
        class_name = classes[class_idx] if class_idx < len(classes) else class_idx
        print(f"Top {i+1}: {class_name} (confidence: {prob:.4f})")
    print("-" * 50)

    predicted_idx = top_indices[0][0].item()
    predicted_class = classes[predicted_idx] if predicted_idx < len(classes) else predicted_idx
    print(f"\nFinal prediction: {predicted_class}")


if __name__ == "__main__":
    main()
