import torchvision.transforms as transforms
import os

dataset_folder = "dataset_reduced"
train_folder = os.path.join(dataset_folder, "train")
val_folder = os.path.join(dataset_folder, "val")

num_workers = 0
sizes = (224, 224)
epochs = 10
steps_loss = 2
batch_size = 32
NUM_CLASSES = 2
CHANNELS = 3

mean_norm = (0.485, 0.456, 0.406)
std_norm = (0.229, 0.224, 0.225)

transform_train = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(p=0.25),
        transforms.RandomApply((transforms.RandomRotation((-20, 20)),), p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_norm, std=std_norm),
    ]
)

transform_test = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_norm, std=std_norm),
    ]
)
