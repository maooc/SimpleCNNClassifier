import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from net import NetExample
from config import *

cuda = torch.cuda.is_available()

train_folder = os.path.join('dataset_reduced', "train")
print(f'Creating training dataset from {train_folder}')

transform_train = torchvision.transforms.Compose([
    torchvision.transforms.Resize(256),
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=mean_norm, std=std_norm),
])

train_dataset = torchvision.datasets.ImageFolder(
    root=train_folder,
    transform=transform_train
)

classes = train_dataset.classes
classes_dict = train_dataset.class_to_idx
print(f'Classes: {classes}')
print(f'Classes Dict: {classes_dict}')

batch_size = 4
epochs = 2

train_dataloader = torch.utils.data.DataLoader(
    train_dataset, 
    batch_size=batch_size,
    shuffle=True, 
    num_workers=0
)

net = NetExample(in_channels=CHANNELS, out_classes=NUM_CLASSES)
if cuda:
    net = net.cuda()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9)

print('Starting training...')
for epoch in range(epochs):
    running_loss = 0.0
    for i, data in enumerate(train_dataloader, 0):
        inputs, labels = data
        if cuda:
            inputs, labels = inputs.cuda(), labels.cuda()

        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i % 2 == 1:
            print(f'[Epoch {epoch + 1}, Batch {i + 1}] loss: {running_loss / 2:.3f}')
            running_loss = 0.0

print('Finished Training')

logs_dir = './logs'
if not os.path.exists(logs_dir):
    os.makedirs(logs_dir)

PATH = os.path.join(logs_dir, 'dog_vs_cat.pth')
torch.save(net.state_dict(), PATH)
print(f'Model saved to {PATH}')

model_info = {
    'model_type': 'NetExample',
    'num_classes': NUM_CLASSES,
    'channels': CHANNELS,
    'classes': classes,
    'classes_dict': classes_dict,
    'status': 'trained'
}
info_path = os.path.join(logs_dir, 'model_info.json')
with open(info_path, 'w') as f:
    json.dump(model_info, f, indent=2)
print(f'Model info saved to {info_path}')
