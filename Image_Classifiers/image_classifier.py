import torch
from torch import nn
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Normalize((0.1307,), (0.3081,)),
    transforms.ToTensor()
])

train_dataset = MNIST("./data", True, transform, download=True)
train_data = DataLoader(train_dataset, 32, True)

class Classifier(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(Classifier, self).__init__()

        self.network = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding='same'),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding='same'),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.network(x)

model = Classifier(1, 10)
criterion = nn.CrossEntropyLoss()
optimizer = SGD(model.parameters(), 0.01)
model.train()

for epoch in range(20):
    for images, labels in train_data:
        optimizer.zero_grad(set_to_none=True)
        preds = model(images)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch: {epoch+1} | Loss: {loss.item():.4f} - image_classifier.py:46")

torch.save(model, 'full_model.pt')
