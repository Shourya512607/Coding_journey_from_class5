import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
import torchvision.transforms as transforms

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Normalize((0.1307,), (0.3081,)),
    transforms.ToTensor()
])

train_dataset = MNIST("./data", True, transform, download=True)