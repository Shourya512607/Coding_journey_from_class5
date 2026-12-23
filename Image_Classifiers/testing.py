import cv2
import torch
from torch.nn.functional import softmax
from torchvision import transforms

model = torch.load("full_model.pt", weights_only=False)
model.eval()

img = "digit.png"
img = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

if img.mean() > 127:
    img = cv2.bitwise_not(img)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

input_tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    logits = model(input_tensor)
    probabilities = softmax(logits, dim=1)
    confidence, predicted_class = torch.max(probabilities, dim=1)

print(f"Predicted Digit: {predicted_class.item()} - testing.py:28")
print(f"Confidence: {confidence.item() * 100:.2f}% - testing.py:29")