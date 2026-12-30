# Coding Journey From Class 5

A collection of my Python, deep learning, and computer vision projects, documenting my journey of learning how machine learning models work and how to implement them.

## About

This repository explores two computer vision tasks:

- **Image Classification:** Predicting the class of an image.
- **Object Detection:** Predicting object locations and classes.

## Projects

| Project | Main file | Focus |
| --- | --- | --- |
| MNIST Image Classifier | `image_classifier.py` | Handwritten digit classification using a CNN |
| Simplified Faster R-CNN | `faster_r-cnn.py` | Two-stage object detection |

## 1. MNIST Image Classifier

**Directory:** `Image_Classifiers/`

This project implements a Convolutional Neural Network (CNN) in PyTorch to classify handwritten digits from the MNIST dataset.

### Dataset

MNIST contains 60,000 training images and 10,000 test images of handwritten digits (0–9). Each image is grayscale with dimensions of 28 × 28 pixels.

### Data preprocessing

The training pipeline uses:

1. `Resize((28, 28))` to standardize image dimensions.
2. `ToTensor()` to convert images to PyTorch tensors.
3. `Normalize((0.1307,), (0.3081,))` to normalize pixel values using MNIST statistics.

Training data is loaded with a batch size of 32 and shuffling enabled.

![MNIST Classifier Architecture](.github/images/designer.png)

### CNN architecture

The `Classifier` class inherits from `torch.nn.Module`.

| Layer | Configuration | Output shape |
| --- | --- | --- |
| Input | Grayscale image | 1 × 28 × 28 |
| Conv2d | 1 → 16 channels, 3×3, same padding | 16 × 28 × 28 |
| ReLU | In-place activation | 16 × 28 × 28 |
| Conv2d | 16 → 32 channels, 3×3, same padding | 32 × 28 × 28 |
| ReLU | In-place activation | 32 × 28 × 28 |
| AdaptiveAvgPool2d | Output size 1×1 | 32 × 1 × 1 |
| Flatten | Convert features into a vector | 32 |
| Linear | 32 → 10 | 10 class logits |

The model uses global average pooling instead of a large fully connected classifier, reducing the number of trainable parameters.

**Total trainable parameters:** 5,130.

### Training configuration

| Setting | Value |
| --- | --- |
| Framework | PyTorch |
| Optimizer | SGD |
| Learning rate | 0.01 |
| Loss function | CrossEntropyLoss |
| Epochs | 20 |
| Batch size | 32 |
| Input channels | 1 |
| Output classes | 10 |

### Training process

For each batch, the program:

1. Clears existing gradients using `optimizer.zero_grad(set_to_none=True)`.
2. Passes images through the CNN.
3. Calculates cross-entropy loss.
4. Computes gradients using backpropagation.
5. Updates model parameters with SGD.

The final batch loss is printed after each epoch.

### Model saving

After training, the entire model is saved using:

```python
torch.save(model, 'full_model.pt')
```

This serializes the complete model object rather than only its parameters.

### Current limitations

- The training script does not calculate validation or test accuracy.
- It does not save training-loss history.
- It does not explicitly configure GPU acceleration.
- Model loading and inference should be documented separately after reviewing `testing.py`.

## 2. Simplified Faster R-CNN

**Directory:** `Object Detection/`

**File:** `faster_r-cnn.py`

This project explores the internal components of Faster R-CNN, a two-stage object detection architecture that predicts object classes and bounding boxes.

![Faster R-CNN Based On VOC 2007 Architecture](.github/images/image.png)

### Standard Faster R-CNN pipeline

1. **Feature extraction:** A backbone network extracts visual features.
2. **Region Proposal Network:** Generates candidate object regions.
3. **Region processing:** Extracts features for candidate regions.
4. **Prediction:** Produces class predictions and refined bounding boxes.
5. **Post-processing:** Filters redundant detections.

This describes the standard Faster R-CNN architecture. The exact components implemented in this project should be verified from its source code.

### TorchVision utilities

| Utility | Purpose |
| --- | --- |
| `nms` | Removes redundant overlapping boxes |
| `BoxCoder` | Encodes and decodes bounding-box transformations |
| `clip_boxes_to_image` | Restricts boxes to image boundaries |
| `box_iou` | Calculates Intersection over Union |
| `AnchorGenerator` | Generates reference anchor boxes |
| `BalancedPositiveNegativeSampler` | Samples positive and negative training examples |
| `ImageList` | Stores batched images and their sizes |

### Learning objectives

- Understand anchor generation and region proposals.
- Explore bounding-box regression.
- Understand positive and negative sampling.
- Learn IoU and Non-Maximum Suppression.
- Study the internal structure of two-stage object detectors.

## Repository Structure

```text
Coding_journey_from_class5-main/
├── Image_Classifiers/
│   ├── image_classifier.py
│   └── testing.py
├── Object Detection/
│   └── faster_r-cnn.py
└── LICENSE
```

## Technologies

- Python
- PyTorch
- TorchVision

## Getting Started

Clone the repository:

```bash
git clone https://github.com/Shourya512607/Coding_journey_from_class5.git
cd Coding_journey_from_class5
```

Install compatible versions of PyTorch and TorchVision from the official PyTorch installation instructions.

Run the MNIST training script:

```bash
python Image_Classifiers/image_classifier.py
```

The script downloads the MNIST training dataset if necessary, trains the CNN for 20 epochs, and saves the model as `full_model.pt`.

## Project Status

This repository is an ongoing learning project. Implementations may be corrected, refined, and expanded as I continue studying deep learning and computer vision.

## License

See the `LICENSE` file for license terms.
