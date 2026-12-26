# Custom Object Detection From Scratch Using PyTorch

## Project Overview

This project implements a custom CNN-based object detection model using PyTorch, trained entirely from scratch without pretrained weights or existing object detection frameworks.

The model performs two tasks simultaneously:
- **Object Classification:** Identifies which object is present in an image.
- **Bounding Box Regression:** Predicts the object's location using bounding box coordinates.

## Objects Detected

The model is trained to detect four object classes:

- Glasses
- Pen
- Pencil
- Stapler

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- Pillow

## Model Architecture

A custom CNN architecture was developed using standard PyTorch layers.

The architecture consists of:

1. Convolutional layers for feature extraction.
2. ReLU activation functions.
3. Max pooling for spatial downsampling.
4. Adaptive average pooling to preserve spatial information.
5. A shared fully connected layer.
6. Two separate prediction heads:
   - Classification head
   - Bounding box regression head

The model uses Sigmoid activation for bounding box predictions to produce normalized coordinates between 0 and 1.

## Dataset and Preprocessing

The dataset contains images of four object classes with corresponding bounding box annotations.

Preprocessing steps:
- Images converted to RGB.
- Images resized to 224 × 224.
- Bounding box coordinates normalized between 0 and 1.
- Images converted into PyTorch tensors.
- ImageNet mean and standard deviation used for normalization.

### Data Augmentation

To improve generalization and reduce overfitting, the following augmentations were applied to training images:

- Random horizontal flipping with corresponding bounding box transformation.
- Random brightness and contrast adjustments.

Augmentation was applied only to the training dataset.

## Training

The model was trained using:

- Optimizer: Adam
- Learning Rate: 0.001
- Classification Loss: CrossEntropyLoss
- Bounding Box Loss: SmoothL1Loss
- Combined Loss: Classification Loss + 10 × Bounding Box Loss
- Batch Size: 16
- Epochs: 50

Training and evaluation were performed using GPU acceleration when available.

## Evaluation Metrics

The model was evaluated using:

- Classification Accuracy
- Bounding Box Mean Absolute Error (MAE)
- Intersection over Union (IoU)
- Class-wise Average IoU

## Final Results

| Metric | Result |
|---|---:|
| Validation Accuracy | **86.67%** |
| Average IoU | **0.5339** |
| Bounding Box MAE | **0.0698** |

### Class-wise Results

| Class | Average IoU | IoU ≥ 0.5 |
|---|---:|---:|
| Glasses | 0.5655 | 63.16% |
| Pen | 0.4483 | 40.00% |
| Pencil | 0.4698 | 44.83% |
| Stapler | 0.6249 | 78.57% |

## Experiments and Improvements

Several experiments were conducted to improve model performance:

1. Developed an initial CNN-based object detector.
2. Modified adaptive pooling to retain more spatial information.
3. Introduced a shared fully connected layer and dropout.
4. Experimented with weight decay to improve regularization.
5. Implemented data augmentation using horizontal flipping and color jitter.

Data augmentation produced the best observed validation results, improving classification accuracy and bounding box localization.

## Project Structure

```text
object-detection-from-scratch-using-pytorch/
│
├── objectdetectionfromscratch.ipynb
├── best_detector_augmented.pt
├── no_aug.pt
├── pred_check.png
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/arsh7277/object-detection-from-scratch-using-pytorch.git
```

2. Navigate into the project:

```bash
cd object-detection-from-scratch-using-pytorch
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure the dataset path in the notebook.

5. Open and run `objectdetectionfromscratch.ipynb`.

## Limitations and Future Improvements

- The dataset is relatively small, which may limit generalization.
- Pen and Pencil localization still need improvement.
- More diverse training images could improve detection performance.
- Further experiments with CNN architectures and bounding box regression techniques could improve localization.

## Author

**Arsh**

GitHub: [@arsh7277](https://github.com/arsh7277)

---

*This project was developed as a hands-on implementation of object detection using fundamental deep learning concepts and PyTorch, with a focus on understanding feature extraction, classification, bounding box regression, training, and evaluation from scratch.*
