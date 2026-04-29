# ASL Fingerspelling Recognition System

A deep learning project that recognizes American Sign Language (ASL) fingerspelling letters (A-Z) using transfer learning with MobileNetV2 and a custom attention mechanism.

## 🎯 Project Overview

This project demonstrates building a computer vision model to classify ASL fingerspelling letters from images. It showcases practical skills in:

- **Deep Learning** with TensorFlow/Keras
- **Transfer Learning** using MobileNetV2
- **Custom Neural Network Layers** (Attention Layer)
- **Data Augmentation** techniques
- **Model Fine-tuning** strategies

## 🛠 Tech Stack

| Category | Technology |
|----------|------------|
| Framework | TensorFlow / Keras |
| Pre-trained Model | MobileNetV2 (ImageNet weights) |
| Language | Python |
| Data Processing | NumPy, OpenCV (optional) |
| Visualization | Matplotlib |

## 📁 Project Structure

```
isl_letter_translation-main/
├── README.md                 # Project documentation
├── class_indices.json        # Class label mappings (A-Z)
├── fingerspelling.ipynb      # Main training notebook
├── isl.h5                    # Trained model file
└── merged_dataset/           # Training & test data
    ├── train/                # Training images (A-Z folders)
    └── test/                 # Validation images (A-Z folders)
```

## 📊 What I Learned

### 1. Transfer Learning
- Used MobileNetV2 pre-trained on ImageNet as a feature extractor
- Froze base model layers initially, then selectively unfroze for fine-tuning
- Understood how to adapt pre-trained models for custom classification tasks

### 2. Custom Neural Network Layers
- Implemented a custom `AttentionLayer` that applies channel-wise attention
- Learned how to create custom Keras layers with `get_config()` for model serialization

### 3. Data Augmentation
- Applied multiple augmentation techniques: rotation, zoom, flip, brightness, shear
- Understood how augmentation improves model generalization

### 4. Model Training Strategies
- Two-phase training: initial training + fine-tuning
- Used learning rate scheduling (1e-4 → 1e-5)
- Implemented early stopping to prevent overfitting

### 5. Best Practices
- Image preprocessing with `preprocess_input`
- Regularization (L2) and Dropout for preventing overfitting
- Model serialization and loading

## 🚀 How to Run

### Prerequisites
```bash
pip install tensorflow numpy matplotlib
```

### Training
1. Open `fingerspelling.ipynb` in Jupyter Notebook or Google Colab
2. Ensure dataset is in the `merged_dataset/` folder
3. Run all cells sequentially

### Inference Example
```python
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = tf.keras.models.load_model('isl.h5')

# Preprocess image
img = image.load_img('path/to/image.jpg', target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
prediction = model.predict(img_array)
class_idx = np.argmax(prediction[0])
letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
print(f"Predicted letter: {letters[class_idx]}")
```

## 📈 Model Architecture

```
MobileNetV2 (Pre-trained, frozen)
    ↓
Custom Attention Layer
    ↓
GlobalAveragePooling2D
    ↓
Dense (128, ReLU, L2 regularization)
    ↓
Dropout (0.5)
    ↓
Dense (26, Softmax) → A-Z Classification
```
