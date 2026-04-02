# Pneumonia Detection Using Transfer Learning (MobileNetV2)

## Project Overview
This project aims to classify pediatric chest X-ray images into **Pneumonia** and **Normal** categories using deep learning.  
The model leverages **transfer learning** with **MobileNetV2** to extract image features and train a binary classifier.

## Dataset
- **Source**: Local folders `train`, `val`, and `test` inside the project folder  
- **Number of images**: 5,863  
- **Classes**: `Pneumonia`, `Normal`  
- **Folder structure**:
train/          <-- Training images
    Pneumonia/  <-- Images with pneumonia
    Normal/     <-- Normal images

val/            <-- Validation images
    Pneumonia/  <-- Images with pneumonia
    Normal/     <-- Normal images

test/           <-- Test images
    Pneumonia/  <-- Images with pneumonia
    Normal/     <-- Normal images

- Images are **anterior-posterior X-rays** from pediatric patients aged 1–5 years.

### Target Variable
- `0` = Normal  
- `1` = Pneumonia

## Methodology

1. **Data Preprocessing**
 - Resized images to **224×224** to match MobileNetV2 input.  
 - Applied `preprocess_input` for normalization.  
 - Loaded datasets using TensorFlow `image_dataset_from_directory`.  
 - Used prefetching to optimize input pipeline.

2. **Model Training**
 - **Base model**: MobileNetV2 (pre-trained on ImageNet, `include_top=False`)  
 - Frozen base layers to retain learned features.  
 - **Custom classification head**:
   - `GlobalAveragePooling2D()`  
   - `Dropout(0.3)`  
   - `Dense(1, activation='sigmoid')` for binary classification
 - Compiled using:
   - Optimizer: `Adam`
   - Loss: `binary_crossentropy`
   - Metrics: `accuracy`
 - Early stopping implemented to prevent overfitting.

3. **Model Evaluation**
 - Metrics: Accuracy, Precision, Recall, F1-score  
 - Confusion matrix to evaluate class predictions.  
 - Visualizations:
   - Confusion Matrix
   - ROC Curve
   - Training & Validation Loss and Accuracy curves

## Findings

- The model shows good overall accuracy on the test set.  
- **Pneumonia class performance** is lower than Normal class due to class imbalance.  
- The model can serve as an initial tool for automated detection of pediatric pneumonia from X-rays.  

### Key Considerations
- **Class imbalance** may require further techniques (e.g., oversampling, weighted loss).  
- Fine-tuning additional layers of MobileNetV2 can improve accuracy.  
- Data augmentation can enhance generalization.
