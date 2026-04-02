# Pneumonia Detection Using Transfer Learning (MobileNetV2)

## Project Overview
This project classifies pediatric chest X-ray images into **Pneumonia** and **Normal** categories using deep learning.  
It leverages **transfer learning** with **MobileNetV2** to extract image features and train a binary classifier.

## Dataset
- **Source**: Local folders `train`, `val`, and `test` inside the project folder  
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
   - Loaded datasets using TensorFlow `image_dataset_from_directory`.  
   - Used prefetching to optimize input pipeline.

2. **Model Training**
   - **Base model**: MobileNetV2 (pre-trained on ImageNet, `include_top=False`)  
   - Frozen base layers to retain learned features.  
   - **Custom classification head**:
     - `GlobalAveragePooling2D()`  
     - `Dropout(0.4-0.5)`  
     - `Dense(1, activation='sigmoid')` with `L2` regularization
   - Compiled using:
     - Optimizer: `Adam`
     - Loss: `binary_crossentropy`
     - Metrics: `accuracy`
   - Early stopping implemented to prevent overfitting.

3. **Fine-tuning**
   - Unfroze the last **25-30 layers** of MobileNetV2.  
   - Recompiled model with a smaller learning rate.  
   - Continued training to improve performance.

4. **Model Evaluation**
   - Metrics: **Accuracy**  
   - Confusion matrix for class predictions  
   - ROC curve to assess binary classification performance  
   - Visualizations:
     - Training & Validation Accuracy/Loss curves  
     - Confusion Matrix  
     - ROC Curve  

## Findings

- The model achieves good overall accuracy on the test set.  
- **Pneumonia class performance** may be lower than Normal class due to class imbalance.  
- The pipeline demonstrates the potential for automated pediatric pneumonia detection from X-rays.

### Key Considerations
- **Class imbalance** may require further techniques (e.g., oversampling, weighted loss).  
- Fine-tuning additional layers can improve accuracy.  
- Dropout and L2 regularization help prevent overfitting.  
- Data augmentation can enhance generalization.