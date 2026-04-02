# Bank Term Deposit Prediction using Logistic Regression

## Project Overview
This project aims to predict whether a bank customer will subscribe to a term deposit based on their demographics, account information, and past banking behavior. The dataset used is the **Bank Marketing Data Set**, containing 17 attributes and over 45,000 customer records.  

The model uses **Logistic Regression** to classify whether a customer will say "yes" or "no" to a term deposit.

## Dataset
- **Source**: Local CSV file `bank-full.csv`
- **Number of records**: 45,211
- **Number of features**: 17 (including target variable `y`)
- **Features**: `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`, and target `y`.

### Target Variable
- `y` = 1 (customer subscribed)  
- `y` = 0 (customer did not subscribe)

## Methodology

1. **Data Preprocessing**
   - Converted the target variable `y` to numeric values (0 = No, 1 = Yes).  
   - One-hot encoded categorical features to prepare them for the Logistic Regression model.  
   - Standardized numerical features using `StandardScaler`.  
   - Split data into training (80%) and testing (20%) sets, maintaining class balance.

2. **Model Training**
   - Used **Logistic Regression** with a maximum of 1000 iterations.  
   - Trained the model on the training set.  

3. **Model Evaluation**
   - Metrics used: Accuracy, Precision, Recall, F1-score.  
   - Confusion matrix to understand true positives, true negatives, false positives, and false negatives.  
   - Visualizations:
     - Confusion Matrix
     - ROC Curve
     - Precision, Recall, and F1-score by class

## Findings

- **Accuracy**: ~90%
- **Class imbalance observed**: Much fewer customers subscribed (`y=1`) compared to not subscribed (`y=0`).  
- **Precision & Recall for `y=1` (subscribed)**:
  - Precision: ~0.65
  - Recall: ~0.35
  - F1-score: ~0.45
- The model performs very well for predicting `y=0` but less effectively for `y=1`. This is expected due to class imbalance.

### Feature Importance
Top features influencing subscription decisions:
- `duration` (call duration in seconds)
- `poutcome_success` (outcome of previous marketing campaign)
- `campaign` (number of contacts performed during this campaign)
- `balance` (average yearly balance)
- `age`

### Visualizations
- **Confusion Matrix**: Shows model’s predictions vs actual labels.  
- **ROC Curve**: Evaluates the trade-off between true positive rate and false positive rate.  
- **Precision vs Recall vs F1-score by class**: Highlights performance differences for subscribed vs non-subscribed customers.

## Conclusion
- The Logistic Regression model can predict customer subscription with high accuracy for the majority class (`y=0`).  
- Performance for the minority class (`y=1`) is lower due to class imbalance.  
- Further improvements can be made using techniques such as:
  - Oversampling or undersampling
  - Using more complex models like Random Forest or Gradient Boosting
  - Feature engineering



