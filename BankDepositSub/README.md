## Project Overview
This project predicts whether a bank customer will subscribe to a term deposit based on demographics, account info, and past banking behavior.  
The dataset used is the **Bank Marketing Data Set** with 17 features and over 45,000 records.  

The model implemented is **Logistic Regression** to classify customers as "yes" (subscribe) or "no" (not subscribe).

## Dataset
- **Source:** Local CSV file `bank-full.csv`
- **Number of records:** 45,211
- **Number of features:** 17 (including target `y`)
- **Features:** `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`, `y`

### Target Variable
- `y = 1` → Customer subscribed  
- `y = 0` → Customer did not subscribe

## Methodology

1. **Data Preprocessing**
   - Converted `y` to numeric (0 = No, 1 = Yes)
   - One-hot encoded categorical features
   - Standardized numerical features using `StandardScaler`
   - Split data into training (80%) and testing (20%) sets

2. **Model Training**
   - Used **Logistic Regression** with `max_iter=1000`
   - Trained the model on training data

3. **Model Evaluation**
   - Metrics: Accuracy, Precision, Recall, F1-score
   - Confusion matrix for prediction analysis
   - Visualizations:
     - Confusion Matrix
     - ROC Curve
     - Precision, Recall, F1-score by class

## Findings
- **Accuracy:** ~90%
- **Class imbalance:** Fewer customers subscribed (`y=1`) than not (`y=0`)
- **Subscribers (`y=1`) metrics:**
  - Precision: ~0.65
  - Recall: ~0.35
  - F1-score: ~0.45
- Model predicts non-subscribers well, subscribers less accurately due to imbalance

### Feature Importance
- `duration` (last contact call length)
- `poutcome_success` (previous campaign outcome)
- `campaign` (number of contacts in this campaign)
- `balance` (average yearly balance)
- `age`

### Visualizations
- Confusion Matrix – compares actual vs predicted
- ROC Curve – shows trade-off between TPR and FPR
- Precision, Recall, F1-score by class – highlights differences between subscribers and non-subscribers

## Conclusion
- Logistic Regression predicts majority class (`y=0`) accurately
- Minority class (`y=1`) predictions can be improved
- Improvements:
  - Oversampling/undersampling
  - Ensemble models (Random Forest, Gradient Boosting)
  - Feature engineering