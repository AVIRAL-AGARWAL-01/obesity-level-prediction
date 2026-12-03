# Lifestyle, Habits and Health Indicators: Weight Category Prediction

Multi-class classification of weight category using Python, Pandas and scikit-learn.

## Data
"Estimation of Obesity Levels Based on Eating Habits and Physical Condition"
(UCI Machine Learning Repository). Target column: `NObeyesdad`.
Save the CSV as `obesity.csv` in this folder. Much of this dataset is synthetically
generated (SMOTE), so scores may not carry over to real populations.

## Run
    pip install -r requirements.txt
    python train.py obesity.csv

## Method
1. EDA: summary statistics, missing values, class balance, correlations.
2. Preprocessing: duplicate removal, scaling, one-hot encoding.
3. Feature selection: ANOVA F-test (SelectKBest), tuned inside cross-validation.
4. Models: logistic regression, KNN, SVM, random forest, gradient boosting.
5. Selection: 5-fold stratified CV on macro F1; final check on a 20% held-out test set.
6. Two experiments: all features, and without Height and Weight.

## Results
All tables, plots and models are written to `results/`.
Add your scores here after running on the real data.
