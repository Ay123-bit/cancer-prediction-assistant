# Cancer Prediction - Model Training & Fine Tuning

Dataset: Breast Cancer Wisconsin (569 patients, 30 features)
Models: Linear Regression (thresholded), Logistic Regression, PCA + Logistic, Sigmoid (from scratch)
Metrics: Accuracy, Precision, Recall, F1 Score, ROC-AUC
Fine tuning: GridSearchCV (5-fold stratified CV, scoring = F1)

Run:
    pip install -r requirements.txt
    python main.py
    python -m src.predict

Educational project only, not a medical diagnosis tool.
