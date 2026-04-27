#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import joblib

# ✅ Load Dataset
dataset = pd.read_csv('diabetes.csv')

# ✅ Feature Selection (Glucose, SkinThickness, Insulin, Age)
dataset_X = dataset.iloc[:, [1, 3, 4, 7]].values
dataset_Y = dataset.iloc[:, 8].values

# ✅ Feature Scaling
from sklearn.preprocessing import MinMaxScaler
sc = MinMaxScaler(feature_range=(0, 1))
dataset_scaled = sc.fit_transform(dataset_X)

X = pd.DataFrame(dataset_scaled)
Y = dataset_Y

# ✅ Train-Test Split
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.20,
    random_state=42,
    stratify=dataset['Outcome']
)

# ✅ Train Model (SVM)
from sklearn.svm import SVC
svc = SVC(kernel='linear', random_state=42)
svc.fit(X_train, Y_train)

# ✅ Accuracy
accuracy = svc.score(X_test, Y_test)
print("Model Accuracy:", accuracy)

# ✅ Save Model & Scaler
joblib.dump(svc, "model.pkl")
joblib.dump(sc, "scaler.pkl")

print("Model and Scaler saved successfully!")
