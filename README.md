📌 Project Overview

This project is a Machine Learning-based Web Application that predicts whether a person has diabetes or not based on key health parameters.

The model is trained using a dataset and deployed using a Flask web application, where users can input their health data and get instant predictions.

🚀 Features
Predict diabetes using ML model (SVM)
Simple and user-friendly web interface
Real-time prediction
Input validation with error handling
Scaled input data for better accuracy
🧠 Machine Learning Model
Algorithm Used: Support Vector Machine (SVM)
Kernel: Linear
Feature Scaling: MinMaxScaler
Train-Test Split: 80% Training / 20% Testing

The model is trained using selected features:

Glucose
Skin Thickness
Insulin
Age
📊 Dataset
Dataset used: Diabetes Dataset
Contains medical predictor variables and outcome (0 or 1)

```
🏗️ Project Structure
📁 Diabetes-Prediction-App
│── app.py                # Flask application
│── model.py             # Model training script
│── model.pkl            # Trained ML model
│── scaler.pkl           # Scaler for preprocessing
│── diabetes.csv         # Dataset
│── templates/
│     └── index.html     # Frontend UI
│── static/
│     └── css/
│           └── style.css
│── diabetes.ipynb       # Notebook (experiments)
```
