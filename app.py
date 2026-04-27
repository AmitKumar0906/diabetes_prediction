import numpy as np
from flask import Flask, request, render_template
import joblib

app = Flask(__name__)

# ✅ Load trained model and scaler
model = joblib.load("model.pkl")
sc = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ✅ Read values in SAME order as training
        glucose = float(request.form['glucose'])
        skin_thickness = float(request.form['skin_thickness'])
        insulin = float(request.form['insulin'])
        age = float(request.form['age'])

        final_features = np.array([[glucose, skin_thickness, insulin, age]])

        # ✅ Scale input
        final_features_scaled = sc.transform(final_features)

        # ✅ Prediction
        prediction = model.predict(final_features_scaled)

        if prediction[0] == 1:
            pred = "You have Diabetes, please consult a Doctor."
        else:
            pred = "You don't have Diabetes."

        return render_template('index.html', prediction_text=pred)

    except Exception as e:
        return render_template('index.html', prediction_text="Error: " + str(e))

if __name__ == "__main__":
    app.run(debug=True)
