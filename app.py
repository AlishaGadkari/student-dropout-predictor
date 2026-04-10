from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    attendance = float(request.form["attendance"])
    grade = float(request.form["grade"])
    assignments = float(request.form["assignments"])

    features = np.array([[attendance, grade, assignments]])
    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "⚠️ High Risk of Dropout"
    else:
        result = "✅ Low Risk of Dropout"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)