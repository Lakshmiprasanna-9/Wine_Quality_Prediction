
from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained classification model
with open("minpro2_classification.pkl", "rb") as f:
    model = pickle.load(f)

# Input features in the same order as model training
features = [
    'fixed acidity',
    'volatile acidity',
    'citric acid',
    'residual sugar',
    'chlorides',
    'free sulfur dioxide',
    'total sulfur dioxide',
    'density',
    'pH',
    'sulphates',
    'alcohol'
]

# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:
        fixed_acidity = float(request.form["fixed acidity"])
        volatile_acidity = float(request.form["volatile acidity"])
        citric_acid = float(request.form["citric acid"])
        residual_sugar = float(request.form["residual sugar"])
        chlorides = float(request.form["chlorides"])
        free_sulfur_dioxide = float(request.form["free sulfur dioxide"])
        total_sulfur_dioxide = float(request.form["total sulfur dioxide"])
        density = float(request.form["density"])
        ph = float(request.form["pH"])
        sulphates = float(request.form["sulphates"])
        alcohol = float(request.form["alcohol"])

        input_data = pd.DataFrame([[
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            ph,
            sulphates,
            alcohol
        ]], columns=features)

        prediction = model.predict(input_data)[0]

        prediction = int(prediction)

        # Get prediction confidence if supported
        confidence = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            confidence = round(float(max(probabilities)) * 100, 2)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Wine Quality: {prediction}",
            confidence=confidence
        )

    except ValueError:
        return render_template(
            "index.html",
            error="Please enter valid numerical values."
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
