
from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
with open("minpro1_reg.pkl", "rb") as f:
    model = pickle.load(f)

# City mapping (same order as training)
cities = [
    'Shoreline', 'Seattle', 'Kent', 'Bellevue', 'Redmond',
    'Maple Valley', 'North Bend', 'Lake Forest Park', 'Sammamish',
    'Auburn', 'Des Moines', 'Bothell', 'Federal Way', 'Kirkland',
    'Issaquah', 'Woodinville', 'Normandy Park', 'Fall City', 'Renton',
    'Carnation', 'Snoqualmie', 'Duvall', 'Burien', 'Covington',
    'Inglewood-Finn Hill', 'Kenmore', 'Newcastle', 'Mercer Island',
    'Black Diamond', 'Ravensdale', 'Clyde Hill', 'Algona', 'Skykomish',
    'Tukwila', 'Vashon', 'Yarrow Point', 'SeaTac', 'Medina',
    'Enumclaw', 'Snoqualmie Pass', 'Pacific', 'Beaux Arts Village',
    'Preston', 'Milton'
]

city_dict = {}

i = 0
for city in cities:
    city_dict[city] = i
    i = i + 1


@app.route("/")
def home():
    return render_template("index.html", cities=cities)


@app.route("/predict", methods=["POST"])
def predict():

    bedrooms = float(request.form["bedrooms"])
    bathrooms = float(request.form["bathrooms"])
    sqft_living = float(request.form["sqft_living"])
    sqft_lot = float(request.form["sqft_lot"])
    floors = float(request.form["floors"])
    waterfront = int(request.form["waterfront"])
    view = int(request.form["view"])
    condition = int(request.form["condition"])
    sqft_above = float(request.form["sqft_above"])
    sqft_basement = float(request.form["sqft_basement"])
    yr_built = int(request.form["yr_built"])
    yr_renovated = int(request.form["yr_renovated"])

    city = request.form["city"]
    city = city_dict[city]

    # Assuming USA was encoded as 0
    country = 0

    input_data = pd.DataFrame([[
        bedrooms, bathrooms, sqft_living, sqft_lot,
        floors, waterfront, view, condition,
        sqft_above, sqft_basement, yr_built,
        yr_renovated, city, country
    ]], columns=[
        'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot',
        'floors', 'waterfront', 'view', 'condition',
        'sqft_above', 'sqft_basement', 'yr_built',
        'yr_renovated', 'city', 'country'
    ])

    prediction = model.predict(input_data)[0]

    prediction = round(float(prediction), 2)

    return render_template(
        "index.html",
        cities=cities,
        prediction_text=f"Predicted House Price: ${prediction:,.2f}"
    )


if __name__ == "__main__":
    app.run(debug=True)
