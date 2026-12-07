
from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load feature columns
with open('feature_columns.pkl', 'rb') as file:
    feature_columns = pickle.load(file)


# Home page
@app.route('/')
def home():
    return render_template('home.html')


# Prediction page
@app.route('/prediction')
def prediction():
    return render_template(
        'prediction.html',
        features=feature_columns
    )


# Prediction
@app.route('/predict', methods=['POST'])
def predict():

    input_data = {}

    for feature in feature_columns:
        value = request.form.get(feature)

        if value is None or value.strip() == "":
            return "Please enter all feature values."

        try:
            input_data[feature] = float(value)
        except ValueError:
            return f"Invalid value for {feature}. Please enter a number."

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Ensure correct feature order
    input_df = input_df[feature_columns]

    # Predict revenue
    prediction = model.predict(input_df)[0]

    return render_template(
        'result.html',
        prediction=round(prediction, 2)
    )


if __name__ == '__main__':
    app.run(debug=True)
