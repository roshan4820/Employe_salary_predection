from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import math
from pathlib import Path

app = Flask(__name__, template_folder="Templates")

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "Notebook" / "salary_prediction_model.pkl"
)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

    try:
        experience = float(data["experience"])

        if not math.isfinite(experience) or experience < 0:
            raise ValueError

    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "Invalid experience"}), 400

    new_data = pd.DataFrame({
        "YearsExperience": [experience]
    })

    salary = model.predict(new_data)[0]

    return jsonify({
        "salary": round(float(salary), 2)
    })


if __name__ == "__main__":
    app.run(debug=True)
