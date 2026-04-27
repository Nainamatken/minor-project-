from __future__ import annotations

from flask import Flask, render_template, request

from model import build_feature_vector, load_artifacts


app = Flask(__name__)

# Load trained model + feature order at startup.
model, feature_columns = load_artifacts("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


def _get_float(form: dict[str, str], key: str) -> float:
    raw = form.get(key)
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"Missing required input: {key}")
    return float(raw)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read all inputs using the same canonical feature names used in training.
        input_values = {col: _get_float(request.form, col) for col in feature_columns}
        features = build_feature_vector(input_values, feature_columns)

        # Probability of heart disease = class 1 probability.
        proba = model.predict_proba(features)[0]
        risk_pct = float(proba[1]) * 100.0

        if risk_pct <= 30:
            risk_level = "Low Risk"
        elif risk_pct <= 70:
            risk_level = "Moderate Risk"
        else:
            risk_level = "High Risk"

        return render_template(
            "result.html",
            risk_pct=round(risk_pct),
            risk_level=risk_level,
        )
    except Exception as e:
        return render_template("result.html", error=f"{e}")


if __name__ == "__main__":
    app.run(debug=True)