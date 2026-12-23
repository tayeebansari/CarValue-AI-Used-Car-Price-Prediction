import json
import math
import os
import secrets
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, Response, abort, current_app, redirect, render_template, request, session, url_for

BASE = Path(__file__).parent
LABELS = {"brand": "Brand", "model": "Model", "year": "Manufacturing year",
          "km_driven": "Kilometres driven", "fuel": "Fuel type", "transmission": "Transmission",
          "seller_type": "Seller type", "owner": "Previous owners",
          "mileage": "Mileage (kmpl or km/kg)", "engine": "Engine capacity (CC)",
          "max_power": "Maximum power (bhp)", "seats": "Seats"}


@lru_cache(maxsize=4)
def load_artifacts(model_path, metrics_path):
    # Only load model files you trained yourself: joblib files can run code.
    return joblib.load(model_path), json.loads(Path(metrics_path).read_text())


def artifacts():
    try:
        return load_artifacts(current_app.config["MODEL_PATH"], current_app.config["METRICS_PATH"])
    except Exception:
        current_app.logger.exception("Could not load the model")
        abort(503)


def inr(rupees):
    """Round to the nearest hundred and use Indian digit grouping."""
    digits = str(int(round(rupees, -2)))
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(groups + [tail])


def validate(form, options):
    """Return (clean values, errors)."""
    values, errors = {}, {}
    brand = form.get("brand", "")
    if brand in options["cars"]:
        values["brand"] = brand
    else:
        errors["brand"] = "Choose a brand."
    if form.get("model") in options["cars"].get(brand, {}):
        values["model"] = form["model"]
    else:
        errors["model"] = "Choose a model from the selected brand."
    for name in ("fuel", "seller_type", "transmission", "owner"):
        if form.get(name) in options[name]:
            values[name] = form[name]
        else:
            errors[name] = f"Choose an option for {LABELS[name].lower()}."
    for name, (low, high) in options["ranges"].items():
        low = 0 if name == "km_driven" else low
        try:
            number = float(form.get(name, "").strip())
            if not math.isfinite(number) or not low <= number <= high:
                raise ValueError
            values[name] = int(number) if number.is_integer() else number
        except ValueError:
            errors[name] = f"Enter a number from {low:g} to {high:g}."
    return values, errors


def analyse(model, values, options):
    """Everything on the dashboard that depends on the user's car."""
    listings = pd.read_csv(current_app.config["LISTINGS_PATH"], dtype={"model": str})
    same = listings[(listings.brand == values["brand"]) & (listings.model == values["model"])]

    def what_if(field, points):
        rows = pd.DataFrame([{**values, field: p} for p in points])
        return [{"x": p, "y": round(float(y))} for p, y in zip(points, model.predict(rows))]

    year = int(values["year"])
    years = range(int(min(same.year.min(), year)), int(max(same.year.max(), year)) + 1)
    top_km = max(150000, int(values["km_driven"]))
    price = what_if("year", [year])[0]["y"]
    closest = same.assign(gap=(same.year - year).abs() * 20000
                          + (same.km_driven - values["km_driven"]).abs()).nsmallest(5, "gap")
    return {
        "price": price, "count": len(same),
        "low": same.selling_price.min(), "median": same.selling_price.median(),
        "high": same.selling_price.max(), "closest": closest.to_dict("records"),
        "charts": {
            "years": what_if("year", list(years)),
            "km": what_if("km_driven", [round(top_km * i / 10) for i in range(11)]),
            "listings": [{"x": int(r.year), "y": int(r.selling_price)} for r in same.itertuples()],
            "you": {"x": year, "y": price}}}


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        MODEL_PATH=str(BASE / "models" / "car_price_model.pkl"),
        METRICS_PATH=str(BASE / "models" / "model_metrics.json"),
        LISTINGS_PATH=str(BASE / "models" / "listings.csv"),
        SESSION_COOKIE_SAMESITE="Lax", MAX_CONTENT_LENGTH=16 * 1024)
    app.config.update(config or {})
    app.jinja_env.filters["inr"] = inr

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        model, metrics = artifacts()
        session.setdefault("csrf", secrets.token_hex(16))
        errors = {}
        if request.method == "POST":
            if not secrets.compare_digest(request.form.get("csrf", "").encode(),
                                          session["csrf"].encode()):
                abort(400)
            values, errors = validate(request.form, metrics["options"])
            if not errors:
                session["car"] = values
                return redirect(url_for("result"))
        return render_template("predict.html", options=metrics["options"], errors=errors,
                               form=request.form, labels=LABELS), 400 if errors else 200

    @app.get("/result")
    def result():
        values = session.get("car")
        if not values:
            return redirect(url_for("predict"))
        model, metrics = artifacts()
        details = [(label, values[key]) for key, label in LABELS.items()]
        return render_template("result.html", details=details, mae=metrics["mae"],
                               car=analyse(model, values, metrics["options"]))

    @app.get("/reset")
    def reset():
        session.pop("car", None)
        return redirect(url_for("predict"))

    @app.get("/dashboard")
    def dashboard():
        try:
            metrics = json.loads(Path(app.config["METRICS_PATH"]).read_text())
        except (OSError, ValueError):
            return render_template("dashboard.html", m=None, car=None)
        car, values = None, session.get("car")
        if values:
            car = analyse(artifacts()[0], values, metrics["options"])
        return render_template("dashboard.html", m=metrics, car=car, values=values)

    @app.get("/about")
    def about():
        return render_template("about.html")

    @app.get("/download-report")
    def download_report():
        values = session.get("car")
        if not values:
            abort(404)
        model, metrics = artifacts()
        car = analyse(model, values, metrics["options"])
        lines = ["CarValue AI - Price estimate report",
                 f"Generated: {datetime.now():%d %b %Y, %H:%M}", "",
                 f"Estimated resale price: {inr(car['price'])}",
                 f"Listings of this model in the data: {car['count']}",
                 f"Their range: {inr(car['low'])} to {inr(car['high'])} (median {inr(car['median'])})", ""]
        lines += [f"{label}: {values[key]}" for key, label in LABELS.items()]
        lines += ["", f"Average test error of the model: {inr(metrics['mae'])}",
                  "Estimate from historical listings (cars up to 2020), not a current quotation."]
        return Response("\n".join(lines), mimetype="text/plain; charset=utf-8", headers={
            "Content-Disposition": "attachment; filename=carvalue_report.txt"})

    messages = {400: "Your form session expired. Open the prediction page and try again.",
                404: "Nothing to show here. To download a report, make a prediction first.",
                413: "That request is too large.",
                500: "Something went wrong on our side. Try again.",
                503: "The model is not available. Run python train_model.py, then restart."}
    for code, text in messages.items():
        app.register_error_handler(
            code, lambda e, c=code, t=text: (render_template("base.html", error=t), c))
    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
