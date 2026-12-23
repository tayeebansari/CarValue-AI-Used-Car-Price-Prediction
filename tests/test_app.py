import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import create_app, inr  # noqa: E402
from train_model import clean_data  # noqa: E402

VALID = {"brand": "Mahindra", "model": "Thar", "year": "2017", "km_driven": "30000",
         "fuel": "Diesel", "seller_type": "Individual", "transmission": "Manual",
         "owner": "First Owner", "mileage": "16.5", "engine": "2498", "max_power": "105", "seats": "6"}


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


def post(client, data):
    client.get("/predict")
    with client.session_transaction() as s:
        token = s["csrf"]
    return client.post("/predict", data={**data, "csrf": token},
                       follow_redirects=True)


@pytest.mark.parametrize("url", ["/", "/predict", "/dashboard", "/about",
                                 "/static/css/style.css", "/static/js/script.js"])
def test_pages(client, url):
    assert client.get(url).status_code == 200


def test_valid_prediction_and_report(client):
    response = post(client, VALID)
    assert response.status_code == 200
    assert "Estimated resale price" in response.text
    report = client.get("/download-report")
    assert report.status_code == 200
    assert "attachment" in report.headers["Content-Disposition"]
    assert "Thar" in report.text
    assert "Your Mahindra Thar" in client.get("/dashboard").text


@pytest.mark.parametrize("brand,model", [("BMW", "X1"), ("Audi", "A4"),
                                         ("Mercedes-Benz", "E-Class"), ("Toyota", "Fortuner")])
def test_big_brands(client, brand, model):
    response = post(client, {**VALID, "brand": brand, "model": model})
    assert response.status_code == 200
    assert f"Your {brand} {model}" in client.get("/dashboard").text


@pytest.mark.parametrize("field,value", [
    ("year", "1900"), ("year", "abc"), ("engine", "nan"), ("max_power", "inf"),
    ("km_driven", "-1"), ("fuel", "Water"), ("model", "City"), ("owner", "")])
def test_invalid_input(client, field, value):
    assert post(client, {**VALID, field: value}).status_code == 400


def test_empty_form(client):
    assert post(client, {}).status_code == 400


def test_missing_csrf(client):
    assert client.post("/predict", data=VALID).status_code == 400


def test_report_needs_prediction(client):
    assert client.get("/download-report").status_code == 404


def test_missing_model(tmp_path):
    app = create_app({"MODEL_PATH": str(tmp_path / "no.pkl")})
    response = app.test_client().get("/predict")
    assert response.status_code == 503
    assert "Traceback" not in response.text


def test_missing_metrics(tmp_path):
    app = create_app({"METRICS_PATH": str(tmp_path / "no.json")})
    assert "unavailable" in app.test_client().get("/dashboard").text


def test_cleaning():
    df, report = clean_data(pd.read_csv(ROOT / "dataset" / "cars.csv"))
    assert report["raw_rows"] == 8128 and report["duplicates_removed"] == 1202
    assert {"BMW", "Audi", "Mercedes-Benz"} <= set(df["brand"])
    saved = json.loads((ROOT / "models" / "model_metrics.json").read_text())
    assert saved["cleaning"] == report


def test_inr():
    assert inr(1250000) == "₹12,50,000"


def test_return_to_result_then_reset(client):
    post(client, VALID)
    client.get("/dashboard")
    assert "Estimated resale price" in client.get("/result").text
    client.get("/reset")
    assert client.get("/result").status_code == 302
    assert "Your Mahindra Thar" not in client.get("/dashboard").text
