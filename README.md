# CarValue AI: Used Car Price Prediction

A Flask web application that estimates the resale price of a used car in Indian Rupees using a Random Forest model.

## Screenshots

### Home page
![Home page](screenshots/home.png)

### Prediction form
![Prediction form](screenshots/predict.png)

### Prediction result
![Prediction result](screenshots/result.png)

### Dashboard
![Dashboard](screenshots/dashboard.png)

## Features
- Price prediction with input validation
- Typical specifications filled in when you choose a model
- Dashboard that compares your car with similar listings
- Model performance metrics and charts
- Downloadable prediction report
- Dark and light theme, saved in the browser

## Objectives
- Predict used car resale prices from vehicle details.
- Train and evaluate a machine learning model on real data.
- Provide a simple web interface with charts and reports.

## Technology Stack
- **Backend:** Python, Flask
- **Machine learning:** Scikit-learn, Pandas, NumPy, Joblib
- **Frontend:** HTML, CSS, JavaScript, Chart.js
- **Testing:** Pytest

## Dataset
CarDekho used-car listings (`Car details v3.csv`, saved as `dataset/cars.csv`), taken from the public GitHub repository [ujoshidev/Vechicle_PricePrediction](https://github.com/ujoshidev/Vechicle_PricePrediction).

- 8,128 rows, with 6,926 left after removing 1,202 duplicates
- **Inputs:** brand, model, year, kilometres driven, fuel, seller type, transmission, owner, mileage, engine, maximum power, seats
- **Target:** selling price in rupees

## How It Works
1. Duplicate and invalid rows are removed.
2. Categories are one-hot encoded, and missing specifications are filled with training-data medians.
3. The data is split into 80% training and 20% testing (`random_state=42`).
4. A Random Forest with 200 trees learns the logarithm of the price.
5. The saved model predicts the price for the details you enter.

## Model Performance
| Metric | Value |
|---|---|
| R² (test data) | 0.926 |
| Mean absolute error | ₹72,200 |
| Root mean squared error | ₹1,27,800 |
| 5-fold cross-validation R² | 0.877 ± 0.048 |

For luxury brands, the average error is about ₹5.1 lakh (21 test cars).

## Installation
Requires Python 3.10 or newer. In the VS Code terminal on Windows:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Open http://127.0.0.1:5000/

## Testing
```
python -m pytest
```

## Project Structure
```
CarValue_AI/
├── app.py
├── train_model.py
├── requirements.txt
├── render.yaml
├── dataset/
├── models/
├── screenshots/
├── static/
├── templates/
└── tests/
```

## Troubleshooting
- **Activation blocked in PowerShell:** run `Set-ExecutionPolicy -Scope Process RemoteSigned`.
- **Model is not available:** run `python train_model.py` again.
- **Charts missing:** check your internet connection, as Chart.js loads online.
- **Port 5000 busy:** run `flask --app app run --port 5001`.

## Limitations
- The data only goes up to 2020, so prices may not match today's market.
- Car condition, accident history and location are not considered.
- Estimates are less reliable for luxury and rarely listed cars.