from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parent.parent
bundle = joblib.load(ROOT / "models" / "model.joblib")
app = FastAPI(title="Demand Forecasting API")

@app.get("/forecast")
def forecast():
    s = bundle["history"]
    week = s.index[-1] + pd.Timedelta(weeks=1)
    last = s.values[::-1]          # newest first
    row = pd.DataFrame([{**{f"lag_{i+1}": last[i] for i in range(4)},
                         "avg_4": last.mean(),
                         "week_of_year": week.isocalendar()[1]}])
    units = bundle["model"].predict(row)[0]
    return {"week": str(week.date()), "predicted_units": round(float(units))}

@app.get("/")
def home():
    return {"message": "API is running. Open /docs to test it."}