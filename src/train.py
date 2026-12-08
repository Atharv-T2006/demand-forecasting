import sqlite3
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

DATA = Path(__file__).resolve().parent.parent / "data"
conn = sqlite3.connect(DATA / "sales.db")
df = pd.read_sql("SELECT * FROM weekly", conn, parse_dates=["week"])
conn.close()

s = df.set_index("week")["units"].iloc[:-1].asfreq("W-MON", fill_value=0)

# features use only past weeks
X = pd.DataFrame({f"lag_{n}": s.shift(n) for n in [1, 2, 3, 4]})
X["avg_4"] = s.shift(1).rolling(4).mean()
X["week_of_year"] = s.index.isocalendar().week.astype(int)
X = X.dropna()
y = s.loc[X.index]

def wape(actual, pred):
    return (actual - pred).abs().sum() / actual.sum()

def evaluate(model, start, end, cap=False):
    preds = []
    for i in range(start, end):
        target = y.iloc[:i]
        if cap:   # limit from past weeks only, so no leakage
            q1, q3 = target.quantile([0.25, 0.75])
            target = target.clip(upper=q3 + 1.5 * (q3 - q1))
        model.fit(X.iloc[:i], target)
        preds.append(model.predict(X.iloc[[i]])[0])
    return wape(y.iloc[start:end], preds)

n = len(X)
models = {"Ridge": Ridge(),
          "Random forest": RandomForestRegressor(n_estimators=100, random_state=42)}

for name, model in models.items():
    for cap in [False, True]:
        print(name, "capped" if cap else "raw",
              f"validation: {evaluate(model, n-26, n-13, cap):.1%}",
              f"test: {evaluate(model, n-13, n, cap):.1%}")
        
for label, a, b in [("validation", n-26, n-13), ("test", n-13, n)]:
    score = wape(y.iloc[a:b], X["lag_1"].iloc[a:b])
    print("Baseline", label, f"{score:.1%}")


import mlflow

mlflow.set_tracking_uri("sqlite:///" + (DATA / "mlflow.db").as_posix())
mlflow.set_experiment("demand-forecasting")

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        mlflow.log_params(model.get_params())
        mlflow.log_metric("validation_wape", evaluate(model, n-26, n-13))
        mlflow.log_metric("test_wape", evaluate(model, n-13, n))