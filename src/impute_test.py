import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data"
conn = sqlite3.connect(DATA / "sales.db")
df = pd.read_sql("SELECT * FROM weekly", conn, parse_dates=["week"]).iloc[:-1]
conn.close()

X = pd.DataFrame({
    "t": (df["week"] - df["week"].min()).dt.days // 7,
    "week_of_year": df["week"].dt.isocalendar().week.astype(int),
    "units": df["units"].astype(float),
})
hide = np.random.default_rng(42).choice(len(X), 10, replace=False)
truth = X.loc[hide, "units"].copy()
X.loc[hide, "units"] = np.nan

scaler = StandardScaler()
knn = scaler.inverse_transform(
    KNNImputer(n_neighbors=5).fit_transform(scaler.fit_transform(X)))

results = {"Mean": X["units"].mean(), "Median": X["units"].median(),
           "KNN": knn[hide, 2]}
for name, guess in results.items():
    print(name, "average error:", round((truth - guess).abs().mean()))