import sqlite3
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
conn = sqlite3.connect(ROOT / "data" / "sales.db")
df = pd.read_sql("SELECT * FROM weekly", conn, parse_dates=["week"])
conn.close()

s = df.set_index("week")["units"].iloc[:-1].asfreq("W-MON", fill_value=0)
X = pd.DataFrame({f"lag_{n}": s.shift(n) for n in [1, 2, 3, 4]})
X["avg_4"] = s.shift(1).rolling(4).mean()
X["week_of_year"] = s.index.isocalendar().week.astype(int)
X = X.dropna()

model = Ridge().fit(X, s.loc[X.index])
joblib.dump({"model": model, "history": s.tail(4)}, ROOT / "models" / "model.joblib")
print("Model saved")