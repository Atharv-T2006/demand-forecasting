import sqlite3
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA = Path(__file__).resolve().parent.parent / "data"
conn = sqlite3.connect(DATA / "sales.db")
df = pd.read_sql("SELECT * FROM weekly", conn, parse_dates=["week"])
conn.close()

s = df.set_index("week")["units"].iloc[:-1]   # drop partial week
s = s.asfreq("W-MON", fill_value=0)           # show missing weeks as 0
print("Missing weeks:", list(s[s == 0].index.date))

actual = s[-13:]                              # test on last 13 weeks
for name, lag in [("Last week", 1), ("Same week last year", 52)]:
    forecast = s.shift(lag)[-13:]
    wape = (actual - forecast).abs().sum() / actual.sum()
    print(f"{name}: WAPE = {wape:.1%}")

s.plot(figsize=(12, 4), title="Weekly units sold")
plt.tight_layout()
plt.savefig(DATA / "weekly_units.png")
print("Chart saved")