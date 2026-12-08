import sqlite3
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
conn = sqlite3.connect(DATA / "sales.db")
print(pd.read_sql("""SELECT Invoice, Description, Quantity, InvoiceDate
                     FROM clean ORDER BY Quantity DESC LIMIT 10""", conn))
w = pd.read_sql("SELECT week, units FROM weekly", conn).iloc[:-1]
conn.close()

q1, q3 = w["units"].quantile([0.25, 0.75])
high = q3 + 1.5 * (q3 - q1)          # IQR rule
print("Upper limit:", round(high))
print(w[w["units"] > high])