import sqlite3
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
conn = sqlite3.connect(DATA / "sales.db")

conn.executescript("""
DROP TABLE IF EXISTS clean;
CREATE TABLE clean AS
SELECT DISTINCT * FROM transactions
WHERE Invoice NOT LIKE 'C%' AND Quantity > 0
  AND Price > 0 AND StockCode GLOB '[0-9]*';

-- outliers: very large orders that were cancelled
DELETE FROM clean
WHERE Quantity >= 10000
  AND ("Customer ID", StockCode, Quantity) IN (
      SELECT "Customer ID", StockCode, -Quantity
      FROM transactions WHERE Invoice LIKE 'C%');

DROP TABLE IF EXISTS weekly;
CREATE TABLE weekly AS
SELECT date(InvoiceDate, 'weekday 0', '-6 days') AS week,
       SUM(Quantity) AS units,
       SUM(Quantity * Price) AS revenue
FROM clean GROUP BY week ORDER BY week;
""")

# fill missing text and ID values
c = pd.read_sql("SELECT * FROM clean", conn)
names = c.groupby("StockCode")["Description"].transform("first")
c["Description"] = c["Description"].fillna(names).fillna("Unknown")
c["Customer ID"] = c["Customer ID"].astype("Int64").astype("string").fillna("Unknown")
c.to_sql("clean", conn, if_exists="replace", index=False)

print("Clean rows:", len(c))
print(c.nlargest(5, "Quantity")[["Invoice", "Quantity"]])
conn.close()