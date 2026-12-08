import sqlite3
import pandas as pd

# sheet_name=None reads every sheet in the file
sheets = pd.read_excel("C:\\Users\\Lenovo\\Desktop\\demand-forecasting\\data\\online_retail_II.xlsx", sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)

conn = sqlite3.connect("data/sales.db")
df.to_sql("transactions", conn, if_exists="replace", index=False)
conn.close()

print(df.shape)
print(df.dtypes)
print(df.isna().sum())