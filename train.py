import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

tabel = pd.read_csv("huizen.csv")

X = tabel[["m2", "kamers"]]
y = tabel["prijs"]

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.joblib")
print("Model getraind en opgeslagen als model.joblib!")
