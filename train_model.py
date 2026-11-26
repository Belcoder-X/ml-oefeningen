import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

data = {"m2": (50, 80, 100, 120, 150), "kamers": (2, 3, 3, 4, 5), "afstand_centrum": (10, 8, 5, 3, 1), "prijs": (150000, 240000, 300000, 360000, 450000)}

tabel = pd.DataFrame(data)

X = tabel[["m2", "kamers", "afstand_centrum"]]
y = tabel["prijs"]

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "huizen_model.joblib")
