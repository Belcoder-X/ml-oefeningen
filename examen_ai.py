import pandas as pd
from sklearn.tree import DecisionTreeClassifier


data = {"studie_uren": (1, 2, 3, 5, 7, 9), "aanwezigheid": (40, 50, 60, 80, 90, 100), "geslaagd": (0, 0, 0, 1, 1, 1)}

tabel = pd.DataFrame(data)

X = tabel[["studie_uren", "aanwezigheid"]]
y = tabel["geslaagd"]

model = DecisionTreeClassifier()
model.fit(X, y)

examen = pd.DataFrame({"studie_uren": [5], "aanwezigheid": [80]})
voorspelling = model.predict(examen)
print(int(voorspelling[0]))

import joblib

joblib.dump(model, "examen_model.joblib")