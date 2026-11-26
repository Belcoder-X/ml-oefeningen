import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = {"inkomen": (1500, 1800, 2100, 3200, 4000, 5000), "schulden": (8000, 5000, 4000, 1000, 500, 0), "goedgekeurd": (0, 0, 0, 1, 1, 1)}

tabel = pd.DataFrame(data)

X = tabel[["inkomen", "schulden"]]
y = tabel["goedgekeurd"]

model = DecisionTreeClassifier()
model.fit(X, y)

lening = pd.DataFrame({"inkomen": [2450], "schulden": [1750]})
voorspelling = model.predict(lening)
print(int(voorspelling))