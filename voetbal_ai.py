import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = {"snelheid": (55, 60, 70, 75, 90, 95), "verdedigen": (85, 88, 82, 86, 40, 35), "positie": (1, 1, 2, 2, 3, 3)}

tabel = pd.DataFrame(data)

X = tabel[["snelheid", "verdedigen"]]
y = tabel["positie"]

model = DecisionTreeClassifier()
model.fit(X, y)

voetbal = pd.DataFrame({"snelheid": [92], "verdedigen": [36]})
voorspellen = model.predict(voetbal)
print(int(voorspellen[0]))