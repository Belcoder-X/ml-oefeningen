import pandas as pd
from sklearn.linear_model import LinearRegression

data = {"uren_trainen": (2, 4, 6, 8, 10, 12), "slaap_uren": (5, 6, 7, 7, 8, 9), "sprint_score": (50, 62, 74, 83, 91, 98)}

tabel = pd.DataFrame(data)

X = tabel[["uren_trainen", "slaap_uren"]]
y = tabel["sprint_score"]

model = LinearRegression()
model.fit(X,y)

sport = pd.DataFrame({"uren_trainen": [5], "slaap_uren": [8]})
voorspelling = model.predict(sport)
print(round(voorspelling[0], 2))