import pandas as pd
from sklearn.linear_model import LinearRegression

data = {"bouwjaar": (2010, 2012, 2014, 2016, 2018, 2020), "km_stand": (1000,2000,3000,4000,6000,7000,), "prijs": (7000, 8500, 10000, 12000, 15000, 18000)}

tabel = pd.DataFrame(data)

X = tabel[["bouwjaar", "km_stand"]]
y = tabel["prijs"]

model = LinearRegression()
model.fit(X,y)

auto = pd.DataFrame({"bouwjaar": [2017], "km_stand": [2750]})
voorspelling = model.predict(auto)
print(int(voorspelling[0]))