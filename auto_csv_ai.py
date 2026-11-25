import pandas as pd
from sklearn.linear_model import LinearRegression
from fastapi import FastAPI
from pydantic import BaseModel

tabel = pd.read_csv("auto.csv")

X = tabel[["bouwjaar", "km"]]
y = tabel["prijs"]

model = LinearRegression()
model.fit(X,y)

app = FastAPI()

class autos(BaseModel):
    bouwjaar: int
    km: int
    
@app.post("/voorspel")
def voorspel(car: autos):
    auto = pd.DataFrame({"bouwjaar": [car.bouwjaar], "km": [car.km]})
    voorspelling = model.predict(auto)
    return {"bericht": f"{int(voorspelling[0])}euro voor auto van {car.bouwjaar} met kmstand van {car.km}km"}