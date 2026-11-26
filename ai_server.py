from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("huizen_model.joblib")
examen_model = joblib.load("examen_model.joblib")

@app.post("/voorspel-huis")
def huis(m2: int, kamers: int, afstand_centrum_km: float):
    if m2 <= 0 or kamers <= 0 or afstand_centrum_km <= 0:
        return {"fout": "Ongeldige invoer: getallen moeten positief zijn!"}
    nieuwe_data = pd.DataFrame({"m2": [m2], "kamers": [kamers], "afstand_centrum": [afstand_centrum_km]})
    voorspellng = model.predict(nieuwe_data)
    return {"m2": m2, "geschatte_prijs": round(float(voorspellng[0]), 2)}

@app.post("/voorspel-examen")
def examen(studie_uren: float, aanwezigheid: int):
    if studie_uren < 0 or aanwezigheid < 0 or aanwezigheid > 100:
        return {"fout": "Ongeldige invoer: uren >= 0 en aanwezigheid tussen 0 en 100!"}
    nieuwe_data = pd.DataFrame({"studie_uren": [studie_uren], "aanwezigheid": [aanwezigheid]})
    voorspelling = int(examen_model.predict(nieuwe_data)[0])
    status = "geslaagd!" if voorspelling ==1 else "Helaas gezakt"
    return {"bericht": status, "geslaagd": voorspelling}