import pandas as pd
import joblib

model = joblib.load("model.joblib")
huis = pd.DataFrame({"m2": [240], "kamers": [6]})
print(round(model.predict(huis)[0]))