import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

data = {"studie_uren": (1, 1, 2, 3, 3, 5, 6, 7, 8, 9), "aanwezigheid": (30, 45, 50, 55, 65, 75, 80, 85, 90, 95), "geslaagd": (0, 0 ,0 ,0 ,0, 1, 1, 1, 1, 1)}

tabel = pd.DataFrame(data)

X = tabel[["studie_uren", "aanwezigheid"]]
y = tabel["geslaagd"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print("Examen-score van de AI:", score)