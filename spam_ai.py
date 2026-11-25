import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = {"aantal_links": (0, 0, 1, 4, 6, 8), "hoofdletters_procent": (5, 10, 15, 60, 75, 90), "is_spam": (0, 0, 0, 1, 1, 1)}

label = pd.DataFrame(data)

X = label[["aantal_links", "hoofdletters_procent"]]
y = label["is_spam"]

model = DecisionTreeClassifier()
model.fit(X, y)

spam = pd.DataFrame({"aantal_links": [3],"hoofdletters_procent": [13]})
voorspelling = model.predict(spam)
print(int(voorspelling[0]))