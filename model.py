import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("dataset.csv")

X = data[['size']]
y = data['price']

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = DecisionTreeRegressor()
model.fit(X, y)

print("Decision Tree trained successfully")
