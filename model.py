import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("dataset.csv")

X = data[['size']]
y = data['price']

scaler = StandardScaler()        
X = scaler.fit_transform(X)

model = LinearRegression()
model.fit(X, y)

print("Model trained successfully")
