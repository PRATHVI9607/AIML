import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data[iris.target != 0]
y = iris.target[iris.target != 0] - 1
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = 0.1
iterations = 1000
w = np.zeros(X_train.shape[1])
b = 0
for _ in range(iterations):
    p = 1 / (1 + np.exp(-(X_train @ w + b)))
    w -= lr * X_train.T @ (p - y_train) / len(y_train)
    b -= lr * np.mean(p - y_train)

p = 1 / (1 + np.exp(-(X_test @ w + b)))
y_pred = (p >= 0.5).astype(int)

print('Weights:', w, 'Bias:', b)
print('Accuracy:', np.mean(y_pred == y_test))
