from collections import Counter

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

k = 3
y_pred = []
for x in X_test:
    distances = np.linalg.norm(X_train - x, axis=1)
    nearest = np.argsort(distances)[:k]
    y_pred.append(Counter(y_train[nearest]).most_common(1)[0][0])
y_pred = np.array(y_pred)

print('Accuracy:', np.mean(y_pred == y_test))
print('Predictions:', iris.target_names[y_pred])
