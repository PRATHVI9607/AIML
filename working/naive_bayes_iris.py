import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

priors, means, variances = [], [], []
for c in range(3):
    Xc = X_train[y_train == c]
    priors.append(len(Xc) / len(X_train))
    means.append(Xc.mean(axis=0))
    variances.append(Xc.var(axis=0))

y_pred = []
for x in X_test:
    scores = []
    for c in range(3):
        likelihood = np.exp(-(x - means[c]) ** 2 / (2 * variances[c])) / np.sqrt(2 * np.pi * variances[c])
        scores.append(np.log(priors[c]) + np.sum(np.log(likelihood)))
    y_pred.append(np.argmax(scores))
y_pred = np.array(y_pred)

print('Accuracy:', np.mean(y_pred == y_test))
print('Predictions:', iris.target_names[y_pred])
