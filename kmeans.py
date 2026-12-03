import numpy as np
from sklearn.datasets import load_iris

iris = load_iris()
X, y = iris.data, iris.target

k = 3
rng = np.random.default_rng(0)
centroids = X[rng.choice(len(X), k, replace=False)]
for _ in range(100):
    distances = np.linalg.norm(X[:, None] - centroids, axis=2)
    labels = np.argmin(distances, axis=1)
    centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])

print('Centroids:')
print(centroids)
print('Cluster of each flower:', labels)
