import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix

iris = load_iris()
X, y = iris.data, iris.target

k = int(input('Enter number of clusters k: '))
if k < 1 or k > 10:
    print('Invalid input: k must be between 1 and 10.')
    exit()

rng = np.random.default_rng(0)
centroids = X[rng.choice(len(X), k, replace=False)]
for _ in range(100):
    distances = np.linalg.norm(X[:, None] - centroids, axis=2)
    labels = np.argmin(distances, axis=1)
    centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])

print('Centroids:')
print(centroids)
print('Species (rows) vs Clusters (columns):')
print(confusion_matrix(y, labels)[:3, :k])

for i in range(k):
    plt.scatter(X[labels == i, 2], X[labels == i, 3], label=f'Cluster {i}')
plt.scatter(centroids[:, 2], centroids[:, 3], marker='x', s=200, c='black', label='Centroids')
plt.title(f'K-Means Clustering (k={k})')
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.legend()
plt.savefig('kmeans.png')
plt.show()
