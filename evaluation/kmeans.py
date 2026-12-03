import matplotlib.pyplot as plt
import numpy as np

from helpers import ask, draw_matrix, load_iris, print_matrix, save


def kmeans(X, k, seed):
    rng = np.random.default_rng(seed)
    centroids = X[[rng.integers(len(X))]]
    for _ in range(k - 1):
        d = np.linalg.norm(X[:, None] - centroids, axis=2).min(axis=1) ** 2
        centroids = np.vstack([centroids, X[rng.choice(len(X), p=d / d.sum())]])
    while True:
        labels = np.linalg.norm(X[:, None] - centroids, axis=2).argmin(axis=1)
        new = np.array([X[labels == i].mean(axis=0) if np.any(labels == i) else centroids[i] for i in range(k)])
        if np.allclose(new, centroids):
            return centroids, labels
        centroids = new


def inertia(X, centroids, labels):
    return np.sum((X - centroids[labels]) ** 2)


def best_kmeans(X, k):
    return min((kmeans(X, k, seed) for seed in range(10)), key=lambda r: inertia(X, *r))


X, y = load_iris()
species = np.unique(y)
k = ask('Number of clusters k (1-10): ', int, lambda v: 1 <= v <= 10)

centroids, labels = best_kmeans(X, k)
clusters = [f'cluster {i}' for i in range(k)]
table = np.array([[np.sum((y == s) & (labels == i)) for i in range(k)] for s in species])
print('\nCentroids (sepal length, sepal width, petal length, petal width):\n', centroids.round(2))
print('\nSpecies (rows) vs clusters (columns):')
print_matrix(table, species, clusters)
print(f'\nInertia: {inertia(X, centroids, labels):.2f}')

ks = range(1, 11)
inertias = [inertia(X, *best_kmeans(X, n)) for n in ks]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
draw_matrix(axes[0], table, species, clusters, 'Species vs clusters', 'cluster', 'actual species')
for i in range(k):
    axes[1].scatter(X[labels == i, 2], X[labels == i, 3], label=clusters[i])
axes[1].scatter(centroids[:, 2], centroids[:, 3], marker='X', s=200, color='black', label='centroids')
axes[1].set(xlabel='petal length (cm)', ylabel='petal width (cm)', title=f'Clusters (k={k})')
axes[1].legend()
axes[2].plot(ks, inertias, marker='o')
axes[2].axvline(k, color='red', linestyle='--', label=f'your k = {k}')
axes[2].set(xlabel='k', ylabel='inertia', title='Elbow method')
axes[2].legend()
save(fig, 'kmeans.png')
plt.show()
