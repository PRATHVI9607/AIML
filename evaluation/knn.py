from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from helpers import ask, confusion_matrix, draw_matrix, draw_predictions, load_iris, report, save, split


def knn_predict(X_train, y_train, X_test, k):
    preds = []
    for x in X_test:
        nearest = np.argsort(np.linalg.norm(X_train - x, axis=1))[:k]
        preds.append(Counter(y_train[nearest]).most_common(1)[0][0])
    return np.array(preds)


X, y = load_iris()
classes = np.unique(y)
test_pct = ask('Test set size in percent (10-50): ', int, lambda v: 10 <= v <= 50)
X_train, y_train, X_test, y_test = split(X, y, test_pct)
k = ask(f'Number of neighbours k (1-{len(X_train)}): ', int, lambda v: 1 <= v <= len(X_train))

preds = knn_predict(X_train, y_train, X_test, k)
cm = confusion_matrix(y_test, preds, classes)
report(cm, classes)

ks = range(1, 31)
accs = [np.mean(knn_predict(X_train, y_train, X_test, n) == y_test) for n in ks]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
draw_matrix(axes[0], cm, classes, classes, f'Confusion matrix (k={k})', 'predicted', 'actual')
draw_predictions(axes[1], X_test, y_test, preds, classes, 'Test set predictions')
axes[2].plot(ks, accs, marker='o')
axes[2].axvline(k, color='red', linestyle='--', label=f'your k = {k}')
axes[2].set(xlabel='k', ylabel='test accuracy', title='Accuracy for k = 1 to 30')
axes[2].legend()
save(fig, 'knn.png')
plt.show()
