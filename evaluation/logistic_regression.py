import matplotlib.pyplot as plt
import numpy as np

from helpers import ask, confusion_matrix, draw_matrix, load_iris, report, save, split


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def train(X, y, lr, iters):
    w, b, losses = np.zeros(X.shape[1]), 0.0, []
    for _ in range(iters):
        p = sigmoid(X @ w + b)
        losses.append(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)))
        w -= lr * X.T @ (p - y) / len(y)
        b -= lr * np.mean(p - y)
    return w, b, losses


X, y = load_iris()
keep = y != 'setosa'
X, y = X[keep], y[keep]
classes = np.unique(y)
test_pct = ask('Test set size in percent (10-50): ', int, lambda v: 10 <= v <= 50)
lr = ask('Learning rate (greater than 0, at most 1): ', float, lambda v: 0 < v <= 1)
iters = ask('Number of iterations (1-100000): ', int, lambda v: 1 <= v <= 100000)
X_train, y_train, X_test, y_test = split(X, y, test_pct)

mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

w, b, losses = train(X_train, (y_train == 'virginica').astype(int), lr, iters)
p = sigmoid(X_test @ w + b)
preds = np.where(p >= 0.5, 'virginica', 'versicolor')
cm = confusion_matrix(y_test, preds, classes)
print('Weights:', w.round(2), 'Bias:', round(b, 2))
report(cm, classes)

actual = (y_test == 'virginica').astype(int)
order = np.argsort(-p)
tpr = np.concatenate([[0], np.cumsum(actual[order]) / actual.sum()])
fpr = np.concatenate([[0], np.cumsum(1 - actual[order]) / (1 - actual).sum()])
auc = np.trapezoid(tpr, fpr)
print(f'ROC AUC: {auc:.3f}')

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
draw_matrix(axes[0], cm, classes, classes, 'Confusion matrix', 'predicted', 'actual')
axes[1].plot(losses)
axes[1].set(xlabel='iteration', ylabel='log loss', title='Training loss')
axes[2].plot(fpr, tpr, label=f'AUC = {auc:.3f}')
axes[2].plot([0, 1], [0, 1], linestyle='--', color='gray', label='random guess')
axes[2].set(xlabel='false positive rate', ylabel='true positive rate', title='ROC curve (virginica = positive)')
axes[2].legend()
save(fig, 'logistic_regression.png')
plt.show()
