import matplotlib.pyplot as plt
import numpy as np

from helpers import ask, confusion_matrix, draw_matrix, draw_predictions, load_iris, report, save, split


def train(X, y):
    return {c: (np.mean(y == c), X[y == c].mean(axis=0), X[y == c].var(axis=0) + 1e-9) for c in np.unique(y)}


def predict(X, model):
    scores = [np.log(prior) - 0.5 * np.sum(np.log(2 * np.pi * var) + (X - mean) ** 2 / var, axis=1)
              for prior, mean, var in model.values()]
    return np.array(list(model))[np.argmax(scores, axis=0)]


X, y = load_iris()
classes = np.unique(y)
test_pct = ask('Test set size in percent (10-50): ', int, lambda v: 10 <= v <= 50)
X_train, y_train, X_test, y_test = split(X, y, test_pct)

model = train(X_train, y_train)
preds = predict(X_test, model)
cm = confusion_matrix(y_test, preds, classes)
report(cm, classes)

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
draw_matrix(axes[0], cm, classes, classes, 'Confusion matrix', 'predicted', 'actual')
draw_predictions(axes[1], X_test, y_test, preds, classes, 'Test set predictions')
xs = np.linspace(0, 8, 300)
for c, (prior, mean, var) in model.items():
    axes[2].plot(xs, np.exp(-(xs - mean[2]) ** 2 / (2 * var[2])) / np.sqrt(2 * np.pi * var[2]), label=c)
axes[2].set(xlabel='petal length (cm)', ylabel='P(petal length | class)', title='Learned bell curves')
axes[2].legend()
save(fig, 'naive_bayes.png')
plt.show()
