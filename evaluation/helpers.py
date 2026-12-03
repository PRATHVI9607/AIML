import csv
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).parent


def ask(prompt, cast, valid):
    while True:
        try:
            value = cast(input(prompt))
            if valid(value):
                return value
        except ValueError:
            pass
        print('Invalid input, try again.')


def load_iris():
    with open(FOLDER / 'iris.csv') as f:
        rows = [r for r in csv.reader(f) if r]
    return np.array([r[:4] for r in rows], dtype=float), np.array([r[4].replace('Iris-', '') for r in rows])


def split(X, y, test_pct):
    rng = np.random.default_rng(0)
    test = []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        test.extend(idx[:len(idx) * test_pct // 100])
    train = np.setdiff1d(np.arange(len(y)), test)
    return X[train], y[train], X[test], y[test]


def confusion_matrix(y_true, y_pred, classes):
    return np.array([[np.sum((y_true == a) & (y_pred == b)) for b in classes] for a in classes])


def print_matrix(m, rows, cols):
    print(' ' * 12 + ''.join(f'{c:>12}' for c in cols))
    for name, row in zip(rows, m):
        print(f'{name:>12}' + ''.join(f'{v:>12}' for v in row))


def report(cm, classes):
    print('\nConfusion matrix (rows = actual, columns = predicted):')
    print_matrix(cm, classes, classes)
    tp = np.diag(cm)
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.nan_to_num(tp / cm.sum(axis=0))
        recall = np.nan_to_num(tp / cm.sum(axis=1))
        f1 = np.nan_to_num(2 * precision * recall / (precision + recall))
    print(f'\n{"class":>12}{"precision":>12}{"recall":>12}{"f1-score":>12}{"support":>12}')
    for c, p, r, f, s in zip(classes, precision, recall, f1, cm.sum(axis=1)):
        print(f'{c:>12}{p:>12.2f}{r:>12.2f}{f:>12.2f}{s:>12}')
    print(f'\nAccuracy: {tp.sum() / cm.sum():.2%} ({tp.sum()} of {cm.sum()} correct)')


def draw_matrix(ax, m, rows, cols, title, xlabel, ylabel):
    ax.imshow(m, cmap='Blues')
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, m[i, j], ha='center', va='center', color='white' if m[i, j] > m.max() / 2 else 'black')
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows,
           xlabel=xlabel, ylabel=ylabel, title=title)


def draw_predictions(ax, X, y_true, y_pred, classes, title):
    for c in classes:
        ax.scatter(X[y_pred == c, 2], X[y_pred == c, 3], label=f'predicted {c}')
    wrong = y_pred != y_true
    ax.scatter(X[wrong, 2], X[wrong, 3], s=180, facecolors='none', edgecolors='red', linewidths=2, label='wrong')
    ax.set(xlabel='petal length (cm)', ylabel='petal width (cm)', title=title)
    ax.legend()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FOLDER / name, dpi=120)
    print(f'Graphs saved to {FOLDER / name}')
