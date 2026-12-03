from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

k = int(input('Enter k: '))
if k < 1 or k > len(X_train):
    print(f'Invalid input: k must be between 1 and {len(X_train)}.')
    exit()

y_pred = []
for x in X_test:
    distances = np.linalg.norm(X_train - x, axis=1)
    nearest = np.argsort(distances)[:k]
    y_pred.append(Counter(y_train[nearest]).most_common(1)[0][0])
y_pred = np.array(y_pred)

print('Accuracy:', np.mean(y_pred == y_test))
print('Confusion Matrix:')
print(confusion_matrix(y_test, y_pred))
print('Classification Report:')
print(classification_report(y_test, y_pred, target_names=iris.target_names))

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=iris.target_names)
plt.title(f'KNN Confusion Matrix (k={k})')
plt.savefig('knn.png')
plt.show()
