"""
Program 4 (Task 1): Compare four algorithms on handwritten digits
Purpose: train four classifiers on the same data and compare their test accuracy.

Run:  python program4_digits_compare_algorithms.py
"""

from sklearn.datasets import load_digits                    # built-in digits dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load the data: X = 1,797 images x 64 pixel values, y = digit labels 0-9
digits = load_digits()
X, y = digits.data, digits.target

# 80% train / 20% test, keeping the same proportion of each digit in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features using statistics from the training data only
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# The four models to compare
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),   # more iterations so it converges
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN (k=3)":           KNeighborsClassifier(n_neighbors=3),  # vote of the 3 nearest images
}

# Train each model and print its accuracy on the unseen test images
for name, m in models.items():
    m.fit(X_train_s, y_train)
    print(f"{name:20s} accuracy: {accuracy_score(y_test, m.predict(X_test_s)):.3f}")
