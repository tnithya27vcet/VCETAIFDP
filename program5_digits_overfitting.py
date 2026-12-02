"""
Program 5 (Task 2): Spot overfitting with Decision Tree depth
Purpose: compare train vs test accuracy as the tree is allowed to grow deeper.

This file is standalone: it loads and scales the digits data the same way as Program 4.

Run:  python program5_digits_overfitting.py
"""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ------------------------------------------------------------
# Data preparation (same as Program 4)
# ------------------------------------------------------------
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ------------------------------------------------------------
# Overfitting experiment
# ------------------------------------------------------------
# max_depth limits how many yes/no questions the tree can ask.
# None means "no limit": the tree grows until it fits training data perfectly.
for d in [2, 5, 10, None]:
    t = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train_s, y_train)
    # .score() returns accuracy. A big gap between train and test = overfitting.
    print(f"max_depth={d}: train {t.score(X_train_s, y_train):.3f}, "
          f"test {t.score(X_test_s, y_test):.3f}")
