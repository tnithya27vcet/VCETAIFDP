"""
Program 6 (Task 3): Neural network for 10-class digit recognition
Purpose: adapt the Demo 2 network to 10 classes and compare three learning rates.

This file is standalone: it loads and scales the digits data the same way as Program 4.

Run:  python program6_digits_neural_network.py
"""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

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

# Convert data to tensors. Labels must be integers (long) for CrossEntropyLoss.
X_tr = torch.tensor(X_train_s, dtype=torch.float32)
y_tr = torch.tensor(y_train, dtype=torch.long)
X_te = torch.tensor(X_test_s, dtype=torch.float32)
y_te = torch.tensor(y_test, dtype=torch.long)


def train_digits(lr, epochs=100):
    """Build a fresh network, train it with learning rate `lr`, and return test accuracy."""
    torch.manual_seed(42)              # same starting weights for a fair comparison
    model = nn.Sequential(
        nn.Linear(64, 32), nn.ReLU(),  # 64 pixel inputs -> 32 hidden neurons
        nn.Linear(32, 10)              # no softmax: CrossEntropyLoss applies it
    )
    loss_fn = nn.CrossEntropyLoss()    # standard loss for multi-class problems
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        loss = loss_fn(model(X_tr), y_tr)   # forward pass + loss
        optimizer.zero_grad()               # clear old gradients
        loss.backward()                     # backpropagation
        optimizer.step()                    # update weights
    with torch.no_grad():
        # argmax picks the digit (0-9) with the highest output score
        acc = (model(X_te).argmax(dim=1) == y_te).float().mean().item()
    return acc


# Try three learning rates and compare
for lr in [0.1, 0.01, 0.001]:
    print(f"Learning rate {lr}: test accuracy {train_digits(lr):.3f}")
