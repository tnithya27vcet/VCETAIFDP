"""
Program 3 (Demo 2): The same student pass/fail problem with a PyTorch neural network
Network: 4 inputs -> 16 -> 8 -> 1 output (probability of Pass)

This file is standalone: it rebuilds the same student dataset and scaling
as Program 2 before training the network.

Run:  python program3_student_pass_fail_pytorch.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch                           # PyTorch core: tensors and maths
import torch.nn as nn                  # neural network layers and loss functions

# ------------------------------------------------------------
# Data preparation (same as Program 2, Steps 1-3)
# ------------------------------------------------------------
np.random.seed(42)
n = 500
df = pd.DataFrame({
    "attendance":    np.random.randint(50, 100, n),
    "internal_mark": np.random.randint(10, 50, n),
    "study_hours":   np.random.randint(0, 6, n),
    "assignments":   np.random.randint(0, 11, n),
})
score = (0.04 * df.attendance + 0.08 * df.internal_mark + 0.5 * df.study_hours
         + 0.2 * df.assignments + np.random.normal(0, 1, n))
df["result"] = (score > 7.5).astype(int)

X = df.drop("result", axis=1)
y = df["result"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

new_student = pd.DataFrame([[85, 35, 3, 8]], columns=X.columns)

# ------------------------------------------------------------
# Step 0: Fix the random seed
# ------------------------------------------------------------
torch.manual_seed(42)                  # fixed seed -> repeatable starting weights

# ------------------------------------------------------------
# Step 1: Convert data to tensors
# ------------------------------------------------------------
X_tr = torch.tensor(X_train_s, dtype=torch.float32)                          # training features
y_tr = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)        # labels as a column (n, 1)
X_te = torch.tensor(X_test_s, dtype=torch.float32)                           # test features
y_te = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)         # test labels (n, 1)

print("Training features:", tuple(X_tr.shape), " labels:", tuple(y_tr.shape))
print("Test features    :", tuple(X_te.shape), " labels:", tuple(y_te.shape))

# ------------------------------------------------------------
# Step 2: Define the network: 4 inputs -> 16 -> 8 -> 1 output
# ------------------------------------------------------------
model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(),       # hidden layer 1: 16 neurons, ReLU activation
    nn.Linear(16, 8), nn.ReLU(),       # hidden layer 2: 8 neurons, ReLU activation
    nn.Linear(8, 1), nn.Sigmoid()      # probability of Pass
)
print(model)                           # show the layer structure

# ------------------------------------------------------------
# Step 3: Loss function and optimizer
# ------------------------------------------------------------
loss_fn = nn.BCELoss()                                       # binary cross-entropy
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)    # Adam optimizer, learning rate 0.01

# ------------------------------------------------------------
# Step 4: Training loop - 200 epochs
# ------------------------------------------------------------
for epoch in range(1, 201):
    pred = model(X_tr)                  # forward pass
    loss = loss_fn(pred, y_tr)          # measure error
    optimizer.zero_grad()               # clear old gradients
    loss.backward()                     # backpropagation
    optimizer.step()                    # gradient descent update

    # Every 20 epochs, check accuracy on the unseen test set
    if epoch % 20 == 0:
        with torch.no_grad():           # no gradients needed for evaluation
            # probability > 0.5 means "Pass"; compare with true labels and average
            test_acc = ((model(X_te) > 0.5).float() == y_te).float().mean()
        print(f"Epoch {epoch:3d} | loss {loss.item():.4f} | test accuracy {test_acc:.3f}")

# ------------------------------------------------------------
# Step 5: Predict for the same new student
# ------------------------------------------------------------
new_t = torch.tensor(scaler.transform(new_student), dtype=torch.float32)   # scale like training data
with torch.no_grad():
    prob = model(new_t).item()                                             # probability of Pass
print(f"Pass probability: {prob:.2f} ->", "Pass" if prob > 0.5 else "Fail")
