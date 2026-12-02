"""
Program 2 (Demo 1): Student pass/fail prediction with scikit-learn
Steps: create data -> split -> scale -> train & evaluate -> predict -> feature importance

Run:  python program2_student_pass_fail_sklearn.py
"""

# ------------------------------------------------------------
# Step 0: Import the libraries
# ------------------------------------------------------------
import numpy as np                     # numerical arrays and random numbers
import pandas as pd                    # tables (DataFrames)
from sklearn.model_selection import train_test_split        # train/test split
from sklearn.preprocessing import StandardScaler            # feature scaling
from sklearn.linear_model import LogisticRegression         # model 1
from sklearn.ensemble import RandomForestClassifier         # model 2
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ------------------------------------------------------------
# Step 1: Create a realistic student dataset (no download needed)
# ------------------------------------------------------------
np.random.seed(42)                     # fixed seed -> same "random" data every run
n = 500                                # number of students
df = pd.DataFrame({
    "attendance":    np.random.randint(50, 100, n),   # %
    "internal_mark": np.random.randint(10, 50, n),    # out of 50
    "study_hours":   np.random.randint(0, 6, n),      # per day
    "assignments":   np.random.randint(0, 11, n),     # submitted out of 10
})
# Hidden "true" rule: a weighted score plus some random noise.
# The models never see this formula; they must learn it from the data.
score = (0.04 * df.attendance + 0.08 * df.internal_mark + 0.5 * df.study_hours
         + 0.2 * df.assignments + np.random.normal(0, 1, n))
df["result"] = (score > 7.5).astype(int)             # 1 = Pass, 0 = Fail
print(df.head())                                     # first 5 rows of the table
print("\nPass/Fail counts:\n", df.result.value_counts())   # check the classes are balanced

# ------------------------------------------------------------
# Step 2: Split features (X) and label (y), then train/test
# ------------------------------------------------------------
X = df.drop("result", axis=1)          # inputs: the four feature columns
y = df["result"]                       # output: Pass/Fail label
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)   # 80% train, 20% test, same Pass/Fail ratio

print("\nTraining students:", len(X_train))
print("Test students    :", len(X_test))

# ------------------------------------------------------------
# Step 3: Scale features (important for Logistic Regression)
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # learn mean/std from TRAINING data only, then scale
X_test_s = scaler.transform(X_test)         # apply the same scaling to test data (no re-learning)

# Show the effect: scaled values are centred around 0
print("\nBefore scaling (first student):", X_train.iloc[0].values)
print("After scaling  (first student):", X_train_s[0].round(2))

# ------------------------------------------------------------
# Step 4: Train two models and evaluate each
# ------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),  # 100 trees
}
for name, model in models.items():
    model.fit(X_train_s, y_train)      # training: learn the pattern
    pred = model.predict(X_test_s)     # predict on unseen test students
    print(f"\n===== {name} =====")
    print("Accuracy:", round(accuracy_score(y_test, pred), 3))         # fraction correct
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))     # rows = actual, columns = predicted
    print(classification_report(y_test, pred, target_names=["Fail", "Pass"]))  # precision, recall, F1

# ------------------------------------------------------------
# Step 5: Predict for a new student
# ------------------------------------------------------------
# Columns: attendance=85, internal_mark=35, study_hours=3, assignments=8
new_student = pd.DataFrame([[85, 35, 3, 8]], columns=X.columns)
p = models["Random Forest"].predict(scaler.transform(new_student))[0]   # scale first, then predict
print("New student prediction:", "Pass" if p == 1 else "Fail")

# ------------------------------------------------------------
# Step 6: Which features matter most?
# ------------------------------------------------------------
imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns)
print("\nFeature importance:\n", imp.sort_values(ascending=False).round(3))
