import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Create models directory
os.makedirs("models", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/Churn_Modelling.csv")

# 2. Drop identifiers
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

# 3. Dummy encoding
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

# Convert boolean dummy features to int (0/1)
for col in df.columns:
    if df[col].dtype == "bool":
        df[col] = df[col].astype(int)

# Separate features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Hyperparameter Tuning using GridSearchCV
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [4, 6, 8, 10, 12],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8]
}

print("Running Grid Search Cross-Validation...")
grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_
print("\nOptimal Hyperparameters Selected:")
print(grid_search.best_params_)

# 6. Save tuned model and scaler artifacts
pickle.dump(best_model, open("models/dt_model.pkl", "wb"))
pickle.dump(scaler, open("models/scaler.pkl", "wb"))

print("\nTuned Decision Tree model and scaler saved successfully.")