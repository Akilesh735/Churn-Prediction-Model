import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print("Train shape (before):", train_df.shape)
print("Test shape (before):", test_df.shape)


train_df = train_df.dropna(subset=["Churn"])
test_df = test_df.dropna(subset=["Churn"])

print("Train shape (after):", train_df.shape)
print("Test shape (after):", test_df.shape)



y_train = train_df["Churn"]
y_test = test_df["Churn"]

X_train = train_df.drop("Churn", axis=1)
X_test = test_df.drop("Churn", axis=1)



num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X_train.select_dtypes(include=["object"]).columns


num_imputer = SimpleImputer(strategy="mean")
X_train[num_cols] = num_imputer.fit_transform(X_train[num_cols])
X_test[num_cols] = num_imputer.transform(X_test[num_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
X_train[cat_cols] = cat_imputer.fit_transform(X_train[cat_cols])
X_test[cat_cols] = cat_imputer.transform(X_test[cat_cols])


le = LabelEncoder()
for col in cat_cols:
    X_train[col] = le.fit_transform(X_train[col])
    X_test[col] = le.transform(X_test[col])



if y_train.dtype == "object":
    target_encoder = LabelEncoder()
    y_train = target_encoder.fit_transform(y_train)
    y_test = target_encoder.transform(y_test)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear"
)

model.fit(X_train, y_train)


y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.35).astype(int)


print("\nPrediction distribution:", np.unique(y_pred, return_counts=True))
print("\nActual distribution:", np.unique(y_test, return_counts=True))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))
