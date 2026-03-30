# ===================== IMPORTS =====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

sns.set_style("whitegrid")


# ===================== LOAD DATA =====================
df = pd.read_csv(r"C:\Users\ASUS\Downloads\Predictive project sheet (2).csv")

# Clean column names
df.columns = (
    df.columns.str.strip()
              .str.replace("\n", "")
              .str.replace("  ", " ")
              .str.replace(" ", "_")
)

# Drop unnecessary columns
df.drop(columns=["Timestamp", "Email_Address"], inplace=True, errors="ignore")

# Drop missing values
df.dropna(inplace=True)


# ===================== BASIC VISUALIZATIONS =====================

# 1️⃣ Stress Level Distribution
sns.histplot(df["Overall_Stress_level_(scale_1-10)"], kde=True)
plt.title("Overall Stress Level Distribution")
plt.show()


# 2️⃣ Gender Distribution
sns.countplot(x="Gender", data=df)
plt.title("Gender Distribution")
plt.show()


# 3️⃣ Academic Pressure vs Stress
sns.boxplot(
    x="Academic_Pressure_level_(0_-10)(0_=_no_pressure,_10_=_extreme_pressure)",
    y="Overall_Stress_level_(scale_1-10)",
    data=df
)
plt.title("Academic Pressure vs Stress Level")
plt.show()


# 4️⃣ Sleep Duration vs Stress (FIXED)
sns.boxplot(
    x="Average_sleep_duration",
    y="Overall_Stress_level_(scale_1-10)",
    data=df
)
plt.title("Sleep Duration vs Stress Level")
plt.show()


# 5️⃣ Screen Time vs Stress (FIXED)
sns.boxplot(
    x="Screen_time_per_day",
    y="Overall_Stress_level_(scale_1-10)",
    data=df
)
plt.title("Screen Time vs Stress Level")
plt.show()


# ===================== ENCODING =====================
label_cols = df.select_dtypes(include="object").columns

le = LabelEncoder()
for col in label_cols:
    df[col] = le.fit_transform(df[col])


# ===================== CORRELATION HEATMAP =====================
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# ===================== REGRESSION =====================
target = "Overall_Stress_level_(scale_1-10)"

X = df.drop(columns=[target])
y = df[target]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)


# Decision Tree Regression
dtr = DecisionTreeRegressor(random_state=42)
dtr.fit(X_train, y_train)
pred_dtr = dtr.predict(X_test)


# Regression Evaluation
def eval_reg(name, y_true, y_pred):
    print(f"\n{name}")
    print("MAE :", round(mean_absolute_error(y_true, y_pred), 2))
    print("RMSE:", round(mean_squared_error(y_true, y_pred)**0.5, 2))
    print("R2  :", round(r2_score(y_true, y_pred), 4))

eval_reg("Linear Regression", y_test, pred_lr)
eval_reg("Decision Tree Regression", y_test, pred_dtr)


# Actual vs Predicted
plt.scatter(y_test, pred_lr)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color="red")
plt.xlabel("Actual Stress Level")
plt.ylabel("Predicted Stress Level")
plt.title("Actual vs Predicted Stress Level")
plt.show()


# ===================== CLASSIFICATION =====================
df["High_Stress"] = (df[target] >= 7).astype(int)

X_cls = df.drop(columns=[target, "High_Stress"])
y_cls = df["High_Stress"]

X_cls_scaled = scaler.fit_transform(X_cls)

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_cls_scaled, y_cls, test_size=0.2, random_state=42
)


# Logistic Regression
log_reg = LogisticRegression(max_iter=500)
log_reg.fit(Xc_train, yc_train)
pred_log = log_reg.predict(Xc_test)

print("\nLogistic Regression Results")
print("Accuracy:", accuracy_score(yc_test, pred_log))
print(classification_report(yc_test, pred_log))


# Confusion Matrix
sns.heatmap(confusion_matrix(yc_test, pred_log),
            annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix – High Stress")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# ===================== FEATURE IMPORTANCE =====================
dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(Xc_train, yc_train)

importance = pd.Series(
    dtc.feature_importances_,
    index=X_cls.columns
).sort_values(ascending=False)

importance.head(10).plot(kind="bar")
plt.title("Top Factors Affecting High Stress")
plt.ylabel("Importance")
plt.show()


print("\n✅ FULL ANALYSIS COMPLETED SUCCESSFULLY")
