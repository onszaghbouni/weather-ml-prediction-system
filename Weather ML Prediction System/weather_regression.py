import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

# ========================================
# 1. LOAD DATA
# ========================================
df = pd.read_csv("weather - weather.csv", low_memory=False)

print("=== ORIGINAL SHAPE ===")
print(df.shape)

# ========================================
# 2. DROP NON-USEFUL COLUMNS
# ========================================
cols_to_drop = ["Date", "STA", "PoorWeather"]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors="ignore")

# ========================================
# 3. NUMERIC COLUMNS ONLY
# ========================================
df = df.select_dtypes(include=[np.number])
print("After numeric filter:", df.shape)

# ========================================
# 4. DROP COLUMNS WITH TOO MANY NaN
# ========================================
threshold = 0.2 * len(df)
df = df.dropna(thresh=threshold, axis=1)
print("After removing mostly-NaN columns:", df.shape)

# ========================================
# 5. IMPUTE NaN VALUES (MEDIAN)
# ========================================
imputer = SimpleImputer(strategy="median")
df[:] = imputer.fit_transform(df)

print("After imputation:", df.shape)

# ========================================
# 6. DEFINE TARGET
# ========================================
target = "MeanTemp"
if target not in df.columns:
    raise Exception(f"Target '{target}' not found in dataset!")

X = df.drop(target, axis=1)
y = df[target]

# ========================================
# 7. TRAIN/TEST SPLIT
# ========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ========================================
# 8. SCALING
# ========================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ========================================
# 9. MODEL TRAINING
# ========================================
model = LinearRegression()
model.fit(X_train, y_train)

# ========================================
# 10. PREDICTION + METRICS
# ========================================
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n=== METRICS ===")
print("R²:", r2)
print("MAE:", mae)
print("RMSE:", rmse)

# ========================================
# 11. SAVE MODEL + SCALER
# ========================================
joblib.dump(model, "weather_model.pkl")
joblib.dump(scaler, "weather_scaler.pkl")

print("\nModel saved as weather_model.pkl")
print("Scaler saved as weather_scaler.pkl")
