import pandas as pd
import pickle
from flaml import AutoML
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("updated_travel_data.csv")

# -------------------------------
# 2. Define Features & Target
# -------------------------------
target = "Per Person Price"

features = [

    "Destination_ID",
    "Airline_ID",

    "Travel_Month",
    "Travel_Day",

    "Package_Type_Encoded",
    "Start_City_Encoded",
    "Hotel_Rating"

]

X = df[features]
y = df[target]

# -------------------------------
# 3. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# 4. AutoML with FLAML
# -------------------------------
automl = AutoML()

settings = {
    "time_budget": 120,     # ⏱️ seconds
    "metric": "r2",         # optimize for R²
    "task": "regression",
    "log_file_name": "flaml_travel.log",
    "verbose": 1
}

print("🚀 Training AutoML model, please wait...")
automl.fit(X_train=X_train, y_train=y_train, **settings)

# -------------------------------
# 5. Evaluate Best Model
# -------------------------------
y_pred = automl.predict(X_test)

r2 = r2_score(y_test, y_pred)
accuracy_percent = r2 * 100   # Convert to percentage
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n✅ AutoML Model Evaluation Results:")
print(f"Best Model: {automl.best_estimator}")
print(f"Best Config: {automl.best_config}")
print(f"Best Validation Loss (lower is better): {automl.best_loss:.4f}")
print(f"R² Score: {r2:.4f}")
print(f"Model Accuracy: {accuracy_percent:.2f}%")
print(f"RMSE (Root Mean Squared Error): {rmse:.2f}")
print(f"MAE (Mean Absolute Error): {mae:.2f}")

# -------------------------------
# 6. Save the Trained Model
# -------------------------------
with open("travel_cost_model.pkl", "wb") as f:
    pickle.dump(automl, f)

print("\n✅ Best AutoML model saved as 'travel_cost_model.pkl'")
