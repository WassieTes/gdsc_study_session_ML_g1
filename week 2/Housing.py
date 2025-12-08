import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------------------
# 1. Load dataset
# ---------------------------------------

df = pd.read_csv("C:/Users/user/Documents/GDG/Resorse/Task-2/Housing.csv")

print(df.head())
print(df.info())  # Inspect the dataset

# ---------------------------------------
# 2. Select ALL features (numeric + categorical)
# ---------------------------------------

features = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "parking",
    "prefarea",
    "furnishingstatus"
]

# Target variable
y = df["price"]

# Extract features
X = df[features]

# ---------------------------------------
# 3. Convert categorical variables to numeric
# ---------------------------------------

X = pd.get_dummies(X, drop_first=True)

print("\nAfter One-Hot Encoding:")
print(X.head())

# ---------------------------------------
# 4. Train-test split
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------
# 5. Train the model
# ---------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------
# 6. Predict + Evaluate
# ---------------------------------------

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nPredictions:", y_pred)
print("MSE:", mse)
print("MAE:", mae)

# ---------------------------------------
# 7. Display model coefficients
# ---------------------------------------

print("\nModel Coefficients:")
for col, coef in zip(X.columns, model.coef_):
    print(f"{col}: {coef}")

print("Intercept:", model.intercept_)