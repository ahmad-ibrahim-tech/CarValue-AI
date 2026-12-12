
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. LOAD DATASET

df = pd.read_csv("data/cleaned_cars.csv")

os.makedirs("screenshots", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("Dataset loaded:", df.shape)


# 2. EXPLORATORY DATA ANALYSIS

# Graph 1: Price distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Price"], bins=50)
plt.title("Distribution of Used Car Prices")
plt.xlabel("Price (PKR)")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig("screenshots/price_distribution.png")
plt.close()

# Graph 2: Manufacturer average prices
top_makes = df.groupby("Make")["Price"].mean().nlargest(10)

plt.figure(figsize=(10, 5))
sns.barplot(x=top_makes.values, y=top_makes.index)
plt.title("Average Price by Manufacturer")
plt.xlabel("Average Price (PKR)")
plt.tight_layout()
plt.savefig("screenshots/manufacturer_average_price.png")
plt.close()

# Graph 3: Price by manufacturing year
year_prices = df.groupby("Make_Year")["Price"].mean()

plt.figure(figsize=(10, 5))
sns.lineplot(x=year_prices.index, y=year_prices.values, marker="o")
plt.title("Average Price by Manufacturing Year")
plt.xlabel("Year")
plt.ylabel("Average Price (PKR)")
plt.tight_layout()
plt.savefig("screenshots/price_by_year.png")
plt.close()

# Graph 4: Price by transmission
plt.figure(figsize=(8, 5))
sns.barplot(data=df, x="Transmission", y="Price")
plt.title("Average Price by Transmission")
plt.tight_layout()
plt.savefig("screenshots/price_by_transmission.png")
plt.close()

# Graph 5: Mileage vs price
plt.figure(figsize=(10, 5))
sns.scatterplot(data=df, x="Mileage", y="Price", alpha=0.3)
plt.title("Mileage vs Car Price")
plt.tight_layout()
plt.savefig("screenshots/mileage_vs_price.png")
plt.close()

print("All 5 EDA graphs saved!")


# 3. FEATURES AND TARGET

X = df.drop("Price", axis=1)
y = df["Price"]

numerical_features = ["Make_Year", "CC", "Mileage"]

categorical_features = [
    "Make", "Model", "Version",
    "Assembly", "Registered City", "Transmission"
]


# 4. PREPROCESSING PIPELINES

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# 5. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# 6. MACHINE LEARNING PIPELINE

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=2
    ))
])


# 7. GRIDSEARCHCV ON A SMALL SAMPLE

sample_size = min(3000, len(X_train))

X_tune = X_train.sample(n=sample_size, random_state=42)
y_tune = y_train.loc[X_tune.index]

param_grid = {
    "model__n_estimators": [50],
    "model__max_depth": [15, 20]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring="neg_mean_absolute_error",
    n_jobs=1,
    verbose=1
)

print("\nStarting GridSearchCV on 3000 records...")

grid_search.fit(X_tune, y_tune)

print("\nBest parameters:")
print(grid_search.best_params_)


# 8. TRAIN BEST MODEL ON FULL TRAINING DATA

best_model = grid_search.best_estimator_

print("\nTraining final model on full training data...")

best_model.fit(X_train, y_train)


# 9. MODEL EVALUATION

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== MODEL EVALUATION =====")
print(f"MAE: Rs. {mae:,.2f}")
print(f"RMSE: Rs. {rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"R2 Percentage: {r2 * 100:.2f}%")


# 10. SAVE MODEL

joblib.dump(best_model, "models/car_price_model.pkl")

print("\nModel saved successfully!")
print("Location: models/car_price_model.pkl")

print("\n===== PROJECT TRAINING COMPLETED =====")
