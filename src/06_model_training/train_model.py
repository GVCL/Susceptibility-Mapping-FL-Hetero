# This script performs spatial model training and testing for environmental susceptibility mapping.
# It:
# 1.Loads grid polygons and vector point data (with factor and label attributes).
# 2.Lets the user choose which grids to use for training
# 3.Uses points outside those grids for testing.
# 4.Lets the user select which environmental factors (features) to include.
# 5.Trains and tunes a Random Forest classifier.
# 6.Evaluates model performance.
# 7.Saves both the training data shapefile and the trained model for future use.

import geopandas as gpd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
import time
import joblib
import os
import sys
start_time= time.time()


# ===============================
# Step 1: Load shapefiles
# ===============================
grid_file = r"./data/grids/grids15x15.shp"           # 15x15 km grids
points_file = r"./outputs/points_with_factors/MergedPoints_withFactors_final.shp" # vector points
model_folder = r"./outputs/models"

grids = gpd.read_file(grid_file)
points = gpd.read_file(points_file)

# Ensure CRS is the same
if grids.crs != points.crs:
    points = points.to_crs(grids.crs)

# ===============================
# Step 2: User selects grid labels
# ===============================
print("Available Grid Labels:\n", grids["id"].unique())  # <-- change 'grid_id' if needed
# selected_labels = input("Enter 8 grid labels (comma-separated): ").split(",")
# selected_labels = [lbl.strip() for lbl in selected_labels]

selected_labels = input("Enter 8 grid labels (comma-separated): ").split(",")
# Convert to correct type (int if IDs are numbers)
if grids["id"].dtype.kind in "iuf":  # integer/float
    selected_labels = [int(lbl.strip()) for lbl in selected_labels]
else:
    selected_labels = [lbl.strip() for lbl in selected_labels]

# ===============================
# Step 3: Separate points inside and outside selected grids
# ===============================
selected_grids = grids[grids["id"].isin(selected_labels)]

# Points inside selected grids
points_in_train_area = gpd.sjoin(points, selected_grids, how="inner", predicate="within")

# Points outside selected grids → for testing
points_outside_train_area = points[~points.index.isin(points_in_train_area.index)]

print(f"Points in selected grids: {len(points_in_train_area)}")
print(f"Points outside selected grids: {len(points_outside_train_area)}")

# ===============================
# Step 4: Training dataset
# ===============================
train_points = points_in_train_area
print(f"Training points: {len(train_points)}")

import os

# # ===============================
# # Step X: Save points inside training grids
# # ===============================

# Create folder if it doesn't exist
output_folder = r"./outputs/models"
os.makedirs(output_folder, exist_ok=True)

# Define output path
output_path = os.path.join(output_folder, "points_in_train_area.shp")

# Save to shapefile
points_in_train_area.to_file(output_path)

print(f"Saved points inside selected grids to: {output_path}")


# ===============================
# Step 5: Validation + Testing split (50/50 of outside points)
# ===============================
# val_points, test_points = train_test_split(
#     points_outside_train_area, test_size=0.5, random_state=42
# )
# print(f"Validation points: {len(val_points)}")
# print(f"Testing points: {len(test_points)}")

test_points = points_outside_train_area
print(f"Testing points: {len(test_points)}")


# ===============================
# Step 6: Train model
# ===============================

from availableFactors import detect_factors
# Step 6: Detect factors automatically
available_factors = detect_factors(train_points)


# Ask user to select factors
selected_keys = input("\nEnter factor numbers (comma-separated, e.g., 1,3): ").split(",")
selected_keys = [k.strip() for k in selected_keys if k.strip()]

# Map selected factors to actual columns (handles one-hot prefixes)
selected_cols = []
for key in selected_keys:
    factor_name = available_factors.get(key)
    if factor_name:
        matching_cols = [col for col in train_points.columns if col.startswith(factor_name)]
        selected_cols.extend(matching_cols)

print(f"\nSelected columns for training: {selected_cols}")


# print("\nAvailable columns in points shapefile:")
# print(points.columns.tolist())
# Ask for features
# feature_cols = input(
#     "\nEnter feature column names (comma-separated): "
# ).split(",")
# feature_cols = [c.strip() for c in feature_cols if c.strip()]

# Ask for target (label) column
target_col = input("Enter the target column (label): ").strip()

X_train = train_points[selected_cols]
y_train = train_points[target_col]

# X_val = val_points[feature_cols]
# y_val = val_points[target_col]

X_test = test_points[selected_cols]
y_test = test_points[target_col]

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ===============================
# Step 8: Measure Accuracy of the model without tuning
# ===============================

from measAcc import evaluate_model

# After fitting your model:
metrics = evaluate_model(model, X_train, y_train, X_test, y_test)

from tuning import tune_random_forest

# Example usage inside your loop
best_model,metrics = tune_random_forest(
    X_train, y_train, X_test, y_test,
    scoring_metric='roc_auc',
    plot_roc=True,
    use_bayes=True,       # ✅ turn Bayesian optimization on/off
    n_iter_bayes=20       # ✅ control iterations (time vs accuracy)
)
# Optional: access values programmatically
print("\nStored Metrics Dict:", metrics)



# ===============================
# Step 9: Save trained model
# ===============================


model_name = input("\nEnter a name for the saved model (without extension): ").strip()
if not model_name:
    model_name = "trained_model"  # fallback default


model_path = os.path.join(model_folder, f"{model_name}.pkl")
joblib.dump(best_model, model_path)
print(f"\nModel saved to: {model_path}")

end_time = time.time()
elapsed_time = end_time - start_time

print(f"\n⏱️ Total execution time: {elapsed_time:.2f} seconds")
