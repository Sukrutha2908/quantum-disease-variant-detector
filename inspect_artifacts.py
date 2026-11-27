
import os
import json
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

# 1. Inspect model configuration
config_path = os.path.join(ARTIFACT_DIR, "best_model_config.json")

print("\n========== MODEL CONFIGURATION ==========")

with open(config_path, "r") as file:
    config = json.load(file)

print(config)

# 2. Inspect Random Forest
model_path = os.path.join(
    ARTIFACT_DIR,
    "best_random_forest_100_pca.pkl"
)

model = joblib.load(model_path)

print("\n========== RANDOM FOREST ==========")
print("Model type:", type(model).__name__)
print("Expected features:", getattr(model, "n_features_in_", "Unknown"))
print("Classes:", getattr(model, "classes_", "Unknown"))

# 3. Inspect PCA
pca_path = os.path.join(
    ARTIFACT_DIR,
    "pca_100_components.pkl"
)

pca = joblib.load(pca_path)

print("\n========== PCA ==========")
print("PCA type:", type(pca).__name__)
print("Input features:", getattr(pca, "n_features_in_", "Unknown"))
print("Output components:", getattr(pca, "n_components_", "Unknown"))

# 4. Inspect preprocessing objects
preprocess_path = os.path.join(
    ARTIFACT_DIR,
    "complete_preprocessing_objects.pkl"
)

preprocessing = joblib.load(preprocess_path)

print("\n========== PREPROCESSING OBJECTS ==========")
print("Object type:", type(preprocessing).__name__)

if isinstance(preprocessing, dict):
    for name, obj in preprocessing.items():
        print(f"{name}: {type(obj).__name__}")
else:
    print("Attributes:", [
        name for name in dir(preprocessing)
        if not name.startswith("_")
    ])

print("\n========== INSPECTION COMPLETED ==========")


print("\n========== DETAILED PREPROCESSING INSPECTION ==========")

for name, obj in preprocessing.items():

    print(f"\n{name}")
    print("Type:", type(obj).__name__)

    if hasattr(obj, "n_features_in_"):
        print("Input features:", obj.n_features_in_)

    if hasattr(obj, "n_features_out_"):
        print("Output features:", obj.n_features_out_)

    if hasattr(obj, "feature_names_in_"):
        print("Feature names:")
        print(list(obj.feature_names_in_))

    if name == "frequency_mappings":
        print("Number of mappings:", len(obj))
        for feature, mapping in obj.items():
            print(
                feature,
                "mapping entries:",
                len(mapping) if hasattr(mapping, "__len__") else "Unknown"
            )

    if name == "frequency_map":
        print("Mapping keys:", list(obj.keys()))

print("\n========== PCA FEATURE DETAILS ==========")

if hasattr(pca, "feature_names_in_"):
    print("PCA input feature names:")
    print(list(pca.feature_names_in_))

print("\n========== INSPECTION COMPLETE ==========")


print("\n========== FREQUENCY MAP DETAILS ==========")

print("Frequency mapping dictionary:")
print(preprocessing["frequency_mappings"])

print("\nFrequency map sample:")
frequency_map = preprocessing["frequency_map"]

for index, (key, value) in enumerate(frequency_map.items()):
    if index >= 10:
        break
    print(repr(key), "=>", repr(value))

print("\nFrequency map value type:")
if frequency_map:
    first_value = next(iter(frequency_map.values()))
    print(type(first_value).__name__)
    print("Example value:", first_value)

print("\n========== ONE-HOT ENCODER DETAILS ==========")

encoder = preprocessing["onehot_encoder"]

for feature, categories in zip(
    encoder.feature_names_in_,
    encoder.categories_
):
    print(f"\n{feature}:")
    print(list(categories))

print("\nOne-hot output feature count:")
print(len(encoder.get_feature_names_out()))

print("\n========== SCALER DETAILS ==========")

scaler = preprocessing["scaler"]

for feature, mean, scale in zip(
    scaler.feature_names_in_,
    scaler.mean_,
    scaler.scale_
):
    print(feature, "mean:", mean, "scale:", scale)

print("\n========== INSPECTION COMPLETE ==========")
