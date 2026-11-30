from pathlib import Path
import json

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"


def load_model_artifacts():

    model_path = MODEL_DIR / "agrishift_kmeans.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"

    model = joblib.load(model_path)

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


def predict_cluster(crop_area_values):

    if not isinstance(crop_area_values, dict):
        raise ValueError("Input must be a dictionary.")

    if not crop_area_values:
        raise ValueError("No crop values provided.")

    model, metadata = load_model_artifacts()

    crop_columns = metadata["crop_columns"]

    crop_index = {
        crop: index
        for index, crop in enumerate(crop_columns)
    }

    row = np.zeros(len(crop_columns), dtype=float)

    for crop, value in crop_area_values.items():

        if crop not in crop_index:
            continue

        number = float(value)

        if not np.isfinite(number) or number < 0:
            raise ValueError(
                "Crop areas must be finite and non-negative."
            )

        row[crop_index[crop]] = number

    total_area = row.sum()

    if total_area <= 0:
        raise ValueError(
            "Enter a positive area for at least one recognised crop."
        )

    crop_shares = row / total_area

    transformed = np.sqrt(crop_shares).reshape(1, -1)

    prediction = model.predict(transformed)

    return int(prediction[0])