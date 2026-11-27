
import json

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


app = FastAPI(
    title="Network Attack Detection API",
    description="Локальная система обнаружения сетевых атак",
    version="1.1.0"
)

# Загружаем модель и масштабировщик один раз
model = joblib.load("models/ciciot2023_lightgbm_model.pkl")
scaler = joblib.load("models/ciciot2023_scaler.pkl")

with open(
    "models/ciciot2023_features.json",
    encoding="utf-8"
) as file:
    model_features = json.load(file)


class PredictionRequest(BaseModel):
    samples: list[dict[str, float]] = Field(min_length=1)


@app.get("/")
def home():
    return {
        "message": "Network Attack Detection API",
        "status": "running",
        "model": "Local LightGBM"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "LightGBM",
        "feature_count": len(model_features)
    }


@app.post("/predict")
def predict(request_data: PredictionRequest):

    try:
        # Проверяем наличие всех необходимых признаков
        for index, sample in enumerate(request_data.samples):
            missing = [
                feature for feature in model_features
                if feature not in sample
            ]

            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Запись {index}: отсутствуют признаки {missing}"
                    )
                )

        # Формируем матрицу признаков в правильном порядке
        X = np.array(
            [
                [sample[feature] for feature in model_features]
                for sample in request_data.samples
            ],
            dtype=np.float32
        )

        if not np.isfinite(X).all():
            raise HTTPException(
                status_code=422,
                detail="Обнаружены некорректные числовые значения"
            )

        # Масштабирование и классификация
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)

        labels = [
            "Attack" if int(prediction) == 1 else "Benign"
            for prediction in predictions
        ]

        confidences = [
            round(float(max(row)), 4)
            for row in probabilities
        ]

        return {
            "count": len(labels),
            "predictions": labels,
            "confidences": confidences,
            "model": "Local LightGBM",
            "dataset": "ciciot2023"
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка классификации: {error}"
        )
