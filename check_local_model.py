
import json

import joblib
import numpy as np
import pandas as pd

# Загружаем модель и масштабировщик
model = joblib.load("models/ciciot2023_lightgbm_model.pkl")
scaler = joblib.load("models/ciciot2023_scaler.pkl")

# Загружаем список признаков
with open(
    "models/ciciot2023_features.json",
    encoding="utf-8"
) as file:
    features = json.load(file)

# Читаем исходный CSV
csv_path = (
    "data/raw/"
    "part-00000-363d1ba3-8ab5-4f96-bc25-4d5862db7cb9-c000.csv"
)

data = pd.read_csv(csv_path, nrows=23)

# Выбираем две уже проверенные записи
test_data = data.iloc[[0, 22]]

# Формируем признаки в нужном порядке
X = test_data[features].to_numpy(dtype=np.float32)

# Применяем сохранённый масштабировщик
X_scaled = scaler.transform(X)

# Получаем прогнозы
predictions = model.predict(X_scaled)
probabilities = model.predict_proba(X_scaled)

print("Классы модели:", model.classes_)

for i, index in enumerate([0, 22]):
    predicted_class = predictions[i]
    confidence = probabilities[i].max() * 100

    print(f"\nЗапись {index}")
    print("Исходная метка:", test_data.iloc[i]["label"])
    print("Прогноз модели:", predicted_class)
    print(f"Уверенность: {confidence:.2f}%")
