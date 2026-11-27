
import json
from urllib.request import Request, urlopen

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# 1. Загружаем исходный датасет
csv_path = (
    "data/raw/"
    "part-00000-363d1ba3-8ab5-4f96-bc25-4d5862db7cb9-c000.csv"
)

data = pd.read_csv(csv_path, nrows=10000)

# 2. Загружаем список признаков готовой модели
with open(
    "models/ciciot2023_features.json",
    encoding="utf-8"
) as file:
    features = json.load(file)

# 3. Выбираем по 50 записей каждого класса
benign = data[
    data["label"].str.lower() == "benigntraffic"
].sample(n=50, random_state=42)

attacks = data[
    data["label"].str.lower() != "benigntraffic"
].sample(n=50, random_state=42)

test_data = pd.concat(
    [benign, attacks],
    ignore_index=True
)

# 4. Формируем правильные ответы
y_true = [
    "Benign" if label.lower() == "benigntraffic"
    else "Attack"
    for label in test_data["label"]
]

# 5. Подготавливаем данные для API
samples = test_data[features].to_dict(orient="records")

url = (
    "https://tbommawa-iot-ids-api.hf.space/"
    "batch_predict?dataset=ciciot2023&model=lightgbm"
)

request = Request(
    url,
    data=json.dumps(samples).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("Отправляем 100 записей модели...")

with urlopen(request, timeout=120) as response:
    result = json.load(response)

# 6. Получаем прогнозы
y_pred = result["predictions"]

if len(y_pred) != len(y_true):
    raise ValueError("Количество прогнозов не совпадает с числом записей")

# 7. Рассчитываем показатели качества
print("\nРЕЗУЛЬТАТЫ ПРОВЕРКИ")
print("Всего записей:", len(y_true))

correct = sum(
    actual == predicted
    for actual, predicted in zip(y_true, y_pred)
)

print("Правильных прогнозов:", correct)
print("Ошибочных прогнозов:", len(y_true) - correct)

print("\nМЕТРИКИ")
print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
print("Precision:", round(
    precision_score(y_true, y_pred, pos_label="Attack"), 4
))
print("Recall:", round(
    recall_score(y_true, y_pred, pos_label="Attack"), 4
))
print("F1-score:", round(
    f1_score(y_true, y_pred, pos_label="Attack"), 4
))

print("\nМАТРИЦА ОШИБОК")
print("Порядок классов: Benign, Attack")
print(confusion_matrix(
    y_true, y_pred,
    labels=["Benign", "Attack"]
))
