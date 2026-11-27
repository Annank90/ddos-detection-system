
import json
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

API_URL = "http://127.0.0.1:8000"
BATCH_SIZE = 500

st.set_page_config(
    page_title="Интеллектуальное обнаружение сетевых атак",
    layout="wide"
)

st.title("Интеллектуальное обнаружение сетевых атак")

st.write(
    "Программная система предназначена для автоматизированного "
    "анализа сетевого трафика и выявления потенциальных сетевых атак. "
    "Классификация выполняется предварительно обученной моделью "
    "машинного обучения LightGBM, запущенной локально."
)

st.subheader("Описание работы системы")

st.write(
    "После загрузки CSV-файла система случайным образом выбирает "
    "указанное пользователем количество записей, анализирует "
    "характеристики сетевого трафика и относит каждую запись "
    "к одному из двух классов: нормальный трафик (Benign) "
    "или сетевая атака (Attack)."
)

st.write(
    "По результатам анализа отображаются количество обнаруженных "
    "атак, количество нормальных записей, прогнозы модели и "
    "показатели уверенности. При наличии исходных меток классов "
    "дополнительно рассчитываются показатели качества классификации. "
    "Результаты можно сохранить в CSV-файл."
)

st.subheader("Требования к входному файлу")

st.markdown(
    """
    - **Формат:** CSV с названиями столбцов в первой строке.
    - **Данные:** числовые характеристики сетевого трафика,
      совместимые с набором CICIoT2023.
    - **Признаки:** обязательны 20 признаков обученной модели.
      Дополнительные столбцы допускаются.
    - **Исходная разметка:** столбец `label` необязателен.
      Если он содержит классы CICIoT2023, система сможет
      сравнить прогнозы с исходными метками.
    - **Размер файла:** по умолчанию до 200 МБ.
      Количество строк зависит от размера CSV и доступной памяти.
    - **Количество анализируемых записей:** от 10 до 5000,
      но не больше числа строк файла.
    """
)

with st.expander("Посмотреть названия 20 обязательных признаков"):
    with open(
        "models/ciciot2023_features.json",
        encoding="utf-8"
    ) as file:
        model_features = json.load(file)

    st.write(", ".join(model_features))


st.divider()

st.subheader("Загрузка и настройка анализа")

uploaded_file = st.file_uploader(
    "Загрузите CSV-файл с характеристиками сетевого трафика",
    type="csv"
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        st.success("CSV-файл успешно загружен.")

        col1, col2 = st.columns(2)

        col1.metric(
            "Количество записей в файле",
            len(data)
        )

        col2.metric(
            "Количество столбцов",
            len(data.columns)
        )

        st.write("Предварительный просмотр данных:")
        st.dataframe(
            data.head(),
            use_container_width=True
        )

        missing = [
            name for name in model_features
            if name not in data.columns
        ]

        if missing:
            st.error(
                "Файл несовместим с моделью. "
                "Отсутствуют обязательные признаки: "
                + ", ".join(missing)
            )

        elif len(data) < 10:
            st.warning(
                "Файл содержит менее 10 записей. "
                "Для запуска анализа необходимо не менее 10."
            )

        else:
            max_records = min(5000, len(data))

            sample_size = st.number_input(
                (
                    "Количество случайных записей для анализа "
                    f"(от 10 до {max_records})"
                ),
                min_value=10,
                max_value=max_records,
                value=min(500, max_records),
                step=10,
                help=(
                    "Укажите, сколько записей система должна "
                    "случайно выбрать из всего загруженного файла. "
                    "Максимальное количество — 5000."
                )
            )

            seed = st.number_input(
                "Число воспроизводимости выборки (от 0 до 1 000 000)",
                min_value=0,
                max_value=1000000,
                value=42,
                step=1,
                help=(
                    "Это число управляет случайным отбором записей. "
                    "При одинаковом значении и том же CSV "
                    "выборка будет одинаковой. "
                    "Для получения другой выборки измените число."
                )
            )

            st.caption(
                "По умолчанию используется число 42. "
                "Оно позволяет повторить эксперимент "
                "на тех же записях."
            )

            if st.button(
                "Запустить анализ",
                type="primary"
            ):

                selected = data.sample(
                    n=int(sample_size),
                    random_state=int(seed)
                ).copy()

                selected.insert(
                    0,
                    "Номер строки в исходном CSV",
                    selected.index + 2
                )

                X = selected[model_features].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if not np.isfinite(X.to_numpy()).all():
                    st.error(
                        "В выбранных записях обнаружены "
                        "пропущенные, бесконечные или "
                        "некорректные числовые значения."
                    )

                else:
                    all_predictions = []
                    all_confidences = []

                    total = len(selected)

                    progress = st.progress(0)
                    status = st.empty()

                    for start in range(0, total, BATCH_SIZE):

                        end = min(
                            start + BATCH_SIZE,
                            total
                        )

                        samples = X.iloc[start:end].to_dict(
                            orient="records"
                        )

                        request = Request(
                            API_URL + "/predict",
                            data=json.dumps({
                                "samples": samples
                            }).encode("utf-8"),
                            headers={
                                "Content-Type": "application/json"
                            },
                            method="POST"
                        )

                        with urlopen(
                            request,
                            timeout=120
                        ) as response:
                            result = json.load(response)

                        predictions = result["predictions"]
                        confidences = result["confidences"]

                        if (
                            len(predictions) != end - start
                            or len(confidences) != end - start
                        ):
                            raise ValueError(
                                "Сервер вернул неполные результаты."
                            )

                        all_predictions.extend(predictions)
                        all_confidences.extend(confidences)

                        progress.progress(end / total)

                        status.write(
                            f"Обработано {end} из {total} записей"
                        )

                    selected["Прогноз модели"] = all_predictions

                    selected["Уверенность, %"] = [
                        round(value * 100, 2)
                        for value in all_confidences
                    ]

                    attacks = all_predictions.count("Attack")
                    benign = all_predictions.count("Benign")

                    st.subheader("Результаты классификации")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Проверено записей",
                        total
                    )

                    col2.metric(
                        "Обнаружено атак",
                        attacks
                    )

                    col3.metric(
                        "Нормальный трафик",
                        benign
                    )

                    result_columns = [
                        "Номер строки в исходном CSV"
                    ]

                    if "label" in selected.columns:

                        # Проверяем корректность исходных меток
                        raw_labels = (
                            selected["label"]
                            .astype("string")
                            .str.strip()
                        )

                        unknown_labels = (
                            raw_labels.isna()
                            | raw_labels.eq("")
                        ).fillna(True)

                        if unknown_labels.any():
                            st.warning(
                                "В исходной разметке есть пустые метки. "
                                "Показатели качества не рассчитываются."
                            )

                        else:
                            actual = raw_labels.apply(
                                lambda value: (
                                    "Benign"
                                    if value.lower()
                                    in ("benigntraffic", "benign")
                                    else "Attack"
                                )
                            )

                            selected["Фактический класс"] = actual

                            selected["Результат проверки"] = np.where(
                                actual == selected["Прогноз модели"],
                                "Верно",
                                "Ошибка"
                            )

                            correct = int(
                                (
                                    selected["Результат проверки"]
                                    == "Верно"
                                ).sum()
                            )

                            st.write(
                                f"Правильных прогнозов: "
                                f"**{correct} из {total}**"
                            )

                            st.write(
                                f"Ошибочных прогнозов: "
                                f"**{total - correct}**"
                            )

                            st.subheader("Показатели качества")

                            metrics = st.columns(4)

                            metrics[0].metric(
                                "Доля правильных прогнозов",
                                f"{accuracy_score(actual, all_predictions):.2%}",
                                help="Accuracy — доля всех правильных прогнозов."
                            )

                            metrics[1].metric(
                                "Точность обнаружения атак",
                                f"{precision_score(actual, all_predictions, pos_label='Attack', zero_division=0):.2%}",
                                help=(
                                    "Precision — доля настоящих атак "
                                    "среди записей, признанных атаками."
                                )
                            )

                            metrics[2].metric(
                                "Полнота обнаружения атак",
                                f"{recall_score(actual, all_predictions, pos_label='Attack', zero_division=0):.2%}",
                                help=(
                                    "Recall — доля обнаруженных атак "
                                    "среди всех настоящих атак."
                                )
                            )

                            metrics[3].metric(
                                "F1-мера",
                                f"{f1_score(actual, all_predictions, pos_label='Attack', zero_division=0):.2%}",
                                help=(
                                    "F1-score — гармоническое среднее "
                                    "точности и полноты обнаружения атак."
                                )
                            )

                            matrix = confusion_matrix(
                                actual,
                                all_predictions,
                                labels=["Benign", "Attack"]
                            )

                            st.write("Матрица ошибок:")

                            st.dataframe(
                                pd.DataFrame(
                                    matrix,
                                    index=[
                                        "Факт: нормальный трафик",
                                        "Факт: атака"
                                    ],
                                    columns=[
                                        "Прогноз: нормальный",
                                        "Прогноз: атака"
                                    ]
                                ),
                                use_container_width=True
                            )

                            result_columns += [
                                "label",
                                "Фактический класс"
                            ]

                    result_columns += [
                        "Прогноз модели",
                        "Уверенность, %"
                    ]

                    if "Результат проверки" in selected.columns:
                        result_columns.append(
                            "Результат проверки"
                        )

                    st.subheader("Таблица результатов")

                    st.dataframe(
                        selected[result_columns],
                        use_container_width=True
                    )

                    csv_result = selected.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "Скачать результаты анализа (CSV)",
                        data=csv_result,
                        file_name="classification_results.csv",
                        mime="text/csv"
                    )

    except Exception as error:
        st.error(f"Ошибка обработки файла: {error}")
