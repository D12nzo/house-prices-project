***

# 🏠 House Prices: End-to-End ML Project

## 📌 Project Overview
Проект представляет собой полный цикл решения задачи машинного обучения (End-to-End ML Pipeline) для предсказания стоимости недвижимости. В рамках проекта пройден путь от разведочного анализа данных (EDA) и Feature Engineering до настройки гиперпараметров моделей и создания автоматизированного пайплайна.

---

## 📊 Dataset
**Kaggle:** [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)

---

## 🔍 What is Done

### 1. Exploratory Data Analysis (EDA)
- Анализ распределения целевой переменной с логарифмическим преобразованием.
- Выявление пропущенных значений и аномальных выбросов.
- Оценка важности признаков с использованием метрики *Mutual Information*.

### 2. Feature Engineering
- Создание новых информативных признаков, улучшающих качество прогноза.
- Обработка категориальных и числовых переменных.

### 3. Preprocessing Pipeline
- Использование `ColumnTransformer` для предобработки данных:
  - Масштабирование числовых признаков.
  - Кодирование категориальных признаков.

### 4. Modeling
- Обучение базовой модели (`RandomForestRegressor`).
- Оптимизация гиперпараметров ансамблевых моделей (`XGBoost` и `CatBoost`).
- Оценка стабильности качества с помощью кросс-валидации.

---

## 📁 Project Structure

```text
HOUSE-PRICES/
├── .venv/                      # Виртуальное окружение Python
├── catboost_info/              # Служебные файлы и логи CatBoost
├── data/                       # Исходные и обработанные данные
│   ├── processed/              # Обработанные наборы train / test
│   └── raw/                    # Исходные файлы train.csv / test.csv
├── models/outputs/             # Результаты обучения моделей
│   ├── metrics/                # Метрики и лучшие гиперпараметры (best_params.json)
│   └── submissions/            # Файлы с предсказаниями (submission.csv)
├── notebooks/                  # Jupyter Notebook-исследования
│   ├── 01_eda_research.ipynb   # Разведочный анализ данных
│   └── 02_modeling.ipynb       # Построение и оценка моделей
├── src/                        # Исходный код пайплайна
│   ├── data/                   # Модули предобработки
│   ├── features/               # Генерация признаков
│   ├── models/                 # Обучение и тюнинг
│   └── utils/                  # Конфигурационные файлы
├── .gitignore
├── README.md
├── requirements.txt
└── run_pipeline.py             # Главный скрипт для запуска пайплайна
```

---

## 🚀 Usage

### 1. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 2. Запуск пайплайна
Для запуска полного цикла (предобработка, обучение и генерация предсказаний) выполните:
```bash
python run_pipeline.py
```

---

## 📈 Results

Финальное качество оценивалось с помощью метрики RMSE на кросс-валидации:

| Метрика | Значение |
| :--- | :--- |
| **Mean RMSE** | `0.11228` |
| **Std RMSE** | `0.00642` |

---

Автор: Danil (D12nzo)

***