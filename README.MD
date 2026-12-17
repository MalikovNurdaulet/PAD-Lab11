<div align="center">

# 🌐 Лабораторная работа № 11

### Веб-сервис для модели машинного обучения: Pydantic и FastAPI

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white)

**Студент:** Маликов Нурдаулет  
**Тема:** Воспроизводимый ML-проект в Git  
**Специальность:** Прикладная статистика и Data Science  
**Проверил(а):** Тихонова О. А.  
**Репозиторий:** [MalikovNurdaulet/PAD-Lab11](https://github.com/MalikovNurdaulet/VOT-Lab11)  
**Ветка:** [MalikovNurdaulet/PAD-Lab11/Lab11-fastapi-service](https://github.com/MalikovNurdaulet/VOT-Lab11/tree/lab11-fastapi-service)
</div>


## 1. Цель работы
Научиться строить и настраивать решающие деревья, случайный лес и градиентный бустинг 
для задачи регрессии, сравнивать их с линейной моделью, интерпретировать дерево и 
важность признаков, а также оформлять эксперименты воспроизводимо: в виде Python
классов, конфигурационных файлов и истории в Git.

## 2. Что вы научитесь делать
- создать Git-репозиторий проекта с понятной структурой папок
- загрузить очищенные данные из ЛР7 и повторить базовую линейную модель
- обучить решающее дерево без ограничений и убедиться, что оно переобучается
- подобрать глубину дерева на кросс-валидации и прочитать правила дерева
- обучить случайный лес, получить OOB-оценку и важность признаков
- обучить градиентный бустинг, исследовать число деревьев и раннюю остановку
- сравнить все модели в одной таблице
- оформить эксперименты как классы Python с YAML-конфигами и JSON-отчётами, зафиксировать их в Git
- выполнить самостоятельные задания и ответить на контрольные вопросы

## 3. Теория
### 3.1.  Решающее дерево
Решающее дерево (Decision Tree) — модель, которая последовательно разделяет данные по условиям вида «признак ≤ порог».
- Корень — исходная выборка.
- Узел — условие разбиения данных.
- Лист — итоговый прогноз (в регрессии — среднее значение целевой переменной).
- Обучение — выбор разбиений, максимально уменьшающих дисперсию.
- Переобучение — слишком глубокое дерево запоминает обучающие данные.

Для ограничения переобучения используют:
- max_depth — максимальная глубина дерева;
- min_samples_leaf — минимальное количество объектов в листе;
- max_leaf_nodes — максимальное количество листьев.  

Преимущество: деревья легко интерпретируются и не требуют нормализации признаков.

### 3.2. Ансамбли деревьев
**Случайный лес (Random Forest)**
Ансамбль деревьев, которые обучаются независимо друг от друга
на случайных выборках объектов и признаков.
Итоговый прогноз — среднее прогнозов всех деревьев.

**Цель:** уменьшение дисперсии и переобучения.
**Основные гиперпараметры:**
- `n_estimators` — количество деревьев;
- `max_features` — количество признаков, рассматриваемых при разбиении;
- `min_samples_leaf` — минимальное количество объектов в листе.
---
**Градиентный бустинг (Gradient Boosting)**
Ансамбль деревьев, которые обучаются последовательно.
Каждое новое дерево исправляет ошибки текущего ансамбля.

**Цель:** уменьшение смещения и повышение точности прогнозирования.
**Основные гиперпараметры:**
- `n_estimators` — количество деревьев;
- `learning_rate` — вклад каждого нового дерева;
- `max_depth` — максимальная глубина дерева;
- `subsample` — доля объектов для обучения каждого дерева;
- `n_iter_no_change` — количество итераций без улучшения
  до остановки обучения.
---
### Сравнение методов

| Критерий | Random Forest | Gradient Boosting |
|---|---|---|
| Обучение | Независимое | Последовательное |
| Глубина деревьев | Обычно глубокие | Обычно неглубокие |
| Принцип работы | Усреднение прогнозов | Исправление ошибок |
| Основная цель | Уменьшение дисперсии (Variance) | Уменьшение смещения (Bias) |
| Риск переобучения | Ниже | Выше |
| Параллельное обучение деревьев | Возможно | Ограничено |
| Чувствительность к гиперпараметрам | Ниже | Выше |

**Главное отличие:** случайный лес усредняет прогнозы независимых
деревьев, а градиентный бустинг последовательно исправляет ошибки
ансамбля.

## 4. Подготовка окружения
### 4.1. Установка библиотек
```console
PS C:\Users\User\Projects\pad-lab11> python -m venv .venv
PS C:\Users\User\Projects\pad-lab11> .venv\Scripts\Activate.ps1
    (.venv) PS C:\Users\User\Projects\pad-lab11> pip install pandas scikit-learn matplotlib pyyaml joblib
    ...
    Installing collected packages: tzdata, threadpoolctl, pyyaml, pyparsing, pillow, packaging, numpy, narwhals, kiwisolver, fonttools, cycler, cloudpickle, scipy, python-dateutil, joblib, contourpy, scikit-learn, pandas, matplotlib
    Successfully installed cloudpickle-3.1.3 contourpy-1.4.0 cycler-0.12.1 fonttools-4.69.1 joblib-1.6.0 kiwisolver-1.5.1 matplotlib-3.11.2 narwhals-2.31.0 numpy-2.5.5 packaging-26.4 pandas-3.1.2 pillow-13.0.0 pyparsing-3.3.4 python-dateutil-4.0.0 pyyaml-6.0.5 scikit-learn-1.10.0 scipy-1.18.1 threadpoolctl-3.8.0 tzdata-2026.6

    [notice] A new release of pip is available: 26.2.1 -> 26.3.1
    [notice] To update, run: python.exe -m pip install --upgrade pip
```

### 4.2. Набор данных
Датасет содержит 600 объявлений об аренде квартир в Астане и 15 столбцов. Средняя цена — 291 100 тенге. Целевая переменная — месячная арендная плата `price` (тенге). Для обучения берутся только семь признаков:
```console
    <class 'pandas.DataFrame'>
    RangeIndex: 600 entries, 0 to 599
    Data columns (total 15 columns):
    #   Column      Non-Null Count  Dtype  
    ---  ------      --------------  -----  
    0   id          600 non-null    int64  
    1   date        600 non-null    str    
    2   district    600 non-null    str    
    3   rooms       600 non-null    int64  
    4   area        600 non-null    float64
    5   floor       598 non-null    float64
    6   floors      600 non-null    int64  
    7   year        573 non-null    float64
    8   furniture   555 non-null    str    
    9   price       600 non-null    int64  
    10  area_raw    550 non-null    float64
    11  area_nan    600 non-null    int64  
    12  price_m2    600 non-null    float64
    13  floor_type  600 non-null    str    
    14  age_group   573 non-null    str    
    dtypes: float64(5), int64(5), str(5)
    memory usage: 70.4 KB
```

| Признак | Назначение | Пропуски |
|---|---|---:|
| rooms | число комнат | 0 |
| area_raw | площадь, м² | 50 |
| floor | этаж квартиры | 2 |
| floors | этажность дома | 0 |
| year | год постройки | 27 |
| district | район | 0 |
| furniture | наличие мебели | 45 |
| price | цена (целевой показатель) | 0 |

## 5. Практическая часть
### 5.1. Шаг 1. Репозиторий Git и структура проекта 
Структура готового проекта:

```text
PAD-Lab11/
├── data/
│   └── astana_rent_clean.csv
├── src/
│   ├── __init__.py
├── configs/
├── models/
├── reports/
├── assets/
├── lab9.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

```console
(.venv) PS C:\Users\User\Projects\pad-lab11> git log --oneline
    610e366 (HEAD -> main, origin/main) ЛР11: структура проекта и данные
    304d1ef ЛР11: Начало и Теория
```

### 5.2. Шаг 2. Данные и базовая модель 
#### 1. Загрузка и разделение данных
```python
df = pd.read_csv("data/astana_rent_clean.csv")
```
**Результат:**

```text
(450, 7) (150, 7)
```
#### 2. Предварительная обработка данных
| Преобразование | Назначение |
| :--- | :--- |
| SimpleImputer: median | Заполнение числовых пропусков |
| SimpleImputer: most_frequent | Заполнение категориальных пропусков |
| add_indicator | Создание индикаторов пропущенных значений |
| StandardScaler | Стандартизация числовых признаков |
| OneHotEncoder | Кодирование категориальных признаков |

#### 3. Результаты обучения
| Модель | R² CV | R² Test | MAE Test |
| :--- | ---: | ---: | ---: |
| **Linear Regression** | **0.846** | **0.815** | **38 921 ₸** |

Полученная модель объясняет приблизительно 81,5% вариации стоимости аренды на тестовой выборке.  
Средняя абсолютная ошибка составляет 38 921 тенге.

<div align="center">

![Результаты линейной регрессии](assets/output1.png)

</div>


### 5.3. Шаг 3. Решающее дерево без ограничений 
#### 1. Обучение модели
```python
from sklearn.tree import DecisionTreeRegressor 
  
tree = make_pipeline(make_prep(), DecisionTreeRegressor(random_state=42)) 
tree.fit(X_train, y_train) 
dt = tree[-1] 
```

#### 2. Параметры модели

| Гиперпараметр | Значение | Назначение |
| :--- | :--- | :--- |
| max_depth | None | Глубина не ограничена |
| min_samples_split | 2 | Минимальное количество объектов для разбиения |
| min_samples_leaf | 1 | Минимальное количество объектов в листе |
| criterion | squared_error | Критерий разбиения |
| random_state | 42 | Воспроизводимость результатов |

#### 3. Результаты обучения
```console
глубина: 18  листьев: 438
R2 train: 1.0
R2 test:  0.651
```
| Характеристика | Значение |
| :--- | ---: |
| Обучающая выборка | 450 |
| Глубина дерева | 18 |
| Количество листьев | 438 |
| R² Train | 1.000 |
| R² Test | 0.651 |
| Разница Train и Test | 0.349 |

#### 4. Оценка качества модели
```python
tree_result = evaluate(tree, "Дерево без ограничений")

tree_result
```

| Модель | R² CV | R² Train | R² Test | MAE Test |
| :--- | ---: | ---: | ---: | ---: |
| Linear Regression | 0.846 | 0.856 | 0.815 | 38 921 ₸ |
| Decision Tree | 0.716 | 1.000 | 0.651 | 52 673 ₸ |


### 5.4. Шаг 4. Подбор глубины дерева 
#### 1. Подбор гиперпараметра max_depth
```python
import matplotlib.pyplot as plt 
depths = range(1, 16) 
cv_scores, train_scores = [], [] 
for d in depths: 
    m = make_pipeline(make_prep(), DecisionTreeRegressor(max_depth=d, random_state=42)) 
    cv_scores.append(cross_val_score(m, X_train, y_train, cv=5, scoring="r2").mean()) 
    train_scores.append(m.fit(X_train, y_train).score(X_train, y_train)) 
best_depth = depths[int(np.argmax(cv_scores))] 
print("лучшая глубина:", best_depth, " R2_cv:", round(max(cv_scores), 3)) 
```
**Результат:**

```text
Лучшая глубина: 5
R2 CV: 0.768
```
#### 2. Результаты подбора глубины
| max_depth | R² Train | R² CV |
| ---: | ---: | ---: |
| 1 | 0.394 | 0.340 |
| 2 | 0.593 | 0.550 |
| 3 | 0.750 | 0.671 |
| 4 | 0.842 | 0.727 |
| **5** | **0.895** | **0.768** |
| 6 | 0.938 | 0.753 |
| 7 | 0.965 | 0.755 |
| 8 | 0.983 | 0.759 |
| 9 | 0.991 | 0.751 |
| 10 | 0.996 | 0.739 |
| 11 | 0.997 | 0.757 |
| 12 | 0.998 | 0.743 |
| 13 | 0.999 | 0.732 |
| 14 | 1.000 | 0.721 |
| 15 | 1.000 | 0.726 |

<div align="center">

![Подбор глубины дерева](assets/output2.png)

</div>

#### 3. Обучение оптимизированной модели
```python
tree_best = make_pipeline(make_prep(), 
DecisionTreeRegressor(max_depth=best_depth, random_state=42)) 
results.append(evaluate(tree, "Дерево без ограничений")) 
results.append(evaluate(tree_best, f"Дерево, max_depth={best_depth}")) 
pd.DataFrame(results) 
```

**Результат:**
| Модель | R² CV | R² Test | MAE Test |
| :--- | ---: | ---: | ---: |
| Линейная регрессия | 0.846 | 0.815 | 38 921 ₸ |
| Дерево без ограничений | 0.716 | 0.651 | 52 673 ₸ |
| Дерево, max_depth=5 | 0.768 | 0.680 | 50 840 ₸ |

Ограничение позволило снизить уменьшить переобучение.
Оптимальная глубина составила 5, и R² на кросс-валидации 0.768.

### 5.5. Шаг 5. Правила дерева 
#### 1. Обучение дерева глубиной 3
```python
from sklearn.tree import plot_tree, export_text 
small = make_pipeline(make_prep(), DecisionTreeRegressor(max_depth=3, random_state=42)) 
small.fit(X_train, y_train) 
names = [n.split("__")[1] for n in small[:-1].get_feature_names_out()] 
```

#### 2. Визуализация структуры дерева
<div align="center">

![Решающее дерево](assets/output3.png)

</div>

#### 3. Правила принятия решений
```python
print(export_text(small[-1], feature_names=names, decimals=1))
```
**Результат:**

```text
|--- rooms <= 2.5
|   |--- area_raw <= 50.3
|   |   |--- year <= 2007.5
|   |   |   |--- value: [159416.7]
|   |   |--- year >  2007.5
|   |   |   |--- value: [220394.7]
|   |--- area_raw >  50.3
|   |   |--- district_Есиль <= 0.5
|   |   |   |--- value: [232627.7]
|   |   |--- district_Есиль >  0.5
|   |   |   |--- value: [354441.9]
|--- rooms >  2.5
|   |--- district_Есиль <= 0.5
|   |   |--- area_raw <= 87.9
|   |   |   |--- value: [307753.2]
|   |   |--- area_raw >  87.9
|   |   |   |--- value: [413066.7]
|   |--- district_Есиль >  0.5
|   |   |--- area_raw <= 91.6
|   |   |   |--- value: [445918.9]
|   |   |--- area_raw >  91.6
|   |   |   |--- value: [636100.0]
```
#### 4. Интерпретация конечных листьев
| № | Условие | Количество | Прогноз |
| ---: | :--- | ---: | ---: |
| 1 | 1–2 комнаты, площадь до 50,3 м², год до 2008 | 96 | 159 417 ₸ |
| 2 | 1–2 комнаты, площадь до 50,3 м², год с 2008 | 38 | 220 395 ₸ |
| 3 | 1–2 комнаты, площадь больше 50,3 м², не Есиль | 94 | 232 628 ₸ |
| 4 | 1–2 комнаты, площадь больше 50,3 м², Есиль | 43 | 354 442 ₸ |
| 5 | 3+ комнаты, не Есиль, площадь до 87,9 м² | 77 | 307 753 ₸ |
| 6 | 3+ комнаты, не Есиль, площадь больше 87,9 м² | 45 | 413 067 ₸ |
| 7 | 3+ комнаты, Есиль, площадь до 91,55 м² | 37 | 445 919 ₸ |
| 8 | 3+ комнаты, Есиль, площадь больше 91,55 м² | 20 | 636 100 ₸ |

- Самая низкая прогнозируемая стоимость аренды составила 159 417 тенге
- Самая высокая составила  636 100 тенге.


### 5.6. Шаг 6. Случайный лес 
#### 1. Обучение модели
```python
from sklearn.ensemble import RandomForestRegressor 
forest = make_pipeline(make_prep(), 
                       RandomForestRegressor(n_estimators=300, oob_score=True, random_state=42, n_jobs=-1)) 
results.append(evaluate(forest, "Случайный лес")) 
print("OOB R2:", round(forest[-1].oob_score_, 3)) 
results[-1]
```
#### 2. Параметры модели
| Параметр | Значение | Назначение |
| :--- | :--- | :--- |
| n_estimators | 300 | Количество деревьев |
| oob_score | True | Расчёт OOB-оценки |
| random_state | 42 | Воспроизводимость |
| n_jobs | -1 | Параллельное обучение |
| bootstrap | True | Формирование выборок с возвращением |
| max_depth | None | Отсутствие ограничения глубины |
| max_features | 1.0 | Все признаки доступны при поиске разбиения |

#### 3. Результаты обучения

```text
OOB R2: 0.875

{'модель': 'Случайный лес', 'R2_cv': 0.864, 'R2_test': 0.86, 'MAE_test': 34042}
```

**Результат:**
| Метрика | Значение |
| :--- | ---: |
| R² CV | 0.864 |
| R² OOB | 0.875 |
| R² Test | 0.860 |
| MAE Test | 34 042 ₸ |

#### 4. Сравнение моделей

| Модель | R² CV | R² Test | MAE Test |
| :--- | ---: | ---: | ---: |
| Линейная регрессия | 0.846 | 0.815 | 38 921 ₸ |
| Дерево без ограничений | 0.716 | 0.651 | 52 673 ₸ |
| Дерево, max_depth=5 | 0.768 | 0.680 | 50 840 ₸ |
| **Случайный лес** | **0.864** | **0.860** | **34 042 ₸** |

- R² CV увеличился с 0.846 до 0.864;
- R² Test увеличился с 0.815 до 0.860;
- MAE уменьшилась на 4 879 тенге;

### 5.7. Шаг 7. Случайный лес 
#### 1. Расчёт важности признаков
```python
from sklearn.inspection import permutation_importance 
imp = permutation_importance(forest, X_test, y_test, n_repeats=10, random_state=42, scoring="r2") 
imp = pd.Series(imp.importances_mean, index=X_test.columns).sort_values()
```
| Параметр | Назначение |
| :--- | :--- |
| forest | Обученная модель Random Forest |
| X_test | Тестовые признаки |
| y_test | Фактическая стоимость аренды |
| n_repeats | 10 перестановок каждого признака |
| random_state | Воспроизводимость результатов |
| scoring | Метрика R² |

#### 2. Результаты расчёта
| Признак  | Важность |
| :---  | ---: |
| area_raw | 0.687 |
| district | 0.304 |
| rooms | 0.165 |
| year | 0.158 |
| furniture | 0.018 |
| floor | 0.003 |
| floors | -0.001 |

<div align="center">

![Важность признаков](assets/output4.png)

</div>

#### 3. Интерпретация
- Наиболее значимым признаком является `area_raw`
- Наличие furniture, floor и floors оказывают меньшее влияние на качество прогнозирования 
- Сильнее всего цена зависит от площади, затем от района, числа комнат и года постройки. Этаж 
и этажность для леса почти не важны.

### 5.8. Шаг 8. Градиентный бустинг 
#### Параметры модели
| Параметр | Значение |
|---|---:|
| Количество деревьев | 500 |
| Скорость обучения | 0.05 |
| Максимальная глубина | 3 |
| Доля обучающих объектов | 0.8 |
| Random state | 42 |

<p align="center">
  <img src="assets/output5.png" width="800">
</p>

#### Результаты модели
| Метрика | Значение |
|---|---:|
| Лучшее количество деревьев на тесте | 339 |
| Максимальный R² на тесте | 0.899 |
| Количество деревьев после ранней остановки | 413 |
| R² CV | 0.880 |
| R² Test | 0.892 |
| MAE Test | 28 129 ₸ |


### 5.9. Шаг 9. Сравнение моделей 
#### Параметры модели
Для определения наиболее эффективной модели
проведено сравнение по трём метрикам:

- R² CV — качество на 5-кратной кросс-валидации;
- R² Test — качество на тестовой выборке;
- MAE Test — средняя абсолютная ошибка прогноза.

#### Результаты

| Модель | R² CV | R² Test | MAE Test, ₸ |
|---|---:|---:|---:|
| Линейная регрессия | 0.846 | 0.815 | 38 921 |
| Дерево без ограничений | 0.716 | 0.651 | 52 673 |
| Дерево, max_depth=5 | 0.768 | 0.680 | 50 840 |
| Случайный лес | 0.864 | 0.860 | 34 042 |
| **Градиентный бустинг** | **0.880** | **0.892** | **28 129** |

#### Лучшая модель
**Градиентный бустинг**

```python
{'модель': 'Градиентный бустинг',
 'R2_cv': 0.88,
 'R2_test': 0.892,
 'MAE_test': 28129}
 ```

### 5.10. Шаг 10. Эксперименты как классы Python  
#### YAML-конфигурации
| Файл | Модель |
|---|---|
| linear.yaml | Линейная регрессия |
| tree.yaml | Решающее дерево |
| forest.yaml | Случайный лес |
| boosting.yaml | Градиентный бустинг |

#### Запуск экспериментов

```console
(.venv) PS C:\Users\User\Projects\pad-lab11> python -m src.experiment configs/linear.yaml configs/tree.yaml configs/forest.yaml configs/boosting.yaml
    linear    R2_cv=0.846  R2_test=0.815  MAE=38921
    tree      R2_cv=0.768  R2_test=0.68  MAE=50840
    forest    R2_cv=0.864  R2_test=0.86  MAE=34042
    boosting  R2_cv=0.88  R2_test=0.892  MAE=28129
```
#### Сохранение результатов
- `models/*.joblib` — обученные модели;
- `reports/*.json` — параметры и метрики моделей.

### 5.11. Шаг 11. Фиксация экспериментов в Git 
#### Сохранение изменений
```console

(.venv) PS C:\Users\User\Projects\pad-lab11> git commit -m "ЛР11: класс Experiment и 4 эксперимента"                                                 
    [main afbe159] ЛР11: класс Experiment и 4 эксперимента
    10 files changed, 225 insertions(+), 1 deletion(-)
    create mode 100644 configs/boosting.yaml
    create mode 100644 configs/forest.yaml
    create mode 100644 configs/linear.yaml
    create mode 100644 configs/tree.yaml
    create mode 100644 reports/boosting.json
    create mode 100644 reports/forest.json
    create mode 100644 reports/linear.json
    create mode 100644 reports/tree.json
    create mode 100644 src/experiment.py
(.venv) PS C:\Users\User\Projects\pad-lab11> git tag -a lr9-v1 -m "ЛР9: лучшая модель — boosting"
(.venv) PS C:\Users\User\Projects\pad-lab11> git log --oneline --decorate 
    afbe159 (HEAD -> main, tag: lr9-v1) ЛР11: класс Experiment и 4 эксперимента
    e35fce6 (origin/main) ЛР11: Сравнение качества моделей
    0e9830f ЛР11: анализ важности признаков
    3c35f24 ЛР11: случайный лес и OOB-оценка
    a2e992e ЛР11: интерпретация правил дерева
    14bf144 ЛР11: подбор оптимальной глубины дерева
    d824b7e ЛР11: решающее дерево и анализ переобучения
    f1d1c44 ЛР11: подготовка данных и базовая линейная регрессия
    610e366 ЛР11: структура проекта и данные
    304d1ef ЛР11: Начало и Теория
(.venv) PS C:\Users\User\Projects\pad-lab11> git push -u origin main
```

### 5.12. Шаг 12. Сводная таблица и прогноз 
#### Сводная таблица результатов
| Модель | R² CV | R² Test | MAE, ₸ | seconds |
|---|---:|---:|---:|---:|
| **Boosting** | **0.880** | **0.892** | **28 129** | **0.8** |
| Forest | 0.864 | 0.860 | 34 042 | 1.2 |
| Linear | 0.846 | 0.815 | 38 921 | 0.1 |
| Tree | 0.768 | 0.680 | 50 840 | 0.0 |
#### Прогноз стоимости аренды новой квартиры

двухкомнатная, 60 м², 7-й этаж 16-этажного дома 2018 года, Есиль, с мебелью.  
**Прогнозируемая стоимость аренды: 405 000 тенге в месяц.**

