import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
from collections import defaultdict
import pickle

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.arima import AutoARIMA
from sktime.forecasting.compose import TransformedTargetForecaster, make_reduction
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sktime.forecasting.model_selection import ExpandingWindowSplitter
from sktime.forecasting.base import ForecastingHorizon
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

try:
    from sktime.utils.plotting import plot_windows

    HAS_PLOT_WINDOWS = True
except ImportError:
    HAS_PLOT_WINDOWS = False

# --- Конфигурация моделей ---
MODEL_REGISTRY = {
    "Наивный прогноз (Naive)": {
        "class": NaiveForecaster,
        "params": ["strategy", "window_length"],
        "help": "Прогнозирует значения на основе последних наблюдений.",
    },
    "Авто-ARIMA (AutoARIMA)": {
        "class": AutoARIMA,
        "params": [],
        "help": "Автоматически подбирает оптимальные параметры. Поддерживает учет экзогенных факторов."
    },
    "AutoARIMA с масштабированием (Scaler + AutoARIMA)": {
        "class": TransformedTargetForecaster,
        "params": ["use_scaler"],
        "help": "Пайплайн прогнозирования, который масштабирует целевую переменную с помощью StandardScaler перед передачей в AutoARIMA."
    },
    "Лассо-регрессия": {
        "class": None,  # Строится динамически через make_reduction в build_forecaster
        "params": ["alpha"],
        "help": "Преобразует задачу временного ряда в классическую регрессию. Lasso-регрессию (L1-регуляризация) с рекурсивной стратегией прогнозирования шаг за шагом."
    },
    "Градиентный бустинг": {
        "class": None,  # Строится динамически через make_reduction в build_forecaster
        "params": ["n_estimators", "learning_rate"],
        "help": "Преобразует задачу временного ряда в задачу регрессии. Использует StandardScaler и ансамбль деревьев GradientBoostingRegressor с рекурсивной стратегией прогнозирования шаг за шагом."
    }
}


# --- Конфигурация частот (module-level) ---
FREQ_OPTIONS: dict[str, dict] = {
    "Ежегодная": {
        "sktime_freq": "Y",
        # astype(str) обязателен: pd.to_datetime(2020) ≠ pd.to_datetime("2020")
        "converter": lambda col: pd.to_datetime(
            col.astype(str).str.strip(), format="%Y", errors="coerce"
        ).dt.to_period("Y"),
        "hint": "Ожидаемый формат: целое число или строка — '2020', '2021'…",
    },
    "Ежемесячная": {
        "sktime_freq": "M",
        # pandas сам определит формат: '2020-01', '01.2020', '01/01/2020'
        "converter": lambda col: pd.to_datetime(
            col.astype(str).str.strip(), errors="coerce"
        ).dt.to_period("M"),
        "hint": "Ожидаемый формат: '2020-01', '01.01.2020', 'Jan 2020'…",
    },
    "Ежедневная": {
        "sktime_freq": "D",
        "converter": lambda col: pd.to_datetime(
            col.astype(str).str.strip(), errors="coerce"
        ).dt.to_period("D"),
        "hint": "Ожидаемый формат: '2020-01-15', '15.01.2020', '01/15/2020'…",
    },
}

# Инициализация хранилища обученных моделей
if "trained_models" not in st.session_state:
    st.session_state["trained_models"] = {}
if "baseline_model" not in st.session_state:
    st.session_state["baseline_model"] = "Не выбрана"


# CSS для изменения внешнего вида multiselect
st.markdown(
    """
<style>
    /* Изменение цвета кнопок (pill tags) на более спокойный (например, серый) */
    div[data-baseweb="select"] span[data-baseweb="tag"] {
        background-color: #e0e0e0 !important;
        color: #333333 !important;
    }
    
    /* Убираем стандартную обводку при фокусе, если нужно */
    div[data-baseweb="select"] div[role="combobox"] {
        border-color: #cccccc !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


# Настройка страницы
st.set_page_config(page_title="Построение прогнозов", layout="wide")


def load_data(uploaded_file):
    """Функция для загрузки данных из CSV или Excel."""
    try:
        extension = Path(uploaded_file.name).suffix
        if extension == ".csv":
            df = pd.read_csv(uploaded_file)
        elif extension == ".xlsx":
            df = pd.read_excel(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Ошибка при загрузке файла: {e}")
        return None


def preprocess_data():
    """
    Проверка и интерактивная обработка пропусков в значениях.

    Returns:
        True — если данные чисты и можно идти дальше.
        False — если обнаружены пропуски (блокирует дальнейшие шаги).
    """
    # Получаем текущий датафрейм из сессии
    df = st.session_state.get("df_processed")
    if df is None or df.empty:
        return False

    try:
        # Если пропуски есть — показываем интерфейс очистки
        if df.isnull().values.any():
            rows_with_nan = df.isna().any(axis=1).sum()
            cols_with_nan = df.isna().any(axis=0).sum()

            st.warning(
                f"В исходных данных найдено {rows_with_nan} строк и {cols_with_nan} столбцов с пропусками."
            )

            # Статистика пропусков по колонкам
            missing_stats = pd.DataFrame({"Пропусков": df.isna().sum()})
            missing_stats = missing_stats[missing_stats["Пропусков"] > 0]

            st.write("### Таблица пропущенных значений")
            st.dataframe(missing_stats, use_container_width=True, width="stretch")

            # Форма для выбора действия
            with st.form("missing_values_form"):
                action = st.radio(
                    "Что сделать с пропусками?", ["Удалить строки", "Удалить столбцы"]
                )
                submitted = st.form_submit_button("Применить")

                if submitted:
                    if action == "Удалить строки":
                        df_cleaned = df.dropna()
                    elif action == "Удалить столбцы":
                        df_cleaned = df.dropna(axis=1)

                    # Сохраняем очищенные данные в состояние сессии
                    st.session_state["df_processed"] = df_cleaned
                    st.toast("Пропуски успешно удалены!")
                    # Перезапускаем приложение, чтобы скрыть форму и предупреждение
                    st.rerun()
            # Возвращаем False, чтобы в main() сработал st.stop()
            return False
        else:
            if not df.empty:
                st.success("Пропуски в данных не обнаружены.")
            return True
    except Exception as e:
        st.error(f"Ошибка при обработке файла: {e}")
        st.stop()


def select_target(df: pd.DataFrame):
    """Выбор целевой переменной в боковой панели."""
    # Фильтруем колонки, оставляя только числовые (int, float)
    st.dataframe(
        pd.DataFrame({"Столбец": df.columns, "Тип данных": [str(t) for t in df.dtypes]})
    )
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Если числовых колонок нет вообще — блокируем работу
    if not numeric_cols:
        st.sidebar.error("В датасете нет числовых столбцов!")
        st.error(
            "Критическая ошибка: Загруженный файл не содержит числовых колонок, "
            "которые можно было бы выбрать в качестве целевой переменной (таргета). "
            "Пожалуйста, загрузите другой файл."
        )
        return None
    # Безопасный выбор значения по умолчанию
    # Если таргет еще не выбран, или старый таргет был удален при очистке колонок
    if (
        "target" not in st.session_state
        or st.session_state["target"] not in numeric_cols
    ):
        st.session_state["target"] = numeric_cols[0]

    target = st.sidebar.selectbox(
        label="Выберите целевую переменную",
        options=numeric_cols,
        key="target",
        help="Для прогнозирования целевая переменная обязательно должна быть числовой.",
    )
    return target


def setup_time_index(df: pd.DataFrame) -> pd.DataFrame | None:
    """
    Интерактивная настройка временного индекса датафрейма.

    Позволяет пользователю выбрать столбец с временной меткой и периодичность.
    ККонвертирует выбранный столбец в pd.PeriodIndex для совместимости со sktime.
    Автоматически восстанавливает и интерполирует пропущенные временные шаги.

    Args:
        df: Текущий датафрейм из st.session_state.

    Returns:
        Датафрейм с установленным PeriodIndex, если индекс уже задан.
        None — если пользователь ещё не подтвердил выбор.
    """
    st.write("### Настройка временного индекса")

    # Если индекс уже установлен — показываем сводку и пропускаем UI
    if isinstance(df.index, pd.PeriodIndex):
        freq_label = st.session_state.get("time_freq_label", df.index.freqstr)
        st.success(
            f"Индекс установлен. Периодичность: **{freq_label}** | "
            f"Диапазон: `{df.index.min()}` → `{df.index.max()}`"
        )
        return df

    # Исключаем таргет из кандидатов на роль индекса
    target = st.session_state.get("target")
    candidate_cols = []
    for col in df.columns:
        if col == target or pd.api.types.is_float_dtype(df[col]):
            continue
        candidate_cols.append(col)

    if not candidate_cols:
        st.error("Нет доступных столбцов для временного индекса.")
        return None

    col1, col2 = st.columns(2)
    with col1:
        time_col = st.selectbox(
            "Столбец с временной меткой",
            options=candidate_cols,
            key="time_col_select",
            help="Столбец с датой или годом наблюдения. Выбранный target не отображается.",
        )
    with col2:
        freq_label = st.selectbox(
            "Периодичность данных",
            options=list(FREQ_OPTIONS.keys()),
            key="freq_label_select",
        )

    config = FREQ_OPTIONS[freq_label]
    st.caption(f"{config['hint']}")

    with st.expander("Предпросмотр выбранного столбца"):
        st.dataframe(df[[time_col]].head(10), use_container_width=True, width="stretch")

    if st.button("Применить индекс", type="secondary"):
        try:
            df_copy = df.copy()
            period_index = config["converter"](df_copy[time_col])

            # 1. Проверка на ошибки парсинга (NaT - Not a Time)
            if period_index.isna().any():
                st.error(
                    f"Не удалось распознать некоторые даты в столбце '{time_col}' "
                    f"при выбранной периодичности '{freq_label}'."
                )
                st.info(f"Подсказка: {config['hint']}")
                return None

            # 2. Проверка на уникальность (защита от схлопывания в 1970-01)
            # Если исходный столбец имел уникальные значения, а после конвертации появились дубликаты
            if df_copy[time_col].nunique() > 1 and period_index.nunique() == 1:
                st.error(
                    f"Ошибка конвертации: Все значения времени схлопнулись в одну точку `{period_index[0]}`! "
                )
                st.warning(
                    f"Вы попытались применить периодичность '{freq_label}' к несовместимому столбцу '{time_col}'. "
                    "Убедитесь, что формат данных соответствует выбранному типу."
                )
                return None

            if period_index.duplicated().any():
                st.error(
                    "Временной индекс содержит повторяющиеся периоды (дубликаты). Индекс должен быть уникальным!"
                )
                return None

            # 3. Проверка на монотонность (хронологический порядок)
            if not period_index.is_monotonic_increasing:
                st.warning(
                    "Внимание: Даты в файле расположены не по порядку. Принудительно сортируем по времени."
                )
                df_copy.index = period_index
                df_copy = df_copy.sort_index()
            else:
                df_copy.index = period_index

            # Удаляем старый текстовый столбец времени, так как он теперь в индексе
            df_copy = df_copy.drop(columns=[time_col])

            # 4. Проверка на непрерывность диапазона (обнаружение пропущенных лет/периодов)
            full_period_range = pd.period_range(
                start=period_index.min(),
                end=period_index.max(),
                freq=config["sktime_freq"],
            )
            print(f"len full_period_range = {len(full_period_range)}")
            print(f"len(period_index) = {len(period_index)}")
            if len(period_index) < len(full_period_range):
                # Вместо добавления новых строк и интерполяции, сдвигаем весь индекс назад,
                # чтобы сделать его непрерывным без изменения самих данных
                continuous_index = pd.period_range(
                    start=period_index.min(),
                    periods=len(period_index),
                    freq=config["sktime_freq"],
                )
                st.warning(
                    f"Обнаружены пропуски во временных периодах (из-за удаленных строк). "
                    f"Для предотвращения появления неопределенностей (NaN) временной индекс был непрерывно сдвинут. "
                    f"Новый диапазон: `{continuous_index.min()}` → `{continuous_index.max()}`. "
                    f"Данные за последующие периоды последовательно заполнили пропуски."
                )
                df_copy.index = continuous_index

            st.session_state["df_processed"] = df_copy
            st.session_state["time_freq"] = config["sktime_freq"]
            st.session_state["time_freq_label"] = freq_label
            st.toast(f"Индекс установлен: {freq_label}", icon="✅")

            print(
                f'st.session_state["df_processed"] index = {st.session_state["df_processed"].index}'
            )
            print(f'st.session_state["time_freq"] = {st.session_state["time_freq"]}')
            print(f"freq_label = {freq_label}")
            st.rerun()

        except Exception as e:
            st.error(f"Ошибка конвертации: {e}")
            st.info(
                "Проверьте, что столбец содержит корректные временные метки "
                "в ожидаемом формате."
            )

    return None


def select_exogenous_features(df: pd.DataFrame) -> list[str]:
    """
    Интерактивный выбор экзогенных переменных (факторов X).
    Исключает целевую переменную из списка доступных опций.
    """
    st.write("### Выбор экзогенных переменных (факторов X)")

    target = st.session_state.get("target")
    # Доступные для выбора колонки: все числовые, кроме целевой (таргета)
    available_cols = [col for col in df.columns if col != target]

    if not available_cols:
        st.info(
            "В датасете нет других столбцов для использования в качестве внешних факторов. "
            "Будут построены одномерные модели (только на основе лагов целевой переменной)."
        )
        st.session_state["exogenous_cols"] = []
        return []

    # Инициализируем значение в session_state (по умолчанию выбираем все доступные колонки)
    if "exogenous_cols" not in st.session_state:
        st.session_state["exogenous_cols"] = available_cols

    # Синхронизируем состояние на случай, если состав колонок изменился при очистке
    st.session_state["exogenous_cols"] = [
        col for col in st.session_state["exogenous_cols"] if col in available_cols
    ]

    # Виджет мультивыбора факторов
    exog_cols = st.multiselect(
        label="Выберите внешние факторы (X) для включения в модели прогнозирования",
        options=available_cols,
        default=st.session_state["exogenous_cols"],
        key="exog_multiselect",
        help="Эти значения будут подаваться моделям как объясняющие переменные.",
    )
    st.session_state["exogenous_cols"] = exog_cols

    # Выводим контекстное предупреждение/успех
    if not exog_cols:
        st.warning(
            "Вы не выбрали ни одного внешнего фактора. "
            "Все модели будут обучаться исключительно на авторегрессионной инерции (лагах целевой переменной)."
        )
    else:
        st.success(
            f"Выбрано внешних факторов: **{len(exog_cols)}** ({', '.join(exog_cols)})"
        )
    return exog_cols


def plot_target_data(df: pd.DataFrame, target_col: str):
    """Строит интерактивный график целевой переменной."""
    st.write(f"### График ряда: {target_col}")

    # Конвертируем PeriodIndex в строки для корректного отображения в Plotly
    df_plot = df.copy()
    df_plot.index = df_plot.index.astype(str)

    fig = px.line(df_plot, y=target_col, markers=True, template="plotly_white")
    fig.update_layout(xaxis_title="Период", yaxis_title=target_col)
    st.plotly_chart(fig, use_container_width=True)


def check_exogenous_support(model_instance) -> bool:
    """
    Безопасная и кросс-версионная проверка поддержки экзогенных данных (X).
    """
    # 1. Проверяем современный тег 'capability:exogenous' (sktime >= 0.29 / 0.39)
    try:
        val = model_instance.get_tag("capability:exogenous")
        if val is not None:
            return bool(val)
    except Exception:
        pass

    # 2. Проверяем старый тег 'ignores-exogenous-X'
    try:
        val = model_instance.get_tag("ignores-exogenous-X")
        if val is not None:
            # Если ignores-exogenous-X == True, значит модель игнорирует X (не поддерживает его)
            return not bool(val)
    except Exception:
        pass

    # 3. Эвристический фолбек на основе названия класса (если теги не найдены)
    class_name = type(model_instance).__name__
    if "Naive" in class_name:
        return False
    
    # Большинство сложных ML-моделей (например, AutoARIMA, RandomForestForecaster) по умолчанию поддерживают X
    return True


def build_forecaster(model_name: str, params: dict):
    """
    Вспомогательная функция для построения объекта forecaster в зависимости от выбранной модели и её параметров.
    """
    if model_name == "Наивный прогноз (Naive)":
        return NaiveForecaster(strategy=params.get("strategy", "last"), window_length=params.get("window_length", 1))
        
    elif model_name == "Авто-ARIMA (AutoARIMA)":
        return AutoARIMA(sp=params.get("sp", 1),
        with_intercept=True, 
        )
        
    elif model_name == "AutoARIMA с масштабированием (Scaler + AutoARIMA)":
        # Настройка базовой AutoARIMA под капотом (без сезонности и с критерием BIC по вашему описанию)
        base_arima = AutoARIMA(
            sp=1, 
            suppress_warnings=False, 
            with_intercept=True, 
            information_criterion='bic'
        )
        
        if params.get("use_scaler", True):
            # В sktime для работы с sklearn-трансформерами двумерных таблиц используется адаптер TabularToSeriesAdaptor
            scaler_transformer = TabularToSeriesAdaptor(StandardScaler())
            return TransformedTargetForecaster([
                ("scaler", scaler_transformer),
                ("forecast", base_arima)
            ])
        else:
            # Если пользователь решил не использовать Scaler, мы возвращаем пайплайн только с ARIMA
            return TransformedTargetForecaster([
                ("forecast", base_arima)
            ])
    elif model_name == "Лассо-регрессия":
        # Сборка пайплайна: нормализация признаков + Lasso
        lasso_pipeline = make_pipeline(
            StandardScaler(),
            Lasso(alpha=params.get("alpha", 1.0))
        )
        # Обертка в рекурсивную редукцию с лагом в 1 шаг
        return make_reduction(
            lasso_pipeline,
            window_length=1,
            strategy="recursive"
        )
    elif model_name == "Градиентный бустинг":
        gb_pipeline = make_pipeline(
            StandardScaler(),
            GradientBoostingRegressor(
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                random_state=42
            )
        )
        return make_reduction(
            gb_pipeline,
            window_length=1,
            strategy="recursive"
        )
    return None


def select_and_train_model(y: pd.Series, exog_vars: list):
    st.write("### Обучение и кросс-валидация")

    model_name = st.selectbox("Выберите алгоритм", options=list(MODEL_REGISTRY.keys()))
    st.info(MODEL_REGISTRY[model_name]["help"])

    # Настройка параметров (динамическая)
    params = {}

    if model_name == "Наивный прогноз (Naive)":
        # Защитная валидация: размер окна не может превышать размер обучающей выборки
        max_window = len(y)

        strategy_map = {"Последним значением": "last", "Средним значением": "mean"}
        selected = st.selectbox(
            "Стратегия", strategy_map.keys(), key="naive_strategy_select"
        )
        params["strategy"] = strategy_map[selected]
        params["window_length"] = st.number_input(
            "Длина окна (window_length)",
            min_value=1,
            max_value=max_window,
            value=min(1, max_window),
            key="naive_window_input",
            help=f"Для выбранного набора данных длина окна не может превышать {max_window}.",
        )
    elif model_name == "Авто-ARIMA (AutoARIMA)":
        # У AutoARIMA параметры будут определяться автоматически
        st.write("Параметры подбираются автоматически.")
        # Передаем sp (seasonal period) в зависимости от частоты данных, если доступно в session_state
        freq = st.session_state.get("time_freq", "Y")
        if freq == "M":
            params["sp"] = 12  # Годовая сезонность для ежемесячных данных
        elif freq == "D":
            params["sp"] = 7   # Недельная сезонность для ежедневных данных
        else:
            params["sp"] = 1   # Нет сезонности для ежегодных данных
    elif model_name == "AutoARIMA с масштабированием (Scaler + AutoARIMA)":
        # Единственная настройка для пользователя: использовать масштабирование или нет
        params["use_scaler"] = st.checkbox(
            "Использовать StandardScaler перед подачей в AutoARIMA", 
            value=True, 
            key="use_scaler_checkbox",
            help="Если включено, данные будут стандартизированы."
        )
    elif model_name == "Лассо-регрессия":
        params["alpha"] = st.number_input(
            "Параметр регуляризации альфа (alpha)",
            min_value=0.001,
            max_value=10.0,
            value=1.0,
            step=0.01,
            format="%.4f",
            key="lasso_alpha_input",
            help="Коэффициент регуляризации L1. Большие значения делают модель более жесткой (зануляя коэффициенты), малые — приближают к классической линейной регрессии."
        )
    elif model_name == "Градиентный бустинг":
        params["n_estimators"] = st.number_input(
            "Количество деревьев (n_estimators)",
            min_value=5,
            max_value=1000,
            value=100,
            step=10,
            key="gb_n_estimators",
            help="Количество последовательных деревьев в ансамбле бустинга."
        )
        params["learning_rate"] = st.number_input(
            "Скорость обучения (learning_rate)",
            min_value=0.001,
            max_value=1.0,
            value=0.1,
            step=0.01,
            format="%.3f",
            key="gb_learning_rate",
            help="Вклад каждого отдельного дерева в итоговый ансамбль."
        )
            
    # 2. Настройки кросс-валидации
    st.write("#### Настройки кросс-валидации")
    max_test_size = max(1, len(y) // 3)

    cv_col1, cv_col2 = st.columns(2)
    with cv_col1:
        n_splits = st.number_input(
            "Количество разбиений (n_splits)",
            min_value=1,
            max_value=20,
            value=3,
            key="cv_splits",
        )
    with cv_col2:
        test_size = st.number_input(
            "Размер тестовой выборки (test_size)",
            min_value=1,
            max_value=max_test_size,
            value=min(1, max_test_size),
            key="cv_test_size",
        )
    # Валидация размеров CV
    initial_window = len(y) - (n_splits * test_size)
    if initial_window <= 0:
        st.error(
            f"Ошибка кросс-валидации: Для {len(y)} наблюдений начальное окно тренировки (initial_window) становится <= 0. Уменьшите n_splits или test_size."
        )
        return  # Блокируем дальнейшую отрисовку
    # Создание сплиттера
    cv = ExpandingWindowSplitter(
        initial_window=initial_window,
        step_length=test_size,
        fh=np.arange(1, test_size + 1),
    )

    # Опционально: отрисовка схемы CV
    if HAS_PLOT_WINDOWS:
        with st.expander("Посмотреть схему разбиений кросс-валидации"):
            try:
                fig, ax = plot_windows(cv, y)
                st.pyplot(fig, use_container_width=True)
            except Exception as e:
                st.caption(f"Не удалось отрисовать график разбиения: {e}")

    # 3. Запуск обучения
    if st.button("Начать кросс-валидацию и обучить", key="train_model_btn"):
        # Обертка в блок исключений для стабильности приложения
        # st.spinner блокирует UI и показывает статус загрузки
        with st.spinner(
            "Процесс кросс-валидации запущен. Пожалуйста, подождите...", show_time=True
        ):
            try:
                cv_results = defaultdict(list)
                fold_predictions = (
                    []
                )  # Список для хранения предсказаний по каждому фолду
                

                progress = st.progress(0)
                n_folds = cv.get_n_splits(y)
                status_text = st.empty()

                # Инициализируем временную модель для проверки её возможностей
                temp_model = build_forecaster(model_name, params)
                # Если модель игнорирует экзогенные переменные, мы принудительно отключаем использование X
                supports_exog = check_exogenous_support(temp_model)
                use_X = len(exog_vars) > 0 and supports_exog

                if len(exog_vars) > 0 and not supports_exog:
                    st.warning(f"Выбранные экзогенные факторы проигнорированы, так как модель '{model_name}' не поддерживает их использование.")

                # Цикл по фолдам (folds)
                for fold, (train_indx, test_indx) in enumerate(cv.split(y)):
                    status_text.text(f"Обработка фолда {fold + 1} из {n_splits}...")
                    y_tr, y_ts = y.iloc[train_indx], y.iloc[test_indx]
                    if use_X:
                        X_tr = st.session_state["df_processed"][exog_vars].iloc[
                            train_indx
                        ]
                        X_ts = st.session_state["df_processed"][exog_vars].iloc[
                            test_indx
                        ]
                    else:
                        X_tr, X_ts = None, None
                    fh = ForecastingHorizon(y_ts.index, is_relative=False)

                    # Создаем новую модель на каждом шаге для чистоты эксперимента
                    model = build_forecaster(model_name, params)
                    if use_X:
                        model.fit(y=y_tr, X=X_tr)
                        y_pred = model.predict(fh=fh, X=X_ts)
                    else:
                        model.fit(y=y_tr)
                        y_pred = model.predict(fh=fh)

                    # Сохраняем предсказания фолда для последующей склейки
                    fold_predictions.append(y_pred)

                    # Сохранение метрик текущего фолда
                    cv_results["MAE"].append(mean_absolute_error(y_ts, y_pred))
                    cv_results["MAPE"].append(
                        mean_absolute_percentage_error(y_ts, y_pred)
                    )
                    cv_results["MSE"].append(mean_squared_error(y_ts, y_pred))
                    progress.progress((fold + 1) / n_folds)

                # Убираем статус обработки
                status_text.empty()
                progress.empty()

                # Склеиваем предсказания всех фолдов в один временной ряд
                all_cv_preds = pd.concat(fold_predictions).sort_index()

                # Подсчет среднего и стандартного отклонения по всем фолдам
                metrics_summary = {
                    "MAE": f"{np.mean(cv_results['MAE']):.3f} ± {np.std(cv_results['MAE']):.3f}",
                    "MAPE": f"{np.mean(cv_results['MAPE']):.3f} ± {np.std(cv_results['MAPE']):.3f}",
                    "MSE": f"{np.mean(cv_results['MSE']):.3f} ± {np.std(cv_results['MSE']):.3f}",
                }

                # ФИНАЛЬНОЕ ОБУЧЕНИЕ (На всем датасете для будущих прогнозов)
                final_model = build_forecaster(model_name, params)
                if use_X:
                    final_model.fit(y, X=st.session_state["df_processed"][exog_vars])
                else:
                    final_model.fit(y)

                # Запись в реестр
                st.session_state["trained_models"][model_name] = {
                    "target": y.name,
                    "params": params,
                    "metrics": metrics_summary,
                    "model_object": final_model,
                    "cv_predictions": all_cv_preds,
                    "uses_exog": use_X
                }
                st.session_state["training_success_message"] = (
                    f"Модель '{model_name}' успешно обучена"
                )
                st.rerun()
            except Exception as e:
                st.error(
                    f"Ошибка в процессе обучения библиотеки `sktime`:\n"
                    f"Убедитесь, что параметры модели и типы выбранных данных корректны.\n"
                    f"Детали ошибки: `{e}`"
                )


def show_trained_models():
    """Отображение реестра всех обученных моделей в сессии."""
    if st.session_state.get("trained_models"):
        st.sidebar.write("### Список обученных моделей")

        trained_list = list(st.session_state["trained_models"].keys())
        # Защита от зависания удаленной базовой модели в памяти
        if (
            st.session_state["baseline_model"] != "Не выбрана"
            and st.session_state["baseline_model"] not in trained_list
        ):
            st.session_state["baseline_model"] = "Не выбрана"

        # Интерактивный выбор базовой модели
        options = ["Не выбрана"] + trained_list
        default_idx = (
            options.index(st.session_state["baseline_model"])
            if st.session_state["baseline_model"] in options
            else 0
        )

        selected_baseline = st.sidebar.selectbox(
            "Выберите базовую модель (Baseline)",
            options=options,
            index=default_idx,
            key="baseline_select_widget",
            help="Эта модель будет отмечена как базовая для последующего сравнения прогнозов и качества на графиках.",
        )
        st.session_state["baseline_model"] = selected_baseline

        records = []
        for name, info in st.session_state["trained_models"].items():
            is_baseline = "Да" if name == st.session_state["baseline_model"] else "Нет"
            records.append(
                {
                    "Алгоритм": name,
                    "Базовая": is_baseline,
                    "Таргет": info["target"],
                    "MAE": info["metrics"]["MAE"],
                    "MAPE": info["metrics"]["MAPE"],
                    "MSE": info["metrics"]["MSE"],
                    "Параметры": str(info["params"]),
                    "Использует X": "Да" if info["uses_exog"] else "Нет"
                }
            )

        st.sidebar.dataframe(
            pd.DataFrame(records), use_container_width=True, hide_index=True
        )

        if st.sidebar.button("Очистить реестр", key="reset_models_btn"):
            st.session_state["trained_models"] = {}
            st.toast("Реестр моделей очищен")
            st.rerun()
        
        # --- БЛОК ЭКСПОРТА (СОХРАНЕНИЯ) МОДЕЛЕЙ ---
        st.sidebar.write("---")
        st.sidebar.write("### Экспорт моделей")
        
        model_to_save = st.sidebar.selectbox(
            "Выберите модель для скачивания:",
            options=trained_list,
            key="save_model_select"
        )

        if model_to_save:
            model_obj = st.session_state["trained_models"][model_to_save]["model_object"]
            
            try:
                # Сериализуем объект модели в байтовый поток
                model_bytes = pickle.dumps(model_obj)
                
                # Создаем безопасное имя файла (убираем пробелы и спецсимволы)
                safe_name = model_to_save.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
                file_name = f"{safe_name}.pkl"
                
                st.sidebar.download_button(
                    label=f"Скачать файл модели",
                    data=model_bytes,
                    file_name=file_name,
                    mime="application/octet-stream",
                    help="Скачать обученную модель."
                )
            except Exception as e:
                st.sidebar.error(f"Ошибка при подготовке файла: {e}")


def plot_target_and_cv_predictions(y_actual: pd.Series):
    """
    Строит график исходного временного ряда и накладывает на него точки,
    которые были предсказаны в ходе кросс-валидации для выбранной модели.
    """
    if not st.session_state.get("trained_models"):
        return

    st.write("### Качество моделей на кросс-валидации")
    trained_list = list(st.session_state["trained_models"].keys())

    # Элемент управления для выбора модели для визуализации
    visualize_model = st.selectbox(
        "Выберите обученную модель для визуализации предсказаний на кросс-валидации:",
        options=trained_list,
        key="visualize_model_select",
    )
    model_info = st.session_state["trained_models"][visualize_model]
    cv_preds = model_info.get("cv_predictions")

    if cv_preds is not None:
        # Готовим датафрейм для построения
        df_plot = pd.DataFrame(
            {
                "Фактические значения": y_actual,
            }
        )
        # Объединяем с предсказаниями CV
        df_plot = df_plot.join(cv_preds.rename("Прогнозы"))
        # Превращаем PeriodIndex в строки для корректной работы Plotly
        df_plot.index = df_plot.index.astype(str)
        # Строим интерактивную визуализацию
        fig = px.line(
            df_plot,
            y=["Фактические значения", "Прогнозы"],
            markers=True,
            template="plotly_white",
            color_discrete_map={
                "Фактические значения": "#2b5c8f",  # Спокойный синий
                "Прогнозы": "#ef8a62",  # Оранжевый контрастный для точек CV
            },
        )
        fig.update_layout(
            xaxis_title="Временной период",
            yaxis_title=y_actual.name,
            legend_title="Легенда",
            hovermode="x unified",
        )
        # Настройка отображения точек предсказаний
        fig.update_traces(marker=dict(size=6), selector=dict(name="Прогноз"))

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Выбранная модель не содержит сохраненных прогнозов кросс-валидации.")


def forecast_future(y_actual: pd.Series, exog_vars: list):
    """Модуль прогнозирования будущих значений на основе обученных моделей."""
    if not st.session_state.get("trained_models"):
        return

    st.write("---")
    st.write("### Прогнозирование будущих значений")

    # Определяем параметры горизонта в зависимости от частоты
    freq_label = st.session_state.get("time_freq_label", "Ежегодная")
    if "год" in freq_label:
        max_h, def_h = 10, 3
    elif "месяц" in freq_label:
        max_h, def_h = 24, 5
    else:  # дни
        max_h, def_h = 1095, 7

    trained_list = list(st.session_state["trained_models"].keys())

    col1, col2 = st.columns(2)
    with col1:
        selected_model_name = st.selectbox(
            "Выберите модель для прогноза:",
            options=trained_list,
            key="forecast_model_select",
        )
    with col2:
        horizon = st.number_input(
            "Горизонт (вперед)", min_value=1, max_value=max_h, value=def_h
        )

    if st.button("Сгенерировать прогноз"):
        try:
            # Создаем горизонт: массив [1, 2, ..., horizon]
            fh = ForecastingHorizon(np.arange(1, horizon + 1), is_relative=True)

            main_model_info = st.session_state["trained_models"][selected_model_name]
            baseline_name = st.session_state.get("baseline_model")

            # Проверяем, нужна ли экзогенная переменная хотя бы одной из активных моделей прогнозирования
            uses_exog_main = main_model_info.get("uses_exog", False)
            uses_exog_baseline = False

            if baseline_name != "Не выбрана" and baseline_name in st.session_state["trained_models"]:
                uses_exog_baseline = st.session_state["trained_models"][baseline_name].get("uses_exog", False)
            any_uses_exog = (uses_exog_main or uses_exog_baseline) and len(exog_vars) > 0

            # Подготовка экзогенных переменных для будущего (если они используются)
            X_future = None
            if any_uses_exog:
                # Присваиваем будущему X правильный PeriodIndex
                freq = st.session_state["time_freq"]
                future_index = pd.period_range(
                    start=y_actual.index[-1] + 1, 
                    periods=horizon, 
                    freq=freq
                )
                # --- УМНЫЙ СТОХАСТИЧЕСКИЙ МНОГОФАКТОРНЫЙ ПРОГНОЗ ЭКЗОГЕННЫХ ПЕРЕМЕННЫХ ---
                with st.spinner("Генерируется прогноз экзогенных переменных..."):
                    X_future = forecast_exogenous_variables(
                        df=st.session_state["df_processed"],
                        exog_vars=exog_vars,
                        horizon=horizon,
                        future_index=future_index
                    )
                st.success("Сгенерирован многофакторный прогноз экзогенных факторов.")

            # Прогноз основной модели
            y_pred_future = (
                main_model_info["model_object"].predict(fh=fh, X=X_future) 
                if uses_exog_main else main_model_info["model_object"].predict(fh=fh)
            )


            # Прогноз базовой модели (если выбрана)
            y_pred_baseline = None
            if baseline_name != "Не выбрана" and baseline_name != selected_model_name:
                baseline_info = st.session_state["trained_models"][baseline_name]
                y_pred_baseline = (
                    baseline_info["model_object"].predict(fh=fh, X=X_future)
                    if uses_exog_baseline else baseline_info["model_object"].predict(fh=fh)
                )
            

            # --- Построение графика ---
            st.write("#### График прогноза")

            # Собираем данные для Plotly
            df_plot = pd.DataFrame({"Исторические данные": y_actual})
            df_plot = df_plot.join(
                y_pred_future.rename(f"Прогноз: {selected_model_name}"), how="outer"
            )

            y_cols = ["Исторические данные", f"Прогноз: {selected_model_name}"]
            color_map = {
                "Исторические данные": "#2b5c8f",  # Синий
                f"Прогноз: {selected_model_name}": "#2ca02c",  # Зеленый
            }

            if y_pred_baseline is not None:
                df_plot = df_plot.join(
                    y_pred_baseline.rename(f"Baseline: {baseline_name}"), how="outer"
                )
                y_cols.append(f"Baseline: {baseline_name}")
                color_map[f"Baseline: {baseline_name}"] = "#d62728"  # Красный

            df_plot.index = df_plot.index.astype(str)

            fig = px.line(
                df_plot,
                y=y_cols,
                markers=True,
                template="plotly_white",
                color_discrete_map=color_map,
            )

            fig.update_layout(
                xaxis_title="Временной период",
                yaxis_title=y_actual.name,
                legend_title="Легенда",
                hovermode="x unified",
            )

            # Делаем линии прогноза пунктирными для визуального отличия
            fig.update_traces(
                line=dict(dash="dash"),
                selector=dict(name=f"Прогноз: {selected_model_name}"),
            )
            if y_pred_baseline is not None:
                fig.update_traces(
                    line=dict(dash="dot"),
                    selector=dict(name=f"Baseline: {baseline_name}"),
                )

            st.plotly_chart(fig, use_container_width=True)

            # Таблица с будущими значениями
            with st.expander("Посмотреть предсказанные значения таблицей"):
                pred_df = pd.DataFrame(
                    {f"Прогноз ({selected_model_name})": y_pred_future}
                )
                if y_pred_baseline is not None:
                    pred_df[f"Baseline ({baseline_name})"] = y_pred_baseline
                pred_df.index = pred_df.index.astype(str)
                st.dataframe(pred_df, use_container_width=True)


            # Просмотр сгенерированных экзогенных данных
            if X_future is not None:
                with st.expander("Посмотреть смоделированные экзогенные факторы (X)"):
                    X_future_readable = X_future.copy()
                    X_future_readable.index = X_future_readable.index.astype(str)
                    st.dataframe(X_future_readable, use_container_width=True)

        except Exception as e:
            st.error(f"Ошибка при построении прогноза: {e}")


def forecast_exogenous_variables(df: pd.DataFrame, exog_vars: list[str], horizon: int, future_index: pd.PeriodIndex) -> pd.DataFrame:
    """
    Математический алгоритм прогнозирования экзогенных факторов на основе Хольта-Уинтерса
    с добавлением коррелированного шума из ковариационной матрицы остатков.
    """
    trends = {}
    residuals = pd.DataFrame(index=df.index)
    
    # 1. Оценка тренда Хольта-Уинтерса и вычисление исторических остатков для каждого фактора
    for col in exog_vars:
        y = df[col].astype(float)
        try:
            # Сбрасываем индекс в простой массив значений для стабильной работы statsmodels
            model = ExponentialSmoothing(y.values, trend="add", seasonal=None).fit()
            # Прогнозируем детерминистический тренд в будущее
            trends[col] = model.forecast(steps=horizon)
            # Вычисляем остатки (реальность минус модель)
            residuals[col] = y.values - model.fittedvalues
        except Exception:
            # Фолбек на линейный дрейф, если экспоненциальное сглаживание не сошлось
            x_vals = np.arange(len(y))
            slope, intercept = np.polyfit(x_vals, y.values, 1)
            trends[col] = slope * (np.arange(len(y), len(y) + horizon)) + intercept
            residuals[col] = y.values - (slope * x_vals + intercept)

    # 2. Расчет ковариационной матрицы остатков (выявление скрытых взаимосвязей)
    cov_matrix = residuals.cov().values
    means = np.zeros(len(exog_vars))
    
    # 3. Генерация многомерного скоррелированного случайного шума (без фиксации seed для уникальности при каждом запуске)
    # Используем check_valid='ignore' во избежание численных предупреждений о точности матриц
    multivariate_noise = np.random.multivariate_normal(means, cov_matrix, size=horizon, check_valid='ignore')
    
    # 4. Объединение чистого тренда и синтетического шума в единый прогнозный DataFrame
    synthetic_df = pd.DataFrame(index=future_index)
    for i, col in enumerate(exog_vars):
        synthetic_df[col] = trends[col] + multivariate_noise[:, i]
        
    return synthetic_df


def main():
    st.title("📊 Построение прогнозов временных рядов")

    # --- МОДУЛЬ 1: ЗАГРУЗКА ---
    st.sidebar.header("Загрузка данных")
    uploaded_file = st.sidebar.file_uploader(
        "Загрузите ваш CSV или XLSX файл", type=["csv", "xlsx"]
    )

    if uploaded_file is not None:
        # Проверяем, загружен ли новый файл (отличный от предыдущего)
        if (
            "current_file" not in st.session_state
            or st.session_state["current_file"] != uploaded_file.name
        ):
            # Загружаем "сырые" данные и инициализируем состояние
            raw_df = load_data(uploaded_file)
            if raw_df is not None:
                # Сбрасываем всё производное состояние при смене файла
                for key in ("time_freq", "time_freq_label", "target"):
                    st.session_state.pop(key, None)
                st.session_state["df_processed"] = raw_df
                st.session_state["current_file"] = uploaded_file.name
                st.toast("Файл успешно загружен", icon="✅")
                st.session_state["trained_models"] = (
                    {}
                )  # Сбрасываем модели при смене файла
                st.session_state["baseline_model"] = "Не выбрана"

        # Если данные в сессии существуют, работаем с ними
        if "df_processed" in st.session_state:
            df_current = st.session_state["df_processed"]

            # РЕАЛИЗАЦИЯ СКРЫВАЕМОГО ДАТАСЕТА
            with st.expander("Просмотр текущего датасета"):
                st.dataframe(df_current, use_container_width=True)

            # Запуск обработки пропусков
            if not preprocess_data():
                st.stop()

            df_current = st.session_state["df_processed"]
            if not df_current.empty:
                # Выбор целевой переменной на основе текущего состояния данных
                target_col = select_target(df_current)
                # Если таргет вернуть не удалось (нет числовых столбцов), останавливаем работу
                if target_col is None:
                    st.stop()
                st.info(
                    f"Выбранная целевая переменная: **{st.session_state["target"]}**"
                )

                # Шаг 3: настройка временного индекса
                df_indexed: pd.DataFrame | None = setup_time_index(df_current)
                if df_indexed is None:
                    st.stop()
                plot_target_data(df_indexed, st.session_state["target"])

                # Шаг 4: выбор экзогенных переменных (X)
                select_exogenous_features(df_indexed)

                if df_indexed is not None:
                    # Предположим, что экзогенные переменные уже хранятся в session_state["exogenous_cols"]
                    exog = st.session_state.get("exogenous_cols", [])

                    show_trained_models()
                    select_and_train_model(df_indexed[target_col], exog)

                    # Визуализация результатов кросс-валидации (если модели уже обучены)
                    plot_target_and_cv_predictions(df_indexed[target_col])
                    
                    forecast_future(df_indexed[target_col], exog)
                    

            else:
                st.error("Датасет пуст после удаления всех строк/столбцов.")

    else:
        # Полная и безопасная очистка состояния при удалении файла пользователем
        keys_to_clear = [
            "df_processed",
            "current_file",
            "target",
            "exogenous_cols",
            "trained_models",  # Добавлено для сброса реестра моделей
            "time_freq",  # Добавлено для сброса периодичности ряда
            "time_freq_label",  # Добавлено для сброса текстовой метки периодичности,
            "baseline_model",
        ]

        for key in keys_to_clear:
            if key in st.session_state:
                del st.session_state[key]

        st.info("Пожалуйста, загрузите CSV или XLSX файл для начала работы.")

    # --- МОДУЛЬ 2: СПРАВКА И ПОДСКАЗКИ ---
    if "current_file" not in st.session_state:
        with st.expander("Как подготовить файл?"):
            st.write("""
            Ваш файл должен содержать временную метку и макроэкономические факторы.
            - Убедитесь, что нет пустых ячеек (приложение поможет удалить их автоматически).
            - Целевая переменная должна быть численной.
            """)


if __name__ == "__main__":
    main()
