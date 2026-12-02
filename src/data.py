from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
GLASS_FILE = RAW_DIR / "glass.data"
NO2_FILE = RAW_DIR / "547_no2.tsv.gz"

GLASS_FEATURES = ["RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"]

GLASS_CLASS_NAMES = {
    1: "building_windows_float",
    2: "building_windows_non_float",
    3: "vehicle_windows_float",
    4: "vehicle_windows_non_float",
    5: "containers",
    6: "tableware",
    7: "headlamps",
}

NO2_FEATURES = [
    "cars_per_hour",
    "temperature_at_2m",
    "wind_speed",
    "temperature_diff_2m_25m",
    "wind_direction",
    "hour_of_day",
    "day",
]
NO2_TARGET = "target"


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл данных: {path}.\n"
            "Скачайте датасеты по инструкции из data/README.md."
        )
    return path


def load_glass() -> tuple[pd.DataFrame, pd.Series]:
    """Возвращает (X, y) для Glass Identification.
    """
    path = _require(GLASS_FILE)
    columns = ["id", *GLASS_FEATURES, "target"]
    df = pd.read_csv(path, header=None, names=columns)
    df = df.drop(columns=["id"])
    X = df[GLASS_FEATURES].astype(float)
    y = df["target"].astype(int)
    return X, y


def load_no2() -> tuple[pd.DataFrame, pd.Series]:
    """Возвращает (X, y) для 547_no2 (концентрация NO2, регрессия)."""
    path = _require(NO2_FILE)
    df = pd.read_csv(path, sep="\t")
    X = df[NO2_FEATURES].astype(float)
    y = df[NO2_TARGET].astype(float)
    return X, y


TEST_SIZE = 0.25
RANDOM_STATE = 42


def classification_split(test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Стратифицированное разбиение Glass на train/test в виде numpy-массивов."""
    X, y = load_glass()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.to_numpy(), y.to_numpy(),
        test_size=test_size, stratify=y.to_numpy(), random_state=random_state,
    )
    return X_tr, X_te, y_tr, y_te


def regression_split(test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """Разбиение 547_no2 на train/test в виде numpy-массивов."""
    X, y = load_no2()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X.to_numpy(), y.to_numpy(),
        test_size=test_size, random_state=random_state,
    )
    return X_tr, X_te, y_tr, y_te


def add_glass_features(X: np.ndarray) -> np.ndarray:
    """Доменно-обоснованные отношения оксидов для стекла.
    """
    X = np.asarray(X, dtype=float)
    idx = {name: i for i, name in enumerate(GLASS_FEATURES)}
    RI, Na, Mg, Al, Si, K, Ca, Ba, Fe = (
        X[:, idx[n]] for n in ["RI", "Na", "Mg", "Al", "Si", "K", "Ca", "Ba", "Fe"]
    )
    eps = 1e-9
    extra = np.column_stack([
        (Na + K) / (Si + eps),            # доля щелочей относительно кремнезёма
        (Ca + Mg) / (Si + eps),           # доля щелочноземельных относительно SiO2
        Al / (Na + K + eps),              # соотношение Al2O3 и щелочей
        RI / (Si + eps),                  # RI, нормированный на SiO2
        Mg / (Ca + eps),                  # MgO / CaO
        Ba + Fe,                          # сумма тяжёлых добавок
    ])
    return np.hstack([X, extra])


GLASS_FEATURE_NAMES_EXT = GLASS_FEATURES + [
    "alkali_to_si", "earth_to_si", "al_to_alkali", "ri_to_si", "mg_to_ca", "ba_fe_sum",
]


def add_no2_features(X: np.ndarray) -> np.ndarray:
    """Признаки для задачи прогноза концентрации NO2.
    """
    X = np.asarray(X, dtype=float)
    idx = {name: i for i, name in enumerate(NO2_FEATURES)}
    hour = X[:, idx["hour_of_day"]]
    wind = X[:, idx["wind_speed"]]
    cars = X[:, idx["cars_per_hour"]]
    dtemp = X[:, idx["temperature_diff_2m_25m"]]
    wind_dir = X[:, idx["wind_direction"]]
    eps = 1e-9
    extra = np.column_stack([
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        cars / (wind + eps),
        wind * dtemp,
        np.sin(np.deg2rad(wind_dir)),
        np.cos(np.deg2rad(wind_dir)),
    ])
    return np.hstack([X, extra])


NO2_FEATURE_NAMES_EXT = NO2_FEATURES + [
    "hour_sin", "hour_cos", "cars_to_wind", "wind_x_dtemp", "wind_dir_sin", "wind_dir_cos",
]
