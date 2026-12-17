"""Outils d'entraînement et de prédiction pour le concours Kaggle House Prices.

Le modèle est une régression par gradient boosting (HistGradientBoostingRegressor)
entraînée sur le logarithme du prix de vente (log1p(SalePrice)). Le pipeline
inclut le nettoyage des valeurs manquantes et l'encodage des variables
catégorielles, afin de pouvoir l'utiliser directement dans le notebook, les
tests et l'application Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"
RANDOM_STATE = 42

# Colonnes utilisées pour construire les variables d'ingénierie.
ENGINEERED_FEATURES = (
    "TotalSF",
    "TotalBath",
    "TotalPorchSF",
    "HouseAge",
    "RemodelAge",
    "IsRemodeled",
    "HasPool",
    "HasGarage",
    "Has2ndFloor",
    "HasFireplace",
    "HasBasement",
)

NUMERIC_BASE_COLUMNS = (
    "MSSubClass",
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "MoSold",
    "YrSold",
)


@dataclass(frozen=True)
class TrainedHousePriceModel:
    """Pipeline entraîné accompagné des métadonnées utiles à l'application."""

    pipeline: Pipeline
    raw_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    defaults: dict[str, object]
    cv_rmsle: float | None = None


def _series_or_default(
    houses: pd.DataFrame,
    column: str,
    default: float = 0.0,
) -> pd.Series:
    if column in houses.columns:
        return pd.to_numeric(houses[column], errors="coerce")
    return pd.Series(np.nan, index=houses.index, dtype=float)


def add_engineered_features(houses: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des variables synthétiques utiles sans modifier la table source.

    Les formules restent valables même si une colonne manque : elle est alors
    remplacée par une valeur manquante (ou 0 pour les surfaces).
    """
    engineered = houses.copy()

    total_bsmt = _series_or_default(engineered, "TotalBsmtSF")
    first_floor = _series_or_default(engineered, "1stFlrSF")
    second_floor = _series_or_default(engineered, "2ndFlrSF")
    engineered["TotalSF"] = total_bsmt.fillna(0) + first_floor.fillna(0) + second_floor.fillna(0)

    engineered["TotalBath"] = (
        _series_or_default(engineered, "FullBath").fillna(0)
        + 0.5 * _series_or_default(engineered, "HalfBath").fillna(0)
        + _series_or_default(engineered, "BsmtFullBath").fillna(0)
        + 0.5 * _series_or_default(engineered, "BsmtHalfBath").fillna(0)
    )

    engineered["TotalPorchSF"] = (
        _series_or_default(engineered, "OpenPorchSF").fillna(0)
        + _series_or_default(engineered, "EnclosedPorch").fillna(0)
        + _series_or_default(engineered, "3SsnPorch").fillna(0)
        + _series_or_default(engineered, "ScreenPorch").fillna(0)
        + _series_or_default(engineered, "WoodDeckSF").fillna(0)
    )

    year_sold = _series_or_default(engineered, "YrSold")
    year_built = _series_or_default(engineered, "YearBuilt")
    year_remod = _series_or_default(engineered, "YearRemodAdd")
    engineered["HouseAge"] = year_sold - year_built
    engineered["RemodelAge"] = year_sold - year_remod
    engineered["IsRemodeled"] = (
        year_remod.notna() & year_built.notna() & year_remod.ne(year_built)
    ).astype(int)

    engineered["HasPool"] = _series_or_default(engineered, "PoolArea").fillna(0).gt(0).astype(int)
    engineered["HasGarage"] = _series_or_default(engineered, "GarageArea").fillna(0).gt(0).astype(int)
    engineered["Has2ndFloor"] = _series_or_default(engineered, "2ndFlrSF").fillna(0).gt(0).astype(int)
    engineered["HasFireplace"] = _series_or_default(engineered, "Fireplaces").fillna(0).gt(0).astype(int)
    engineered["HasBasement"] = total_bsmt.fillna(0).gt(0).astype(int)

    return engineered


def _split_feature_types(
    features: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    for column in features.columns:
        if column in ENGINEERED_FEATURES:
            numeric_columns.append(column)
        elif pd.api.types.is_numeric_dtype(features[column]):
            numeric_columns.append(column)
        else:
            categorical_columns.append(column)
    return numeric_columns, categorical_columns


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Construit le prétraitement : imputation + standardisation / one-hot."""
    numeric_columns, categorical_columns = _split_feature_types(features)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="median")),
            ("standardisation", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputation", SimpleImputer(strategy="most_frequent")),
            (
                "encodage",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(("numerique", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categoriel", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    """Pipeline complet : prétraitement puis gradient boosting."""
    preprocessor = build_preprocessor(features)
    regressor = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preparation", preprocessor),
            ("modele", regressor),
        ]
    )


def build_baseline_pipeline(features: pd.DataFrame) -> Pipeline:
    """Pipeline de référence (régression Ridge) pour comparer dans le notebook."""
    return Pipeline(
        steps=[
            ("preparation", build_preprocessor(features)),
            ("modele", Ridge(alpha=10.0)),
        ]
    )


def _compute_defaults(training_data: pd.DataFrame, raw_columns: list[str]) -> dict[str, object]:
    """Valeurs par défaut (médiane ou mode) pour compléter une saisie manuelle."""
    defaults: dict[str, object] = {}
    for column in raw_columns:
        series = training_data[column]
        if pd.api.types.is_numeric_dtype(series):
            median = series.median()
            defaults[column] = float(median) if pd.notna(median) else 0.0
        else:
            mode = series.mode(dropna=True)
            defaults[column] = str(mode.iloc[0]) if not mode.empty else "Inconnu"
    return defaults


def _prepare_features_for_model(
    model: TrainedHousePriceModel,
    houses: pd.DataFrame,
) -> pd.DataFrame:
    prepared = houses.copy()
    for column in model.raw_columns:
        if column not in prepared.columns:
            prepared[column] = np.nan
    prepared = add_engineered_features(prepared)
    return prepared.reindex(columns=list(model.feature_columns))


def train_model(
    training_data_path: str | Path,
    compute_cv: bool = False,
    n_splits: int = 5,
) -> TrainedHousePriceModel:
    """Entraîne le pipeline sur `train.csv` et retourne le modèle entraîné.

    La cible est transformée avec log1p avant l'entraînement pour stabiliser
    sa distribution très asymétrique.
    """
    training_data_path = Path(training_data_path)
    if not training_data_path.is_file():
        raise FileNotFoundError(
            f"Fichier d'entraînement introuvable : {training_data_path}"
        )

    training_data = pd.read_csv(training_data_path)
    if TARGET_COLUMN not in training_data.columns:
        raise ValueError(
            f"La colonne cible '{TARGET_COLUMN}' est absente du fichier "
            f"{training_data_path}."
        )
    if training_data[TARGET_COLUMN].isna().any():
        raise ValueError("La colonne SalePrice contient des valeurs manquantes.")
    if training_data[TARGET_COLUMN].le(0).any():
        raise ValueError("La colonne SalePrice doit contenir des prix strictement positifs.")

    raw_columns = [
        column
        for column in training_data.columns
        if column not in {TARGET_COLUMN, ID_COLUMN}
    ]
    features = add_engineered_features(training_data[raw_columns])
    # On retire les colonnes entièrement vides pour éviter un imputeur sans données.
    usable_columns = [column for column in features.columns if features[column].notna().any()]
    features = features[usable_columns]

    target_log = np.log1p(training_data[TARGET_COLUMN].to_numpy(dtype=float))
    pipeline = build_pipeline(features)
    pipeline.fit(features, target_log)

    cv_rmsle: float | None = None
    if compute_cv:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(
            build_pipeline(features),
            features,
            target_log,
            cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        cv_rmsle = float(-scores.mean())

    defaults = _compute_defaults(training_data, raw_columns)
    return TrainedHousePriceModel(
        pipeline=pipeline,
        raw_columns=tuple(raw_columns),
        feature_columns=tuple(usable_columns),
        defaults=defaults,
        cv_rmsle=cv_rmsle,
    )


def predict_prices(
    model: TrainedHousePriceModel,
    houses: pd.DataFrame,
) -> np.ndarray:
    """Prédit les prix de vente à partir de lignes au format Kaggle."""
    if houses.empty:
        return np.array([], dtype=float)
    features = _prepare_features_for_model(model, houses)
    predictions_log = model.pipeline.predict(features)
    return np.expm1(np.clip(predictions_log, 0.0, None))


def predict_dataframe(
    model: TrainedHousePriceModel,
    houses: pd.DataFrame,
) -> pd.DataFrame:
    """Retourne un tableau avec Id (si présent) et SalePrice prédit."""
    predictions = predict_prices(model, houses)
    output = pd.DataFrame(index=houses.index)
    if ID_COLUMN in houses.columns:
        output[ID_COLUMN] = houses[ID_COLUMN].to_numpy()
    output[TARGET_COLUMN] = predictions
    return output


def make_submission(
    model: TrainedHousePriceModel,
    test_data_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Génère un fichier de soumission au format Kaggle (Id, SalePrice)."""
    test_data_path = Path(test_data_path)
    if not test_data_path.is_file():
        raise FileNotFoundError(f"Fichier de test introuvable : {test_data_path}")
    test_data = pd.read_csv(test_data_path)
    if ID_COLUMN not in test_data.columns:
        raise ValueError(f"La colonne '{ID_COLUMN}' est absente de {test_data_path}.")

    submission = predict_dataframe(model, test_data)[[ID_COLUMN, TARGET_COLUMN]]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission


def make_house_record(
    model: TrainedHousePriceModel,
    values: Mapping[str, object] | None = None,
) -> pd.DataFrame:
    """Construit une ligne complète pour la saisie manuelle de l'application.

    Les champs non renseignés prennent la médiane (numérique) ou le mode
    (catégoriel) observé dans les données d'entraînement.
    """
    record: dict[str, object] = {column: model.defaults[column] for column in model.raw_columns}
    if values:
        for column, value in values.items():
            if column not in record:
                continue
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            record[column] = value
    return pd.DataFrame([record])


def cross_validate_rmsle(
    training_data_path: str | Path,
    model_name: str = "gradient_boosting",
    n_splits: int = 5,
) -> dict[str, float]:
    """Évalue par validation croisée le RMSLE (RMSE sur log1p(SalePrice))."""
    training_data = pd.read_csv(training_data_path)
    target_log = np.log1p(training_data[TARGET_COLUMN].to_numpy(dtype=float))
    raw_columns = [
        column
        for column in training_data.columns
        if column not in {TARGET_COLUMN, ID_COLUMN}
    ]
    features = add_engineered_features(training_data[raw_columns])
    features = features.loc[:, [c for c in features.columns if features[c].notna().any()]]

    pipeline = (
        build_pipeline(features)
        if model_name == "gradient_boosting"
        else build_baseline_pipeline(features)
    )
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(
        pipeline,
        features,
        target_log,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )
    return {
        "rmsle_moyen": float(-scores.mean()),
        "rmsle_ecart_type": float(scores.std()),
    }


def rmse_log(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSLE calculé dans l'espace logarithmique."""
    return float(
        np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))
    )
