"""Engenharia de features e pré-processamento compartilhados entre o notebook e o app.

Este arquivo fica na pasta `deploy/` porque o modelo salvo (model.joblib) referencia
a classe `FeatureEngineer`; o app precisa conseguir importá-la para carregar o modelo.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "median_house_value"

RAW_NUM_COLS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]
CAT_COLS = ["ocean_proximity"]
RAW_COLS = RAW_NUM_COLS + CAT_COLS

# Centros aproximados das duas maiores regiões metropolitanas da Califórnia
SF_CENTER = (37.7749, -122.4194)  # San Francisco (lat, lon)
LA_CENTER = (34.0522, -118.2437)  # Los Angeles (lat, lon)


def _haversine_km(lat, lon, center):
    """Distância em km entre (lat, lon) e um ponto central (fórmula de Haversine)."""
    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(center[0]), np.radians(center[1])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Cria variáveis derivadas a partir das colunas originais.

    - rooms_per_household: cômodos por domicílio (tamanho médio das casas)
    - bedrooms_per_room: proporção de quartos sobre cômodos
    - population_per_household: pessoas por domicílio (adensamento)
    - dist_sf_km / dist_la_km: distância até San Francisco e Los Angeles
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
        X["population_per_household"] = X["population"] / X["households"]
        X["dist_sf_km"] = _haversine_km(X["latitude"], X["longitude"], SF_CENTER)
        X["dist_la_km"] = _haversine_km(X["latitude"], X["longitude"], LA_CENTER)
        return X


# Colunas de contagem com cauda longa à direita: recebem log1p antes de padronizar
LOG_COLS = [
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "rooms_per_household",
    "population_per_household",
]
PLAIN_NUM_COLS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "median_income",
    "bedrooms_per_room",
    "dist_sf_km",
    "dist_la_km",
]


def build_preprocessor():
    """Pipeline de pré-processamento: features novas -> imputação -> log -> padronização -> one-hot."""
    log_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = OneHotEncoder(handle_unknown="ignore")

    columns = ColumnTransformer([
        ("log", log_pipe, LOG_COLS),
        ("num", num_pipe, PLAIN_NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
    ])
    return Pipeline([
        ("features", FeatureEngineer()),
        ("columns", columns),
    ])
