import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import psycopg2
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

MESES_NOMBRE = {
    1: "Enero",
    2: "Febrero",
    3: "Marzo",
    4: "Abril",
    5: "Mayo",
    6: "Junio",
    7: "Julio",
    8: "Agosto",
    9: "Septiembre",
    10: "Octubre",
    11: "Noviembre",
    12: "Diciembre",
}

MESES_NUM = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}


def _get_conn():
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )


def _periodo_to_year_month(periodo):
    periodo = int(periodo)
    anio = 2023 + ((periodo - 1) // 12)
    mes_num = ((periodo - 1) % 12) + 1
    return anio, mes_num


def _prepare_base(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    required = [
        "ceco_comercial",
        "codigo_nuevo",
        "anio",
        "mes_nombre",
        "mes_num",
        "periodo",
        "cantidad",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Faltan columnas en sarima: " + ", ".join(missing))

    df["ceco_comercial"] = df["ceco_comercial"].astype(str).str.strip()
    df["codigo_nuevo"] = df["codigo_nuevo"].astype(str).str.strip()

    df["mes_nombre_clean"] = df["mes_nombre"].astype(str).str.strip().str.lower()
    mes_map = df["mes_nombre_clean"].map(MESES_NUM)

    df["mes_num"] = mes_map.fillna(pd.to_numeric(df["mes_num"], errors="coerce"))
    df["anio"] = pd.to_numeric(df["anio"], errors="coerce")
    df["periodo"] = pd.to_numeric(df["periodo"], errors="coerce")
    df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce")

    df = df.dropna(
        subset=[
            "ceco_comercial",
            "codigo_nuevo",
            "anio",
            "mes_num",
            "periodo",
            "cantidad",
        ]
    )

    df["anio"] = df["anio"].astype(int)
    df["mes_num"] = df["mes_num"].astype(int)
    df["periodo"] = df["periodo"].astype(int)
    df["cantidad"] = df["cantidad"].clip(lower=0)

    # Consolidación mensual por CECO + producto + periodo.
    # Esto evita duplicados accidentales si se sube el mismo mes más de una vez.
    df = (
        df.groupby(
            [
                "ceco_comercial",
                "codigo_nuevo",
                "anio",
                "mes_num",
                "periodo",
            ],
            as_index=False,
        )
        .agg(cantidad=("cantidad", "sum"))
    )

    df["fecha"] = pd.to_datetime(
        df["anio"].astype(str)
        + "-"
        + df["mes_num"].astype(str).str.zfill(2)
        + "-01",
        errors="coerce",
    )

    df = df.dropna(subset=["fecha"])
    df = df.sort_values(["ceco_comercial", "codigo_nuevo", "periodo"])
    df = df.reset_index(drop=True)

    return df


def _add_features(df):
    df = df.copy()

    group_cols = ["ceco_comercial", "codigo_nuevo"]

    for lag in [1, 2, 3, 6, 12]:
        df[f"lag{lag}"] = (
            df.groupby(group_cols)["cantidad"]
            .shift(lag)
        )

    df["rolling_3_mean"] = (
        df.groupby(group_cols)["cantidad"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )

    df["rolling_6_mean"] = (
        df.groupby(group_cols)["cantidad"]
        .transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    )

    df["rolling_3_std"] = (
        df.groupby(group_cols)["cantidad"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).std())
    )

    df["rolling_3_std"] = df["rolling_3_std"].fillna(0)

    df["mes_sin"] = np.sin(2 * np.pi * df["mes_num"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes_num"] / 12)
    df["tendencia"] = df["periodo"]

    df["ceco_enc"] = pd.Categorical(df["ceco_comercial"]).codes
    df["prod_enc"] = pd.Categorical(df["codigo_nuevo"]).codes

    return df


def _feature_columns():
    return [
        "ceco_enc",
        "prod_enc",
        "anio",
        "mes_num",
        "periodo",
        "tendencia",
        "mes_sin",
        "mes_cos",
        "lag1",
        "lag2",
        "lag3",
        "lag6",
        "lag12",
        "rolling_3_mean",
        "rolling_6_mean",
        "rolling_3_std",
    ]


def _train_model(df_feat):
    feature_cols = _feature_columns()

    model_df = df_feat.dropna(subset=feature_cols + ["cantidad"]).copy()

    if len(model_df) < 20:
        fallback_cols = [
            "ceco_enc",
            "prod_enc",
            "anio",
            "mes_num",
            "periodo",
            "tendencia",
            "mes_sin",
            "mes_cos",
            "lag1",
            "lag2",
            "lag3",
            "rolling_3_mean",
            "rolling_6_mean",
            "rolling_3_std",
        ]

        model_df = df_feat.dropna(subset=fallback_cols + ["cantidad"]).copy()
        feature_cols = fallback_cols

    if len(model_df) < 10:
        raise ValueError(
            "No hay suficientes datos históricos para entrenar XGBoost. "
            "Agrega más meses por producto."
        )

    model_df = model_df.sort_values("periodo")

    unique_periods = sorted(model_df["periodo"].unique())

    if len(unique_periods) >= 5:
        cantidad_periodos_test = max(2, int(len(unique_periods) * 0.20))
        test_periods = unique_periods[-cantidad_periodos_test:]

        train_df = model_df[~model_df["periodo"].isin(test_periods)]
        test_df = model_df[model_df["periodo"].isin(test_periods)]
    else:
        split = int(len(model_df) * 0.80)
        train_df = model_df.iloc[:split]
        test_df = model_df.iloc[split:]

    if train_df.empty or test_df.empty:
        split = int(len(model_df) * 0.80)
        train_df = model_df.iloc[:split]
        test_df = model_df.iloc[split:]

    X_train = train_df[feature_cols]
    y_train = train_df["cantidad"]

    X_test = test_df[feature_cols]
    y_test = test_df["cantidad"]

    model = XGBRegressor(
        n_estimators=900,
        learning_rate=0.025,
        max_depth=5,
        min_child_weight=2,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.2,
        reg_alpha=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        tree_method="hist",
    )

    model.fit(X_train, y_train)

    y_pred = np.clip(model.predict(X_test), 0, None)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5

    if len(y_test) > 1:
        r2 = r2_score(y_test, y_pred)
    else:
        r2 = None

    mape = np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1))) * 100

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2) if r2 is not None else None,
        "MAPE_%": float(mape),
        "filas_entrenamiento": int(len(train_df)),
        "filas_prueba": int(len(test_df)),
        "periodos_prueba": ", ".join(map(str, sorted(test_df["periodo"].unique()))),
        "features_usadas": ", ".join(feature_cols),
    }

    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    validation = test_df[
        [
            "ceco_comercial",
            "codigo_nuevo",
            "anio",
            "mes_num",
            "periodo",
            "cantidad",
        ]
    ].copy()

    validation["prediccion"] = y_pred.round().astype(int)
    validation["error_abs"] = (validation["cantidad"] - validation["prediccion"]).abs()
    validation["error_pct"] = (
        validation["error_abs"] / validation["cantidad"].replace(0, np.nan)
    ) * 100

    return model, feature_cols, metrics, importance, validation


def _future_periods_2027():
    rows = []

    for periodo in range(49, 61):
        anio, mes_num = _periodo_to_year_month(periodo)

        rows.append(
            {
                "anio": anio,
                "mes_num": mes_num,
                "periodo": periodo,
                "fecha": pd.to_datetime(f"{anio}-{mes_num:02d}-01"),
            }
        )

    return rows


def _recursive_forecast(df_base, model, feature_cols):
    predicciones = []

    combos = (
        df_base[["ceco_comercial", "codigo_nuevo"]]
        .drop_duplicates()
        .sort_values(["ceco_comercial", "codigo_nuevo"])
    )

    ceco_categories = pd.Categorical(df_base["ceco_comercial"]).categories
    prod_categories = pd.Categorical(df_base["codigo_nuevo"]).categories

    for _, combo in combos.iterrows():
        ceco = combo["ceco_comercial"]
        prod = combo["codigo_nuevo"]

        hist_combo = df_base[
            (df_base["ceco_comercial"] == ceco)
            & (df_base["codigo_nuevo"] == prod)
        ].copy()

        hist_combo = hist_combo.sort_values("periodo")

        if len(hist_combo) < 4:
            continue

        for fp in _future_periods_2027():
            new_row = {
                "ceco_comercial": ceco,
                "codigo_nuevo": prod,
                "anio": fp["anio"],
                "mes_num": fp["mes_num"],
                "periodo": fp["periodo"],
                "fecha": fp["fecha"],
                "cantidad": np.nan,
            }

            temp = pd.concat([hist_combo, pd.DataFrame([new_row])], ignore_index=True)
            temp = temp.sort_values("periodo").reset_index(drop=True)

            temp["mes_sin"] = np.sin(2 * np.pi * temp["mes_num"] / 12)
            temp["mes_cos"] = np.cos(2 * np.pi * temp["mes_num"] / 12)
            temp["tendencia"] = temp["periodo"]

            temp["ceco_enc"] = pd.Categorical(
                temp["ceco_comercial"],
                categories=ceco_categories,
            ).codes

            temp["prod_enc"] = pd.Categorical(
                temp["codigo_nuevo"],
                categories=prod_categories,
            ).codes

            for lag in [1, 2, 3, 6, 12]:
                temp[f"lag{lag}"] = temp["cantidad"].shift(lag)

            temp["rolling_3_mean"] = (
                temp["cantidad"].shift(1).rolling(3, min_periods=1).mean()
            )

            temp["rolling_6_mean"] = (
                temp["cantidad"].shift(1).rolling(6, min_periods=1).mean()
            )

            temp["rolling_3_std"] = (
                temp["cantidad"].shift(1).rolling(3, min_periods=1).std()
            )

            temp["rolling_3_std"] = temp["rolling_3_std"].fillna(0)

            row_feat = temp.iloc[[-1]].copy()

            for col in feature_cols:
                if row_feat[col].isna().any():
                    if col.startswith("lag") or col.startswith("rolling"):
                        row_feat[col] = row_feat[col].fillna(
                            hist_combo["cantidad"].tail(3).mean()
                        )
                    else:
                        row_feat[col] = row_feat[col].fillna(0)

            pred = float(model.predict(row_feat[feature_cols])[0])
            pred = max(round(pred), 0)

            predicciones.append(
                {
                    "ceco_comercial": ceco,
                    "codigo_producto": prod,
                    "anio": fp["anio"],
                    "mes_num": fp["mes_num"],
                    "mes_nombre": MESES_NOMBRE[fp["mes_num"]],
                    "periodo": fp["periodo"],
                    "cantidad_predicha": pred,
                }
            )

            hist_combo = pd.concat(
                [
                    hist_combo,
                    pd.DataFrame(
                        [
                            {
                                **new_row,
                                "cantidad": pred,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

    return pd.DataFrame(predicciones)


def generar_prediccion_excel():
    conn = _get_conn()
    df_raw = pd.read_sql("SELECT * FROM sarima;", conn)
    conn.close()

    if df_raw.empty:
        raise ValueError("La tabla sarima no tiene datos.")

    df_base = _prepare_base(df_raw)

    if df_base.empty:
        raise ValueError("No quedaron datos válidos luego de limpiar la tabla sarima.")

    df_feat = _add_features(df_base)

    model, feature_cols, metrics, importance, validation = _train_model(df_feat)

    df_pred = _recursive_forecast(df_base, model, feature_cols)

    if df_pred.empty:
        raise ValueError(
            "No se generaron predicciones. "
            "Revisa que existan suficientes datos por producto."
        )

    resumen = (
        df_pred.groupby(
            [
                "ceco_comercial",
                "anio",
                "mes_nombre",
                "mes_num",
            ],
            as_index=False,
        )
        .agg(cantidad_predicha_total=("cantidad_predicha", "sum"))
        .sort_values(["ceco_comercial", "mes_num"])
    )

    metodologia = pd.DataFrame(
        {
            "seccion": [
                "Modelo",
                "Variables temporales",
                "Variables de rezago",
                "Validación",
                "Predicción",
                "Justificación",
            ],
            "descripcion": [
                "XGBoost Regressor para predicción supervisada de demanda.",
                "Se usa anio, mes_num, periodo, tendencia y codificación cíclica mensual con seno/coseno.",
                "Se incorporan lags 1, 2, 3, 6 y 12, además de medias móviles y desviación móvil.",
                "Se separan los últimos periodos históricos como conjunto de prueba temporal.",
                "La predicción 2027 se genera de forma recursiva para periodos 49 a 60.",
                "El enfoque permite capturar comportamiento no lineal, estacionalidad y dependencia histórica sin el costo computacional de Prophet.",
            ],
        }
    )

    diccionario = pd.DataFrame(
        {
            "campo": [
                "ceco_comercial",
                "codigo_producto",
                "anio",
                "mes_nombre",
                "mes_num",
                "periodo",
                "cantidad_predicha",
                "MAE",
                "RMSE",
                "MAPE_%",
                "R2",
            ],
            "descripcion": [
                "Centro comercial o unidad de negocio.",
                "Código del producto.",
                "Año proyectado.",
                "Nombre del mes proyectado.",
                "Número del mes proyectado.",
                "Periodo secuencial. 2027 equivale a periodos 49 a 60.",
                "Demanda proyectada por XGBoost.",
                "Error absoluto medio en validación temporal.",
                "Raíz del error cuadrático medio.",
                "Error porcentual absoluto medio.",
                "Coeficiente de determinación del modelo.",
            ],
        }
    )

    output_path = Path("/tmp/prediccion_demanda_2027_xgboost.xlsx")

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_pred.to_excel(writer, sheet_name="Predicciones_2027", index=False)
        resumen.to_excel(writer, sheet_name="Resumen_CECO_Mes", index=False)
        validation.to_excel(writer, sheet_name="Validacion_Modelo", index=False)
        pd.DataFrame([metrics]).to_excel(writer, sheet_name="Metricas_Modelo", index=False)
        importance.to_excel(writer, sheet_name="Importancia_Features", index=False)
        metodologia.to_excel(writer, sheet_name="Metodologia", index=False)
        diccionario.to_excel(writer, sheet_name="Diccionario", index=False)

    return str(output_path)