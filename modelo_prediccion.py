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
    1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril",
    5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre",
}

MESES_NUM = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4,
    "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
    "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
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

    required = ["ceco_comercial", "codigo_nuevo", "anio", "mes_nombre", "mes_num", "periodo", "cantidad"]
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

    df = df.dropna(subset=["ceco_comercial", "codigo_nuevo", "anio", "mes_num", "periodo", "cantidad"])
    df["anio"] = df["anio"].astype(int)
    df["mes_num"] = df["mes_num"].astype(int)
    df["periodo"] = df["periodo"].astype(int)
    df["cantidad"] = df["cantidad"].clip(lower=0)

    df = df[(df["mes_num"].between(1, 12)) & (df["periodo"] > 0)]

    # Consolidacion mensual por CECO + producto + periodo.
    # Si se sube el mismo periodo mas de una vez, se suma la demanda.
    df = (
        df.groupby(["ceco_comercial", "codigo_nuevo", "anio", "mes_num", "periodo"], as_index=False)
        .agg(cantidad=("cantidad", "sum"))
    )

    df["fecha"] = pd.to_datetime(
        df["anio"].astype(str) + "-" + df["mes_num"].astype(str).str.zfill(2) + "-01",
        errors="coerce",
    )
    df = df.dropna(subset=["fecha"])
    df = df.sort_values(["ceco_comercial", "codigo_nuevo", "periodo"]).reset_index(drop=True)
    return df


def _category_maps(df):
    ceco_cats = sorted(df["ceco_comercial"].unique().tolist())
    prod_cats = sorted(df["codigo_nuevo"].unique().tolist())
    return ceco_cats, prod_cats


def _add_features(df, ceco_cats=None, prod_cats=None):
    df = df.copy().sort_values(["ceco_comercial", "codigo_nuevo", "periodo"])

    if ceco_cats is None or prod_cats is None:
        ceco_cats, prod_cats = _category_maps(df)

    df["ceco_enc"] = pd.Categorical(df["ceco_comercial"], categories=ceco_cats).codes
    df["prod_enc"] = pd.Categorical(df["codigo_nuevo"], categories=prod_cats).codes

    df["mes_sin"] = np.sin(2 * np.pi * df["mes_num"] / 12)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes_num"] / 12)
    df["trimestre"] = ((df["mes_num"] - 1) // 3) + 1
    df["semestre"] = np.where(df["mes_num"] <= 6, 1, 2)
    df["tendencia"] = df["periodo"]

    grp = df.groupby(["ceco_comercial", "codigo_nuevo"], group_keys=False)

    for lag in [1, 2, 3, 6, 12]:
        df[f"lag{lag}"] = grp["cantidad"].shift(lag)

    shifted = grp["cantidad"].shift(1)
    df["rolling_3_mean"] = shifted.groupby([df["ceco_comercial"], df["codigo_nuevo"]]).rolling(3).mean().reset_index(level=[0, 1], drop=True)
    df["rolling_6_mean"] = shifted.groupby([df["ceco_comercial"], df["codigo_nuevo"]]).rolling(6).mean().reset_index(level=[0, 1], drop=True)
    df["rolling_3_std"] = shifted.groupby([df["ceco_comercial"], df["codigo_nuevo"]]).rolling(3).std().reset_index(level=[0, 1], drop=True)

    # Variables acumuladas historicas sin fuga de datos.
    df["expanding_mean"] = grp["cantidad"].apply(lambda s: s.shift(1).expanding().mean()).reset_index(level=[0, 1], drop=True)
    df["expanding_max"] = grp["cantidad"].apply(lambda s: s.shift(1).expanding().max()).reset_index(level=[0, 1], drop=True)

    return df, ceco_cats, prod_cats


def _primary_features():
    return [
        "ceco_enc", "prod_enc", "anio", "mes_num", "periodo", "tendencia",
        "trimestre", "semestre", "mes_sin", "mes_cos",
        "lag1", "lag2", "lag3", "lag6", "lag12",
        "rolling_3_mean", "rolling_6_mean", "rolling_3_std",
        "expanding_mean", "expanding_max",
    ]


def _fallback_features():
    return [
        "ceco_enc", "prod_enc", "anio", "mes_num", "periodo", "tendencia",
        "trimestre", "semestre", "mes_sin", "mes_cos",
        "lag1", "lag2", "lag3", "rolling_3_mean", "expanding_mean",
    ]


def _smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(np.abs(y_true - y_pred) / np.maximum(denom, 1)) * 100


def _train_model(df_feat):
    feature_cols = _primary_features()
    model_df = df_feat.dropna(subset=feature_cols + ["cantidad"]).copy()

    if len(model_df) < 30:
        feature_cols = _fallback_features()
        model_df = df_feat.dropna(subset=feature_cols + ["cantidad"]).copy()

    if len(model_df) < 12:
        raise ValueError("No hay suficientes datos historicos para entrenar XGBoost. Agrega mas meses por producto.")

    model_df = model_df.sort_values("periodo")

    unique_periods = sorted(model_df["periodo"].unique())
    if len(unique_periods) >= 6:
        n_test_periods = max(2, int(round(len(unique_periods) * 0.20)))
        test_periods = unique_periods[-n_test_periods:]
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

    # Modelo orientado a tesis aplicada: robusto, con regularizacion y validacion temporal.
    model = XGBRegressor(
        n_estimators=1200,
        learning_rate=0.020,
        max_depth=5,
        min_child_weight=2,
        subsample=0.88,
        colsample_bytree=0.88,
        reg_lambda=1.35,
        reg_alpha=0.08,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=1,
        tree_method="hist",
    )

    model.fit(X_train, y_train)

    y_pred = np.clip(model.predict(X_test), 0, None)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred) if len(y_test) > 1 else np.nan
    mape = np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1))) * 100
    smape = _smape(y_test.to_numpy(), y_pred)

    metrics = {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2) if not np.isnan(r2) else None,
        "MAPE_%": float(mape),
        "SMAPE_%": float(smape),
        "filas_entrenamiento": int(len(train_df)),
        "filas_prueba": int(len(test_df)),
        "periodos_prueba": ", ".join(map(str, sorted(test_df["periodo"].unique()))),
        "features_usadas": ", ".join(feature_cols),
        "modelo": "XGBRegressor",
        "validacion": "Corte temporal por ultimos periodos disponibles",
    }

    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    validation = test_df[["ceco_comercial", "codigo_nuevo", "anio", "mes_num", "periodo", "cantidad"]].copy()
    validation["prediccion"] = np.round(y_pred).astype(int)
    validation["error_abs"] = np.abs(validation["cantidad"] - validation["prediccion"])
    validation["error_pct"] = validation["error_abs"] / np.maximum(validation["cantidad"], 1) * 100

    return model, feature_cols, metrics, importance, validation


def _future_periods_2027():
    rows = []
    for periodo in range(49, 61):
        anio, mes_num = _periodo_to_year_month(periodo)
        rows.append({
            "anio": anio,
            "mes_num": mes_num,
            "periodo": periodo,
            "fecha": pd.to_datetime(f"{anio}-{mes_num:02d}-01"),
        })
    return rows


def _make_single_features(temp, ceco_cats, prod_cats):
    temp, _, _ = _add_features(temp, ceco_cats=ceco_cats, prod_cats=prod_cats)
    return temp


def _recursive_forecast(df_base, model, feature_cols, ceco_cats, prod_cats):
    predicciones = []

    combos = (
        df_base[["ceco_comercial", "codigo_nuevo"]]
        .drop_duplicates()
        .sort_values(["ceco_comercial", "codigo_nuevo"])
    )

    global_mean = df_base["cantidad"].mean()

    for _, combo in combos.iterrows():
        ceco = combo["ceco_comercial"]
        prod = combo["codigo_nuevo"]

        hist_combo = df_base[
            (df_base["ceco_comercial"] == ceco) &
            (df_base["codigo_nuevo"] == prod)
        ].copy().sort_values("periodo")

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
            temp = temp.sort_values("periodo")
            temp_feat = _make_single_features(temp, ceco_cats, prod_cats)
            row_feat = temp_feat.iloc[[-1]].copy()

            recent_mean = hist_combo["cantidad"].tail(3).mean()
            fallback_value = recent_mean if not np.isnan(recent_mean) else global_mean

            for col in feature_cols:
                if row_feat[col].isna().any():
                    row_feat[col] = row_feat[col].fillna(fallback_value if col.startswith(("lag", "rolling", "expanding")) else 0)

            pred = float(model.predict(row_feat[feature_cols])[0])
            pred = max(round(pred), 0)

            predicciones.append({
                "ceco_comercial": ceco,
                "codigo_producto": prod,
                "anio": fp["anio"],
                "mes_num": fp["mes_num"],
                "mes_nombre": MESES_NOMBRE[fp["mes_num"]],
                "periodo": fp["periodo"],
                "cantidad_predicha": pred,
            })

            hist_combo = pd.concat([
                hist_combo,
                pd.DataFrame([{**new_row, "cantidad": pred}])
            ], ignore_index=True)

    return pd.DataFrame(predicciones)


def generar_prediccion_excel():
    conn = _get_conn()
    df_raw = pd.read_sql("SELECT * FROM sarima;", conn)
    conn.close()

    if df_raw.empty:
        raise ValueError("La tabla sarima no tiene datos.")

    df_base = _prepare_base(df_raw)
    if df_base.empty:
        raise ValueError("No quedaron datos validos luego de limpiar la tabla sarima.")

    df_feat, ceco_cats, prod_cats = _add_features(df_base)
    model, feature_cols, metrics, importance, validation = _train_model(df_feat)

    df_pred = _recursive_forecast(df_base, model, feature_cols, ceco_cats, prod_cats)

    if df_pred.empty:
        raise ValueError("No se generaron predicciones. Revisa que existan suficientes datos por producto.")

    resumen = (
        df_pred.groupby(["ceco_comercial", "anio", "mes_nombre", "mes_num"], as_index=False)
        .agg(cantidad_predicha_total=("cantidad_predicha", "sum"))
        .sort_values(["ceco_comercial", "mes_num"])
    )

    output_path = Path("/tmp/prediccion_demanda_2027_xgboost.xlsx")

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_pred.to_excel(writer, sheet_name="Predicciones_2027", index=False)
        resumen.to_excel(writer, sheet_name="Resumen_CECO_Mes", index=False)
        pd.DataFrame([metrics]).to_excel(writer, sheet_name="Metricas_Modelo", index=False)
        importance.to_excel(writer, sheet_name="Importancia_Features", index=False)
        validation.to_excel(writer, sheet_name="Validacion_Temporal", index=False)

        metodologia = pd.DataFrame({
            "aspecto": [
                "Tipo de modelo", "Objetivo", "Validacion", "Variables temporales",
                "Variables rezagadas", "Forecast", "Ventaja operativa"
            ],
            "descripcion": [
                "XGBoost Regressor con arboles de gradiente reforzado.",
                "Predecir demanda mensual por CECO y codigo de producto para 2027.",
                "Validacion temporal usando los ultimos periodos historicos como prueba.",
                "Mes, periodo, tendencia, trimestre, semestre, seno y coseno mensual.",
                "Lags 1, 2, 3, 6, 12; medias moviles; desviacion movil; historicos acumulados.",
                "Prediccion recursiva mes a mes para periodos 49 a 60 del ano 2027.",
                "Menor consumo que Prophet y ejecucion compatible con Render Free."
            ],
        })
        metodologia.to_excel(writer, sheet_name="Metodologia", index=False)

        diccionario = pd.DataFrame({
            "campo": [
                "ceco_comercial", "codigo_producto", "anio", "mes_nombre", "periodo",
                "cantidad_predicha", "MAE", "RMSE", "MAPE_%", "SMAPE_%", "R2"
            ],
            "descripcion": [
                "Centro comercial o unidad de negocio.",
                "Codigo del producto.",
                "Ano proyectado.",
                "Mes proyectado.",
                "Periodo secuencial. 2027 equivale a periodos 49-60.",
                "Demanda proyectada por XGBoost.",
                "Error absoluto medio en validacion temporal.",
                "Raiz del error cuadratico medio.",
                "Error porcentual absoluto medio.",
                "Error porcentual simetrico, mas estable ante valores bajos.",
                "Coeficiente de determinacion del modelo."
            ],
        })
        diccionario.to_excel(writer, sheet_name="Diccionario", index=False)

    return str(output_path)
