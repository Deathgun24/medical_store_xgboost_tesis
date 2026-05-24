import os
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file

from modelo_prediccion import generar_prediccion_excel

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

REQUIRED_COLUMNS = [
    "ceco_comercial",
    "codigo_nuevo",
    "anio",
    "mes_nombre",
    "mes_num",
    "periodo",
    "cantidad",
]


def get_conn():
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()

    admin_user = os.getenv("APP_ADMIN_USER", "ADM-001")
    admin_password = os.getenv("APP_ADMIN_PASSWORD", "admin123")

    if username == admin_user and password == admin_password:
        return jsonify({"ok": True, "user": username})

    return jsonify({"ok": False, "error": "Usuario o contrasena incorrectos"}), 401


@app.route("/api/upload-sarima", methods=["POST"])
def upload_sarima():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No se recibio ningun archivo"}), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({"ok": False, "error": "El archivo esta vacio"}), 400

    filename = file.filename.lower()

    try:
        if filename.endswith(".csv"):
            df = pd.read_csv(file)
        elif filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            return jsonify({"ok": False, "error": "Formato no permitido. Usa CSV, XLSX o XLS."}), 400

        df.columns = [str(c).strip().lower() for c in df.columns]

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            return jsonify({
                "ok": False,
                "error": "Faltan columnas obligatorias: " + ", ".join(missing)
            }), 400

        df = df[REQUIRED_COLUMNS].copy()
        df["ceco_comercial"] = df["ceco_comercial"].astype(str).str.strip()
        df["codigo_nuevo"] = df["codigo_nuevo"].astype(str).str.strip()
        df["anio"] = pd.to_numeric(df["anio"], errors="coerce").fillna(0).astype(int)
        df["mes_nombre"] = df["mes_nombre"].astype(str).str.strip()
        df["mes_num"] = pd.to_numeric(df["mes_num"], errors="coerce").fillna(0).astype(int)
        df["periodo"] = pd.to_numeric(df["periodo"], errors="coerce").fillna(0).astype(int)
        df["cantidad"] = pd.to_numeric(df["cantidad"], errors="coerce").fillna(0).astype(int)

        df = df[(df["anio"] > 0) & (df["mes_num"].between(1, 12)) & (df["periodo"] > 0)]
        if df.empty:
            return jsonify({"ok": False, "error": "El archivo no contiene filas validas."}), 400

        rows = list(df.itertuples(index=False, name=None))

        conn = get_conn()
        cur = conn.cursor()

        insert_sql = """
            INSERT INTO sarima (
                ceco_comercial,
                codigo_nuevo,
                anio,
                mes_nombre,
                mes_num,
                periodo,
                cantidad
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """

        cur.executemany(insert_sql, rows)
        conn.commit()

        cur.close()
        conn.close()

        return jsonify({
            "ok": True,
            "message": "Datos cargados correctamente",
            "rows_inserted": len(rows)
        })

    except Exception as e:
        print("ERROR UPLOAD:", str(e), flush=True)
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/generar-prediccion", methods=["POST"])
def generar_prediccion():
    try:
        output_path = generar_prediccion_excel()
        return send_file(
            output_path,
            as_attachment=True,
            download_name="prediccion_demanda_2027_xgboost.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    except Exception as e:
        print("ERROR EN PREDICCION:", str(e), flush=True)
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
