# Medical Store - Prediccion XGBoost para tesis

Version optimizada para Render usando XGBoost en lugar de Prophet.

## Usuario

Usuario: `ADM-001`  
Contrasena: `admin123`

## Variables de entorno en Render

```env
DB_HOST=aws-1-us-west-1.pooler.supabase.com
DB_PORT=5432
DB_NAME=postgres
DB_USER=tu_usuario_supabase
DB_PASSWORD=tu_password_supabase
APP_ADMIN_USER=ADM-001
APP_ADMIN_PASSWORD=admin123
```

## Build Command

```bash
pip install -r requirements.txt
```

## Start Command

```bash
gunicorn app:app --timeout 1800 --workers 1
```

## Modelo

El modelo usa XGBoost con:

- Codificacion de CECO y producto.
- Ano, mes, trimestre, semestre y periodo.
- Estacionalidad mensual con seno y coseno.
- Lags 1, 2, 3, 6 y 12.
- Medias moviles de 3 y 6 periodos.
- Desviacion movil de 3 periodos.
- Promedio y maximo historico acumulado.
- Validacion temporal con los ultimos periodos disponibles.
- Forecast recursivo de 2027, periodos 49 a 60.

## Excel generado

El archivo incluye:

- `Predicciones_2027`
- `Resumen_CECO_Mes`
- `Metricas_Modelo`
- `Importancia_Features`
- `Validacion_Temporal`
- `Metodologia`
- `Diccionario`
