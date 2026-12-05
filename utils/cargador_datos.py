import io
import os
import json
import numpy as np
import pandas as pd
import streamlit as st


RUTA_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_DATOS_EJEMPLO = os.path.join(RUTA_BASE, "datos_ejemplo")


def generar_dataset_academico() -> pd.DataFrame:
    """Genera un dataset sintético completo para demostraciones rápidas en clase."""
    rng = np.random.default_rng(42)
    n = 150
    jornadas = rng.choice(['Mañana', 'Tarde', 'Noche'], size=n, p=[0.4, 0.35, 0.25])
    metodos = rng.choice(['Tradicional', 'Interactivo'], size=n, p=[0.5, 0.5])

    base_nota = np.where(jornadas == 'Mañana', 3.8, np.where(jornadas == 'Tarde', 3.5, 3.2))
    bono_metodo = np.where(metodos == 'Interactivo', 0.35, 0.0)
    nota_final = np.clip(np.round(base_nota + bono_metodo + rng.normal(0, 0.45, n), 2), 1.0, 5.0)

    horas_estudio = np.clip(np.round(nota_final * 2.1 + rng.normal(0, 1.1, n), 1), 0.5, 16.0)
    asistencia = np.clip(np.round(65 + nota_final * 6.5 + rng.normal(0, 5.0, n), 1), 40.0, 100.0)
    aprobado = np.where(nota_final >= 3.0, 'Sí', 'No')

    return pd.DataFrame({
        'Jornada': jornadas,
        'Metodo_Ensenanza': metodos,
        'Horas_Estudio': horas_estudio,
        'Asistencia_Pct': asistencia,
        'Nota_Final': nota_final,
        'Aprobado': aprobado
    })


def leer_archivo_subido(uploaded_file) -> pd.DataFrame | None:
    """Lee archivos .xlsx, .xls, .csv (con ; o ,) y .json desde el explorador."""
    nombre = uploaded_file.name.lower()

    if nombre.endswith(('.xlsx', '.xls')):
        xls = pd.ExcelFile(uploaded_file)
        if len(xls.sheet_names) > 1:
            hoja = st.sidebar.selectbox("Seleccione la hoja del libro Excel:", xls.sheet_names)
        else:
            hoja = xls.sheet_names[0]
        return pd.read_excel(xls, sheet_name=hoja)

    elif nombre.endswith('.csv'):
        contenido = uploaded_file.getvalue().decode('utf-8', errors='replace')
        primera_linea = contenido.splitlines()[0] if contenido else ""
        separador = ';' if primera_linea.count(';') > primera_linea.count(',') else ','
        return pd.read_csv(io.StringIO(contenido), sep=separador)

    elif nombre.endswith('.json'):
        raw = json.load(uploaded_file)
        if isinstance(raw, list):
            return pd.DataFrame(raw)
        elif isinstance(raw, dict):
            return pd.json_normalize(raw)
    return None


def gestionar_carga_datos() -> pd.DataFrame | None:
    """Renderiza el panel lateral de origen de datos y retorna el DataFrame limpio."""
    st.sidebar.header("1. Origen de los Datos")

    archivos_locales = []
    if os.path.exists(RUTA_DATOS_EJEMPLO):
        archivos_locales = [
            f for f in os.listdir(RUTA_DATOS_EJEMPLO)
            if f.lower().endswith(('.xlsx', '.xls', '.csv', '.json'))
        ]

    opciones = [
        "Cargar archivo desde el PC (Excel, CSV, JSON)",
        "Dataset académico de demostración",
        "Ingresar lista manual de números"
    ]
    if archivos_locales:
        opciones.insert(1, "Archivos guardados en datos_ejemplo/")

    fuente = st.sidebar.radio("Seleccione la fuente de datos:", opciones)
    df = None

    if fuente == "Cargar archivo desde el PC (Excel, CSV, JSON)":
        archivo = st.sidebar.file_uploader(
            "Suba su archivo:",
            type=["xlsx", "xls", "csv", "json"]
        )
        if archivo is not None:
            try:
                df = leer_archivo_subido(archivo)
            except Exception as e:
                st.sidebar.error(f"Error al leer el archivo: {e}")

    elif fuente == "Archivos guardados en datos_ejemplo/":
        elegido = st.sidebar.selectbox("Seleccione el archivo de clase:", archivos_locales)
        ruta = os.path.join(RUTA_DATOS_EJEMPLO, elegido)
        try:
            if elegido.lower().endswith(('.xlsx', '.xls')):
                xls = pd.ExcelFile(ruta)
                hoja = st.sidebar.selectbox("Hoja:", xls.sheet_names) if len(xls.sheet_names) > 1 else xls.sheet_names[0]
                df = pd.read_excel(xls, sheet_name=hoja)
            elif elegido.lower().endswith('.csv'):
                with open(ruta, 'r', encoding='utf-8', errors='replace') as f:
                    primera = f.readline()
                sep = ';' if primera.count(';') > primera.count(',') else ','
                df = pd.read_csv(ruta, sep=sep)
            elif elegido.lower().endswith('.json'):
                df = pd.read_json(ruta)
        except Exception as e:
            st.sidebar.error(f"Error al abrir {elegido}: {e}")

    elif fuente == "Ingresar lista manual de números":
        texto = st.sidebar.text_area(
            "Pegue los datos separados por coma, espacio o salto de línea:",
            value="12, 15, 16, 18, 19, 20, 21, 22, 22, 24, 25, 26, 28, 30, 31, 33, 35, 38, 42, 52"
        )
        nombre_col = st.sidebar.text_input("Nombre de la variable:", value="Datos_Muestra")
        try:
            tokens = [t.strip() for t in texto.replace('\n', ',').replace(';', ',').replace(' ', ',').split(',') if t.strip()]
            valores = [float(x) for x in tokens]
            if valores:
                df = pd.DataFrame({nombre_col: valores})
        except ValueError:
            st.sidebar.error("Ingrese únicamente números válidos.")

    else:
        df = generar_dataset_academico()

    if df is not None:
        # Limpiar columnas residuales vacías tipo 'Unnamed:' de Excel
        cols_limpias = [c for c in df.columns if not (str(c).startswith('Unnamed:') and df[c].isna().all())]
        df = df[cols_limpias]
        st.sidebar.success(f"Tabla lista: {df.shape[0]} filas × {df.shape[1]} columnas")

    return df