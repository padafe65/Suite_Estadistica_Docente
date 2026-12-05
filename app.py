import streamlit as st
from utils.cargador_datos import gestionar_carga_datos

st.set_page_config(
    page_title="Suite Estadística Docente & Investigación",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("📊 Suite Estadística")
st.sidebar.caption("Plataforma Interactiva para Docencia e Investigación")

# 1. Panel de carga de datos universal
df_activo = gestionar_carga_datos()

st.sidebar.divider()
st.sidebar.header("2. Temario de Estadística")

modulo = st.sidebar.selectbox(
    "Seleccione el módulo a proyectar:",
    [
        "1. Estadística Descriptiva y Visualización",
        "2. Probabilidad, Bayes y Distribuciones",
        "3. Inferencia, Intervalos y Pruebas de Hipótesis",
        "4. Tablas de Contingencia (Ji-Cuadrado)",
        "5. ANOVA (1, 2 y N Factores + Post-Hoc)",
        "6. Regresión Lineal Simple y Múltiple",
        "7. Regresión Logística Binaria"
    ]
)

# Vista previa desplegable de los datos cargados
if df_activo is not None:
    with st.expander("📋 Vista previa de la tabla de datos activa", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.metric("Total de registros (n)", df_activo.shape[0])
        c2.metric("Total de variables", df_activo.shape[1])
        c3.metric("Valores faltantes totales", int(df_activo.isna().sum().sum()))
        st.dataframe(df_activo, use_container_width=True, height=230)

# Enrutamiento hacia cada módulo temático
if modulo.startswith("1."):
    try:
        from modulos.m1_descriptiva import mostrar_modulo_descriptiva
        mostrar_modulo_descriptiva(df_activo)
    except ImportError:
        st.info("✅ Núcleo configurado correctamente. En el **Paso 3** crearemos el archivo `modulos/m1_descriptiva.py`.")

elif modulo.startswith("2."):
    try:
        from modulos.m2_probabilidad import mostrar_modulo_probabilidad
        mostrar_modulo_probabilidad(df_activo)
    except ImportError:
        st.info("⏳ Módulo 2 (Probabilidad y Distribuciones) listo para integrarse en el **Paso 4**.")

elif modulo.startswith("3."):
    try:
        from modulos.m3_inferencia import mostrar_modulo_inferencia
        mostrar_modulo_inferencia(df_activo)
    except ImportError:
        st.info("⏳ Módulo 3 (Inferencia y Pruebas de Hipótesis) listo para integrarse en el **Paso 4**.")

elif modulo.startswith("4."):
    try:
        from modulos.m4_chi_cuadrado import mostrar_modulo_chi_cuadrado
        mostrar_modulo_chi_cuadrado(df_activo)
    except ImportError:
        st.info("⏳ Módulo 4 (Tablas de Contingencia Chi-Cuadrado) listo para integrarse en el **Paso 4**.")

elif modulo.startswith("5."):
    try:
        from modulos.m5_anova import mostrar_modulo_anova
        mostrar_modulo_anova(df_activo)
    except ImportError:
        st.info("⏳ Módulo 5 (ANOVA 1, 2 y N Factores + Post-Hoc) listo para integrarse en el **Paso 5**.")

elif modulo.startswith("6."):
    try:
        from modulos.m6_regresion_lineal import mostrar_modulo_regresion_lineal
        mostrar_modulo_regresion_lineal(df_activo)
    except ImportError:
        st.info("⏳ Módulo 6 (Regresión Lineal Simple y Múltiple) listo para integrarse en el **Paso 5**.")

elif modulo.startswith("7."):
    try:
        from modulos.m7_regresion_logistica import mostrar_modulo_regresion_logistica
        mostrar_modulo_regresion_logistica(df_activo)
    except ImportError:
        st.info("⏳ Módulo 7 (Regresión Logística Binaria) listo para integrarse en el **Paso 5**.")