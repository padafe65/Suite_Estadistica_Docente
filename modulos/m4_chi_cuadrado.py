import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


def _vista_teoria():
    st.header("Fundamento Teórico: Tablas de Contingencia y Prueba Ji-Cuadrado (χ²)")
    st.markdown(
        "Cuando ambas variables son **categóricas (cualitativas)**, analizamos su relación construyendo una "
        "**tabla de contingencia** de $r$ filas por $c$ columnas y contrastando si son independientes o están asociadas."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("1. Frecuencias Esperadas y Estadístico χ²")
        st.markdown(r"""
        * **Hipótesis del contraste:**
          * $H_0$: Las dos variables categóricas son **independientes** (no hay asociación).
          * $H_1$: Existe **asociación o dependencia** entre las dos variables.
        * **Frecuencia Esperada bajo $H_0$ ($E_{ij}$):**
          $$E_{ij} = \frac{(\text{Total Fila } i) \times (\text{Total Columna } j)}{N}$$
        * **Estadístico Ji-Cuadrado de Pearson ($\chi^2$):**
          $$\chi^2 = \sum_{i=1}^{r} \sum_{j=1}^{c} \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$
        * **Grados de libertad ($gl$):**
          $$gl = (r - 1)(c - 1)$$
        """)

    with c2:
        st.subheader("2. Intensidad de Asociación y Condiciones de Validez")
        st.markdown(r"""
        * **V de Cramér (Tamaño del efecto — fuerza de asociación):**
          El valor $\chi^2$ crece con el tamaño de muestra $N$. Para medir la fuerza real de relación entre $0$ y $1$ se usa:
          $$V = \sqrt{\frac{\chi^2}{N \cdot \min(r - 1,\; c - 1)}}$$
          * $V < 0.10$: Asociación despreciable.
          * $0.10 \le V < 0.30$: Asociación débil a moderada.
          * $V \ge 0.30$: Asociación fuerte.
        * **Condición de Cochran y Prueba Exacta de Fisher:**
          * Para que $\chi^2$ sea válida, al menos el **$80\%$ de las celdas** deben tener $E_{ij} \ge 5$ y ninguna celda debe tener $E_{ij} < 1$.
          * En tablas **$2 \times 2$** con muestras pequeñas ($E_{ij} < 5$), se aplica la **Prueba Exacta de Fisher**.
        """)
    st.info(
        "**Tres diseños, una distribución de referencia:** en independencia se estudia la asociación entre "
        "dos variables; en homogeneidad se comparan las proporciones de respuesta de varias poblaciones; "
        "en bondad de ajuste se contrasta una variable categórica con proporciones esperadas especificadas. "
        "En los tres casos se compara χ² calculado con su distribución χ², pero cambian las hipótesis y "
        "la forma de obtener las frecuencias esperadas."
    )


def _vista_ejemplo():
    st.header("Ejemplos Resueltos Paso a Paso (3 Niveles)")

    nivel = st.radio(
        "Seleccione el nivel del ejemplo:",
        [
            "Nivel 1 (Básico): Tabla 2×2 — Método de Estudio vs. Aprobación",
            "Nivel 2 (Intermedio): Tabla 3×2 — Estrato vs. Modalidad de Curso",
            "Nivel 3 (Avanzado): Tabla 2×2 con Muestra Pequeña (Exacta de Fisher)"
        ],
        horizontal=True
    )

    if nivel.startswith("Nivel 1"):
        st.subheader("Nivel 1: Tabla 2×2 — Taller de Nivelación vs. Aprobación (N = 100)")
        c1, c2 = st.columns([1.1, 1])
        with c1:
            obs = np.array([[42, 8], [28, 22]])
            df_obs = pd.DataFrame(obs, index=["Asistió al Taller", "No Asistió"], columns=["Aprobó", "Reprobó"])
            st.markdown("**Tabla de Frecuencias Observadas ($O_{ij}$):**")
            st.dataframe(df_obs, use_container_width=True)
            st.markdown(r"""
            1. **Totales:** Filas = $50$ y $50$; Columnas = $70$ (Aprobó) y $30$ (Reprobó); $N = 100$.
            2. **Frecuencias Esperadas ($E_{ij} = \frac{\text{Fila} \times \text{Columna}}{100}$):**
               * $E_{11} = \frac{50 \times 70}{100} = 35$, $\quad E_{12} = \frac{50 \times 30}{100} = 15$
               * $E_{21} = \frac{50 \times 70}{100} = 35$, $\quad E_{22} = \frac{50 \times 30}{100} = 15$
            3. **Cálculo de $\chi^2$ ($gl = (2-1)(2-1) = 1$):**
               $$\chi^2 = \frac{(42-35)^2}{35} + \frac{(8-15)^2}{15} + \frac{(28-35)^2}{35} + \frac{(22-15)^2}{15} = 1.40 + 3.27 + 1.40 + 3.27 = \mathbf{9.333}$$
            4. **Decisión y V de Cramér:** Como $9.333 > 3.841$ ($p = 0.0022 < 0.05$), **se rechaza $H_0$**.
               $$V = \sqrt{\frac{9.333}{100 \times 1}} = \mathbf{0.3055} \quad (\text{Asociación moderada-fuerte}).$$
            """)
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            df_obs.plot(kind='bar', ax=ax, color=['#2ca02c', '#e45756'], edgecolor='black')
            ax.set_title("Frecuencias Observadas por Grupo")
            ax.set_ylabel("Estudiantes")
            plt.xticks(rotation=0)
            st.pyplot(fig)

    elif nivel.startswith("Nivel 2"):
        st.subheader("Nivel 2: Tabla 3×2 — Jornada Académica vs. Preferencia de Evaluación (N = 150)")
        st.markdown(r"""
        **Enunciado:** Se encuestó a $150$ estudiantes de tres jornadas ($50$ Mañana, $50$ Tarde, $50$ Noche) sobre su preferencia entre examen **Escrito** ($90$ en total) o **Proyecto** ($60$ en total):
        * Observados: Mañana $(38, 12)$, Tarde $(30, 20)$, Noche $(22, 28)$.
        * Esperados en cada fila de $50$: $E_{\text{Escrito}} = \frac{50 \times 90}{150} = \mathbf{30}$, $\; E_{\text{Proyecto}} = \frac{50 \times 60}{150} = \mathbf{20}$.
        * **Cálculo de $\chi^2$ ($gl = (3-1)(2-1) = 2$):**
          $$\chi^2 = \frac{(38-30)^2}{30} + \frac{(12-20)^2}{20} + 0 + 0 + \frac{(22-30)^2}{30} + \frac{(28-20)^2}{20} = 2.133 + 3.20 + 2.133 + 3.20 = \mathbf{10.667}$$
        * Como $10.667 > 5.991$ ($p = 0.0048 < 0.05$), existe asociación significativa ($V = \sqrt{\frac{10.667}{150 \times 1}} = \mathbf{0.2667}$).
        """)

    else:
        st.subheader("Nivel 3: Tabla 2×2 con Frecuencias Esperadas Bajas — Prueba Exacta de Fisher (N = 16)")
        st.markdown(r"""
        **Enunciado:** En un ensayo piloto con $N = 16$ pacientes, $8$ recibieron el **Tratamiento Nuevo** ($7$ mejoraron, $1$ no) y $8$ recibieron **Placebo** ($2$ mejoraron, $6$ no).
        * Algunas celdas esperadas son $E_{ij} = \frac{8 \times 7}{16} = \mathbf{3.5 < 5}$, por lo que no se cumple el criterio de Cochran para $\chi^2$.
        * Aplicando la **Prueba Exacta de Fisher** (basada en la distribución hipergeométrica):
          $$p = \frac{\binom{8}{7}\binom{8}{2}}{\binom{16}{9}} = \mathbf{0.0406} < 0.05 \implies \textbf{Diferencia significativa incluso con muestra pequeña.}$$
        """)


def _vista_bondad_ajuste_manual():
    st.markdown(
        "Escriba una fila por categoría. Las proporciones esperadas deben sumar 1; "
        "las frecuencias esperadas se calculan multiplicándolas por el total observado."
    )
    base = pd.DataFrame({
        "Categoría": ["A", "B", "C"],
        "Observadas": [20, 30, 50],
        "Proporción esperada": [0.20, 0.30, 0.50],
    })
    datos = st.data_editor(
        base,
        num_rows="dynamic",
        use_container_width=True,
        key="chi_gof_manual_editor"
    )
    categorias = datos["Categoría"].fillna("").astype(str).str.strip()
    observadas = pd.to_numeric(datos["Observadas"], errors="coerce")
    proporciones = pd.to_numeric(datos["Proporción esperada"], errors="coerce")
    if len(datos) < 2 or categorias.eq("").any() or categorias.duplicated().any():
        st.error("Ingrese al menos dos categorías con nombres no vacíos y únicos.")
        return
    if (
        observadas.isna().any()
        or not np.isfinite(observadas.to_numpy(dtype=float)).all()
        or (observadas < 0).any()
        or not np.allclose(observadas, np.round(observadas))
    ):
        st.error("Las frecuencias observadas deben ser enteros no negativos.")
        return
    if (
        proporciones.isna().any()
        or not np.isfinite(proporciones.to_numpy(dtype=float)).all()
        or (proporciones <= 0).any()
        or not np.isclose(proporciones.sum(), 1)
    ):
        st.error("Las proporciones esperadas deben ser positivas y sumar exactamente 1.")
        return

    gl_disponibles = len(datos) - 1
    parametros = int(st.number_input(
        "Parámetros estimados a partir de la muestra (se restan de los grados de libertad):",
        min_value=0,
        max_value=gl_disponibles - 1,
        value=0,
        step=1,
        key="chi_gof_parametros"
    ))
    gl = gl_disponibles - parametros
    observadas_np = observadas.to_numpy(dtype=float)
    proporciones_np = proporciones.to_numpy(dtype=float)
    proporciones_np = proporciones_np / proporciones_np.sum()
    esperadas = observadas_np.sum() * proporciones_np
    if observadas_np.sum() <= 0 or np.any(esperadas <= 0):
        st.error("El total observado y todas las frecuencias esperadas deben ser positivos.")
        return
    if np.any(esperadas < 5):
        st.warning(
            "Hay frecuencias esperadas menores que 5; la aproximación χ² puede ser imprecisa. "
            "Considere combinar categorías con justificación o aplicar un método exacto adecuado."
        )

    alfa = st.selectbox("Nivel de significancia (α):", [0.10, 0.05, 0.01], index=1, key="chi_gof_alfa")
    chi2_stat, p_val = stats.chisquare(observadas_np, f_exp=esperadas, ddof=parametros)
    critico = float(stats.chi2.ppf(1 - alfa, gl))
    contribuciones = (observadas_np - esperadas) ** 2 / esperadas
    tabla = pd.DataFrame({
        "Categoría": categorias,
        "Frecuencia observada": observadas_np.astype(int),
        "Proporción esperada": proporciones_np,
        "Frecuencia esperada": esperadas,
        "Aporte a χ²": contribuciones,
    })
    decision = "Se rechaza H₀: los datos no se ajustan a las proporciones propuestas." if p_val <= alfa else "No se rechaza H₀: no hay evidencia suficiente de falta de ajuste."
    registrar_resultado_analisis(
        "m4_chi2",
        "Prueba Ji-cuadrado de bondad de ajuste",
        {
            "N": int(observadas_np.sum()),
            "Chi-cuadrado": f"{chi2_stat:.4f}",
            "Grados de libertad": gl,
            "P-valor": f"{p_val:.6g}",
            "Alfa": alfa,
        },
        decision
    )
    st.markdown("**Hipótesis:** $H_0$: las proporciones siguen el modelo especificado; $H_1$: al menos una proporción difiere.")
    m1, m2, m3 = st.columns(3)
    m1.metric("χ² calculado", f"{chi2_stat:.4f}")
    m2.metric("Grados de libertad", gl)
    m3.metric("P-valor", f"{p_val:.4g}")
    st.dataframe(tabla.round(4), use_container_width=True, hide_index=True)
    st.markdown(
        f"**Paso a paso:** $E_i=Np_i$; luego se suma "
        f"$\\sum (O_i-E_i)^2/E_i={chi2_stat:.4f}$. "
        f"El valor crítico es $\\chi^2_{{{gl},{1-alfa:.2f}}}={critico:.4f}$. "
        f"{decision}"
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xmax = max(float(stats.chi2.ppf(0.995, gl)), float(chi2_stat) * 1.2, critico * 1.2)
    x = np.linspace(0.001, xmax, 400)
    ax.plot(x, stats.chi2.pdf(x, gl), color="#1b365d", lw=2, label=f"χ²({gl})")
    xr = np.linspace(critico, xmax, 180)
    ax.fill_between(xr, stats.chi2.pdf(xr, gl), color="#e45756", alpha=0.35, label=f"Región crítica (α={alfa})")
    ax.axvline(critico, color="#e45756", linestyle="--", label=f"Crítico = {critico:.3f}")
    ax.axvline(chi2_stat, color="#2ca02c", lw=2, label=f"Calculado = {chi2_stat:.3f}")
    ax.set_title("Bondad de ajuste: distribución χ² y estadístico")
    ax.set_xlabel("χ²")
    ax.set_ylabel("Densidad")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _vista_practica(df: pd.DataFrame | None):
    st.header("Ingreso manual o análisis de datos para pruebas χ²")
    tipos_prueba = [
        "Independencia (asociación entre dos variables)",
        "Homogeneidad (comparar proporciones entre grupos)",
        "Bondad de ajuste (frecuencias frente a proporciones esperadas)",
    ]
    tipo_prueba = st.selectbox("Tipo de prueba:", tipos_prueba, key="chi_tipo_prueba")
    if tipo_prueba.startswith("Bondad"):
        _vista_bondad_ajuste_manual()
        return

    candidatas = []
    if df is not None and not df.empty:
        cols_cat = df.select_dtypes(exclude=[np.number]).columns.tolist()
        cols_discretas_cat = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if df[c].nunique() <= 8
        ]
        candidatas = cols_cat + [c for c in cols_discretas_cat if c not in cols_cat]

    fuentes = ["Ingresar tabla de frecuencias manualmente"]
    if len(candidatas) >= 2:
        fuentes.insert(0, "Construir tabla desde datos")
    fuente = st.radio("Origen de los datos:", fuentes, horizontal=True, key="chi_origen")
    alfa = st.selectbox("Nivel de significancia (α):", [0.10, 0.05, 0.01], index=1, key="chi_a")

    if fuente == "Construir tabla desde datos":
        c1, c2 = st.columns(2)
        var_filas = c1.selectbox("Variable en Filas:", candidatas, index=0, key="chi_f")
        var_cols = c2.selectbox(
            "Variable en Columnas:",
            [c for c in candidatas if c != var_filas],
            index=0,
            key="chi_c"
        )
        tabla_obs = pd.crosstab(df[var_filas], df[var_cols])
        nombre_filas, nombre_columnas = var_filas, var_cols
    else:
        st.caption("Ajuste el número de categorías; luego escriba los nombres y frecuencias observadas.")
        c1, c2 = st.columns(2)
        n_filas = int(c1.number_input("Categorías / grupos (filas):", min_value=2, max_value=12, value=2, step=1, key="chi_n_filas"))
        n_columnas = int(c2.number_input("Resultados (columnas):", min_value=2, max_value=12, value=2, step=1, key="chi_n_columnas"))
        nombres_columnas = [f"Resultado {i + 1}" for i in range(n_columnas)]
        base = pd.DataFrame(
            [["Grupo 1"] + [0] * n_columnas, ["Grupo 2"] + [0] * n_columnas],
            columns=["Grupo"] + nombres_columnas
        ).iloc[:n_filas].copy()
        if len(base) < n_filas:
            nuevas = pd.DataFrame(
                [[f"Grupo {i + 1}"] + [0] * n_columnas for i in range(len(base), n_filas)],
                columns=base.columns
            )
            base = pd.concat([base, nuevas], ignore_index=True)
        editada = st.data_editor(
            base,
            num_rows="fixed",
            use_container_width=True,
            key=f"chi_manual_{n_filas}_{n_columnas}"
        )
        etiquetas_fila = editada["Grupo"].fillna("").astype(str).str.strip()
        conteos = editada[nombres_columnas].apply(pd.to_numeric, errors="coerce")
        if etiquetas_fila.eq("").any() or etiquetas_fila.duplicated().any():
            st.error("Los nombres de las filas deben ser únicos y no pueden estar vacíos.")
            return
        if (
            conteos.isna().any().any()
            or not np.isfinite(conteos.to_numpy(dtype=float)).all()
            or (conteos < 0).any().any()
            or not np.allclose(conteos, np.round(conteos))
        ):
            st.error("Las frecuencias observadas deben ser enteros no negativos.")
            return
        tabla_obs = conteos.astype(int)
        tabla_obs.index = etiquetas_fila
        nombre_filas, nombre_columnas = "Grupos", "Resultados"

    if tabla_obs.shape[0] < 2 or tabla_obs.shape[1] < 2 or (tabla_obs.sum(axis=0) == 0).any() or (tabla_obs.sum(axis=1) == 0).any():
        st.error("La tabla debe tener al menos dos categorías por dimensión y totales positivos en cada fila y columna.")
        return

    chi2_stat, p_val, gl, esperados = stats.chi2_contingency(tabla_obs)
    n_total = int(tabla_obs.values.sum())
    min_dim = min(tabla_obs.shape[0] - 1, tabla_obs.shape[1] - 1)
    v_cramer = math.sqrt(chi2_stat / (n_total * min_dim)) if (n_total > 0 and min_dim > 0) else 0.0
    if tipo_prueba.startswith("Homogeneidad"):
        decision = "Se rechaza H₀: las distribuciones difieren entre grupos." if p_val <= alfa else "No se rechaza H₀: no hay evidencia suficiente de diferencias entre grupos."
        st.markdown("**Hipótesis:** $H_0$: las proporciones de respuesta son iguales en todos los grupos; $H_1$: al menos un grupo difiere.")
        titulo_resultado = "Prueba Ji-cuadrado de homogeneidad"
    else:
        decision = "Se rechaza H₀: hay evidencia de asociación." if p_val <= alfa else "No se rechaza H₀: evidencia insuficiente de asociación."
        st.markdown("**Hipótesis:** $H_0$: las variables son independientes; $H_1$: existe asociación entre ellas.")
        titulo_resultado = "Prueba Ji-cuadrado de independencia"
    registrar_resultado_analisis(
        "m4_chi2",
        titulo_resultado,
        {
            "Variables": f"{nombre_filas} × {nombre_columnas}",
            "N": n_total,
            "Chi-cuadrado": f"{chi2_stat:.4f}",
            "Grados de libertad": gl,
            "P-valor": f"{p_val:.6g}",
            "V de Cramér": f"{v_cramer:.4f}",
            "Frecuencia esperada mínima": f"{np.min(esperados):.3g}",
            "Alfa": alfa
        },
        decision
    )
    porcentaje_bajos = float(np.mean(esperados < 5) * 100)
    if np.min(esperados) < 1 or porcentaje_bajos > 20:
        st.warning(
            f"La aproximación Ji-cuadrado puede ser inadecuada: {porcentaje_bajos:.1f}% "
            f"de las celdas tienen frecuencia esperada menor que 5 y el mínimo es "
            f"{np.min(esperados):.2f}. Para tablas 2×2 considere la prueba exacta de Fisher; "
            "para tablas mayores evalúe combinar categorías con criterio sustantivo o un método exacto."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estadístico χ²", f"{chi2_stat:.4f}")
    m2.metric("Grados de libertad (gl)", gl)
    m3.metric("P-valor", f"{p_val:.4g}")
    m4.metric("V de Cramér (Fuerza)", f"{v_cramer:.4f}")

    if p_val <= alfa:
        st.success(f"✅ **Decisión (α = {alfa}):** Se **rechaza $H_0$** ($p = {p_val:.4g} \\le {alfa}$). {decision} ($V = {v_cramer:.3f}$).")
    else:
        st.info(f"ℹ️ **Decisión (α = {alfa}):** No se rechaza $H_0$ ($p = {p_val:.4g} > {alfa}$). {decision}")

    if tabla_obs.shape == (2, 2):
        _, p_fisher = stats.fisher_exact(tabla_obs.values)
        st.caption(f"Tabla 2×2 detectada — P-valor de la Prueba Exacta de Fisher: **{p_fisher:.4g}**")
        registrar_resultado_analisis(
            "m4_chi2",
            "Prueba exacta en tabla 2×2",
            {
                "Variables": f"{nombre_filas} × {nombre_columnas}",
                "Chi-cuadrado": f"{chi2_stat:.4f}",
                "P-valor Chi-cuadrado": f"{p_val:.6g}",
                "P-valor Fisher": f"{p_fisher:.6g}",
                "V de Cramér": f"{v_cramer:.4f}",
                "Frecuencia esperada mínima": f"{np.min(esperados):.3g}",
                "Alfa": alfa
            },
            decision + (
                " Fisher se incluye como alternativa exacta para muestras pequeñas."
                if np.min(esperados) < 5
                else " Revise las frecuencias esperadas para seleccionar la inferencia adecuada."
            )
        )

    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Frecuencias Observadas ($O_{ij}$):**")
        st.dataframe(tabla_obs, use_container_width=True)
        st.markdown("**Frecuencias Esperadas bajo $H_0$ ($E_{ij}$):**")
        df_esp = pd.DataFrame(np.round(esperados, 2), index=tabla_obs.index, columns=tabla_obs.columns)
        st.dataframe(df_esp, use_container_width=True)
        st.markdown("**Aporte de cada celda al estadístico:**")
        df_aportes = pd.DataFrame(
            np.round((tabla_obs.to_numpy() - esperados) ** 2 / esperados, 3),
            index=tabla_obs.index,
            columns=tabla_obs.columns
        )
        st.dataframe(df_aportes, use_container_width=True)
        st.latex(
            rf"\chi^2 = \sum \frac{{(O_{{ij}}-E_{{ij}})^2}}{{E_{{ij}}}} "
            rf"= {chi2_stat:.4f}; \quad gl = {gl}; \quad \chi^2_{{crit}} = "
            rf"{stats.chi2.ppf(1-alfa, gl):.4f}"
        )

    with t2:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        tabla_pct = tabla_obs.div(tabla_obs.sum(axis=1), axis=0) * 100
        tabla_pct.plot(kind='bar', stacked=True, ax=ax, colormap='Set2', edgecolor='black')
        ax.set_title(f"Distribución porcentual por fila — {tipo_prueba.split(' (')[0]}")
        ax.set_ylabel("Porcentaje (%)")
        plt.xticks(rotation=25)
        ax.legend(title=nombre_columnas, bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with t2:
        with st.expander("Distribución χ²: estadístico frente al valor crítico", expanded=True):
            critico = float(stats.chi2.ppf(1 - alfa, gl))
            xmax = max(float(stats.chi2.ppf(0.995, gl)), float(chi2_stat) * 1.2, critico * 1.2)
            x = np.linspace(0.001, xmax, 400)
            fig, ax = plt.subplots(figsize=(6.2, 3.8))
            ax.plot(x, stats.chi2.pdf(x, gl), color="#1b365d", lw=2, label=f"χ²({gl})")
            xr = np.linspace(critico, xmax, 180)
            ax.fill_between(xr, stats.chi2.pdf(xr, gl), color="#e45756", alpha=0.35, label=f"Región crítica (α={alfa})")
            ax.axvline(critico, color="#e45756", linestyle="--", label=f"Crítico = {critico:.3f}")
            ax.axvline(chi2_stat, color="#2ca02c", lw=2, label=f"Calculado = {chi2_stat:.3f}")
            ax.set_xlabel("χ²")
            ax.set_ylabel("Densidad")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


def mostrar_modulo_chi_cuadrado(df: pd.DataFrame):
    st.title("🧩 Módulo 4: Tablas de Contingencia y Prueba Ji-Cuadrado (χ²)")
    renderizar_flujo_pedagogico(
        clave_modulo="m4_chi2",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Organizar datos en tablas de contingencia.",
            "Aplicar la prueba Ji-cuadrado de independencia o bondad de ajuste.",
            "Comprobar el tamaño esperado de las frecuencias.",
            "Interpretar asociaciones entre variables categóricas."
        ],
        errores_comunes=[
            "Comparar porcentajes sin considerar el tamaño muestral.",
            "Usar porcentajes y frecuencias mixtos dentro de la misma tabla.",
            "Ignorar frecuencias esperadas demasiado pequeñas.",
            "Interpretar asociación estadística como causalidad."
        ]
    )