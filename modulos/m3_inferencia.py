import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


def _dibujar_esquema_hipotesis():
    """Dibuja las regiones de aceptación/rechazo para pruebas unilaterales y bilaterales."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    x = np.linspace(-4, 4, 400)
    y = stats.norm.pdf(x)

    configs = [
        ("1. Cola Izquierda (H₁: μ < μ₀)", x <= -1.645, None, "z_α = -1.645"),
        ("2. Dos Colas (H₁: μ ≠ μ₀)", x <= -1.96, x >= 1.96, "±z_{α/2} = ±1.96"),
        ("3. Cola Derecha (H₁: μ > μ₀)", x >= 1.645, None, "z_α = +1.645"),
    ]

    for ax, (titulo, cond1, cond2, etiq) in zip(axes, configs):
        ax.plot(x, y, color='#1b365d', lw=1.8)
        ax.fill_between(x[cond1], y[cond1], color='#e45756', alpha=0.65, label='Zona rechazo (α)')
        if cond2 is not None:
            ax.fill_between(x[cond2], y[cond2], color='#e45756', alpha=0.65)
        ax.set_title(titulo, fontsize=9, fontweight='bold')
        ax.set_xlabel(etiq, fontsize=8.5)
        ax.set_yticks([])
        ax.legend(fontsize=7.5, loc='upper right')
        ax.grid(True, linestyle='--', alpha=0.25)

    plt.tight_layout()
    return fig


def _vista_teoria():
    st.header("Fundamento Teórico: Estimación, Intervalos de Confianza y Pruebas de Hipótesis")
    st.markdown(
        "La **inferencia estadística** permite extraer conclusiones válidas sobre una **población** "
        "(parámetros $\mu, \sigma^2, p$) a partir de una **muestra aleatoria** (estadísticos $\bar{x}, s^2, \hat{p}$), "
        "cuantificando el margen de error y el riesgo de decisión."
    )

    # ==========================================================================
    # SECCIÓN 1: ESTIMACIÓN PUNTUAL E INTERVALOS DE CONFIANZA
    # ==========================================================================
    st.subheader("1. Estimación por Intervalos de Confianza (IC)")
    st.markdown(r"""
    Un **Intervalo de Confianza** al nivel $(1 - \alpha) \times 100\%$ tiene la estructura general:
    $$\text{IC}_{(1-\alpha)} = \text{Estimador Puntual} \pm \left(\text{Valor Crítico}\right) \times \left(\text{Error Estándar}\right)$$
    * **Desglose de símbolos:**
      * $1 - \alpha$: **Nivel de confianza** (ej. $95\% \implies \alpha = 0.05$).
      * $\alpha$: **Tasa de no cobertura** del procedimiento en repeticiones del muestreo; para un intervalo del $95\%$, $\alpha = 0.05$.
      * $z_{\alpha/2}$ o $t_{\alpha/2,\,gl}$: Valor crítico que delimita el área central $1 - \alpha$.
    """)

    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.info(r"""
        #### A. Media con $\sigma$ conocida ($Z$)
        $$\bar{x} \pm z_{\alpha/2} \cdot \frac{\sigma}{\sqrt{n}}$$
        * Se usa cuando se conoce la desviación poblacional $\sigma$ o en muestras muy grandes ($n \ge 30$).
        * Para $95\%$: $z_{0.025} = \mathbf{1.96}$.
        * Para $99\%$: $z_{0.005} = \mathbf{2.576}$.
        """)
    with ic2:
        st.info(r"""
        #### B. Media con $\sigma$ desconocida ($t$)
        $$\bar{x} \pm t_{\alpha/2,\; n-1} \cdot \frac{s}{\sqrt{n}}$$
        * En la práctica $\sigma$ se desconoce y se estima con la desviación muestral $s$.
        * Usa la distribución **$t$ de Student** con $gl = n - 1$ grados de libertad.
        """)
    with ic3:
        st.info(r"""
        #### C. Proporción Poblacional ($p$)
        $$\hat{p} \pm z_{\alpha/2} \cdot \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}$$
        * $\hat{p} = \frac{x}{n}$ es la proporción muestral de éxitos.
        * Válido cuando $n\hat{p} \ge 5$ y $n(1-\hat{p}) \ge 5$.
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 2: LÓGICA DE LAS PRUEBAS DE HIPÓTESIS Y ERRORES TIPO I Y II
    # ==========================================================================
    st.subheader("2. Pruebas de Hipótesis: Hipótesis Nula ($H_0$), Alternativa ($H_1$) y P-valor")
    st.pyplot(_dibujar_esquema_hipotesis())

    ph1, ph2 = st.columns(2)
    with ph1:
        st.markdown(r"""
        * **Hipótesis Nula ($H_0$):** Afirmación de igualdad, ausencia de efecto o estado base (siempre lleva $=, \le$ o $\ge$). Ej: $H_0: \mu_1 = \mu_2$.
        * **Hipótesis Alternativa ($H_1$ o $H_a$):** Lo que el investigador desea demostrar:
          * *Bilateral (dos colas):* $H_1: \mu \neq \mu_0$.
          * *Unilateral izquierda:* $H_1: \mu < \mu_0$.
          * *Unilateral derecha:* $H_1: \mu > \mu_0$.
        * **Regla de Oro del P-valor:**
          * Si **$p\text{-valor} \le \alpha$**: **Se rechaza $H_0$** (el resultado es estadísticamente significativo).
          * Si **$p\text{-valor} > \alpha$**: **No se rechaza $H_0$** (no hay evidencia suficiente contra $H_0$).
        """)
    with ph2:
        st.markdown(r"""
        * **Matriz de Errores de Decisión:**
          * **Error Tipo I ($\alpha$):** Rechazar $H_0$ cuando en realidad es verdadera (*falso positivo*). Se controla fijando $\alpha$ (ej. $0.05$).
          * **Error Tipo II ($\beta$):** No rechazar $H_0$ cuando en realidad es falsa (*falso negativo*).
          * **Potencia Estadística ($1 - \beta$):** Probabilidad de detectar correctamente un efecto real cuando existe.
        * **Supuesto de Normalidad (Shapiro-Wilk):**
          * Antes de elegir entre prueba **paramétrica** o **no paramétrica**, se evalúa $H_0$: *Los datos siguen una distribución normal*. Si $p \le 0.05$, se prefieren pruebas no paramétricas basadas en medianas y rangos.
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 3: TABLA MAESTRA DE PRUEBAS PARAMÉTRICAS VS. NO PARAMÉTRICAS
    # ==========================================================================
    st.subheader("3. Pruebas Paramétricas vs. No Paramétricas (Guía de Selección)")
    tabla_guia = pd.DataFrame({
        "Diseño del Estudio": [
            "1 Muestra vs. Valor de referencia (μ₀)",
            "2 Muestras Independientes (Grupos distintos)",
            "2 Muestras Pareadas (Antes vs. Después)"
        ],
        "Prueba Paramétrica (Normalidad / Medias)": [
            "t de Student de 1 muestra: t = (x̄ - μ₀) / (s / √n)",
            "t de Student (Student / Welch): compara μ₁ vs. μ₂",
            "t de Student Pareada: evalúa diferencia media d̄ = 0"
        ],
        "Alternativa No Paramétrica (Sin Normalidad / Medianas)": [
            "Prueba de Wilcoxon de 1 muestra (rangos con signo)",
            "U de Mann-Whitney (suma de rangos independientes)",
            "Prueba de Rangos con Signo de Wilcoxon pareada"
        ]
    })
    st.table(tabla_guia)


def _vista_ejemplo():
    st.header("Ejemplos Resueltos Paso a Paso (3 Niveles por Tema)")

    tema = st.radio(
        "Seleccione el bloque temático:",
        [
            "1. Intervalos de Confianza (3 Niveles)",
            "2. Pruebas de Hipótesis para 1 Muestra (3 Niveles)",
            "3. Comparación de 2 Muestras: Independientes y Pareadas (3 Niveles)"
        ],
        horizontal=True
    )

    if tema == "1. Intervalos de Confianza (3 Niveles)":
        st.success("**Nivel 1 (Básico) — IC del 95% para la Media con $\sigma$ conocida ($Z$):**")
        st.markdown(r"""
        **Enunciado:** El puntaje de una prueba tiene $\sigma = 15$. En una muestra de $n = 36$ estudiantes se obtuvo $\bar{x} = 72$. Construya el IC del $95\%$ ($z_{0.025} = 1.96$):
        $$IC_{95\%} = 72 \pm 1.96 \cdot \frac{15}{\sqrt{36}} = 72 \pm 1.96(2.5) = 72 \pm 4.90 = \mathbf{[67.10,\; 76.90]}$$
        * **Interpretación:** Con un $95\%$ de confianza, la media poblacional $\mu$ se encuentra entre $67.10$ y $76.90$ puntos.
        """)

        st.info("**Nivel 2 (Intermedio) — IC del 95% para la Media con $\sigma$ desconocida ($t$-Student):**")
        st.markdown(r"""
        **Enunciado:** En una muestra de $n = 16$ baterías, la duración media fue $\bar{x} = 42.5$ horas con desviación muestral $s = 4.0$ horas. Con $gl = 16 - 1 = 15$, el valor crítico bilateral es $t_{0.025,\,15} = 2.131$:
        $$IC_{95\%} = 42.5 \pm 2.131 \cdot \frac{4.0}{\sqrt{16}} = 42.5 \pm 2.131(1.0) = \mathbf{[40.37,\; 44.63\text{ horas}]}$$
        """)

        st.warning("**Nivel 3 (Avanzado) — IC para Proporción y Cálculo del Tamaño de Muestra Mínimo ($n$):**")
        st.markdown(r"""
        **Enunciado:** En una encuesta a $n = 400$ ciudadanos, $240$ aprueban una medida ($\hat{p} = \frac{240}{400} = 0.60$).
        1. **IC del 95%:** $0.60 \pm 1.96\sqrt{\frac{0.60(0.40)}{400}} = 0.60 \pm 1.96(0.0245) = 0.60 \pm 0.048 = \mathbf{[55.2\%,\; 64.8\%]}$.
        2. **¿Qué tamaño de muestra $n$ se necesita para reducir el margen de error a $E = 0.03$ ($3\%$) al $95\%$?**
           $$n = \frac{z_{\alpha/2}^2 \cdot \hat{p}(1 - \hat{p})}{E^2} = \frac{(1.96)^2 (0.60)(0.40)}{(0.03)^2} = \frac{0.921984}{0.0009} = 1024.4 \implies \mathbf{n = 1.025\text{ personas}}$$
        """)

    elif tema == "2. Pruebas de Hipótesis para 1 Muestra (3 Niveles)":
        st.success("**Nivel 1 (Básico) — Prueba $Z$ Unilateral Derecha:**")
        st.markdown(r"""
        Un fabricante asegura que sus bombillos duran $\mu_0 = 1.000$ h ($\sigma = 80$). Una muestra de $n = 64$ da $\bar{x} = 1.022$ h. Con $\alpha = 0.05$ ($z_{\text{crítico}} = +1.645$), probar $H_0: \mu = 1000$ vs. $H_1: \mu > 1000$:
        $$z_{\text{calc}} = \frac{1022 - 1000}{80 / \sqrt{64}} = \frac{22}{10} = \mathbf{+2.20} > 1.645 \quad (p\text{-valor} = 0.0139 < 0.05)$$
        * **Decisión:** Se **rechaza $H_0$**. Hay evidencia estadística de que la duración media supera las $1.000$ horas.
        """)

        st.info("**Nivel 2 (Intermedio) — Prueba $t$ Bilateral ($\sigma$ desconocida):**")
        st.markdown(r"""
        El peso nominal de un paquete es $\mu_0 = 500$ g. Se pesan $n = 25$ paquetes obteniendo $\bar{x} = 496.4$ g y $s = 7.5$ g. Probar $H_0: \mu = 500$ vs. $H_1: \mu \neq 500$ con $\alpha = 0.05$ ($gl = 24 \implies t_{\text{crítico}} = \pm 2.064$):
        $$t_{\text{calc}} = \frac{496.4 - 500}{7.5 / \sqrt{25}} = \frac{-3.6}{1.5} = \mathbf{-2.40}$$
        * Como $|-2.40| > 2.064$ ($p\text{-valor} = 0.0245 < 0.05$), **se rechaza $H_0$**: la máquina está descalibrada.
        """)

        st.warning("**Nivel 3 (Avanzado) — Prueba de Hipótesis para una Proporción:**")
        st.markdown(r"""
        Históricamente la deserción en un curso era $p_0 = 0.25$. Tras implementar tutorías, de $n = 200$ estudiantes desertaron $36$ ($\hat{p} = 0.18$). Probar si la deserción disminuyó ($H_1: p < 0.25$) con $\alpha = 0.01$ ($z_{\text{crítico}} = -2.326$):
        $$z_{\text{calc}} = \frac{0.18 - 0.25}{\sqrt{\frac{0.25(0.75)}{200}}} = \frac{-0.07}{0.03062} = \mathbf{-2.286}$$
        * Como $-2.286 > -2.326$ ($p\text{-valor} = 0.0111 > 0.01$), **no se rechaza $H_0$ al nivel del $1\%$** (aunque sí sería significativa al $5\%$).
        """)

    else:
        st.success("**Nivel 1 (Básico) — Comparación de 2 Muestras Independientes ($t$ de Welch):**")
        st.markdown(r"""
        Se compara la nota promedio entre **Aula Invertida** ($n_1 = 30, \bar{x}_1 = 4.10, s_1 = 0.45$) y **Clase Magistral** ($n_2 = 30, \bar{x}_2 = 3.65, s_2 = 0.50$). Probar $H_0: \mu_1 = \mu_2$ vs. $H_1: \mu_1 \neq \mu_2$ ($\alpha = 0.05$):
        $$t = \frac{4.10 - 3.65}{\sqrt{\frac{0.45^2}{30} + \frac{0.50^2}{30}}} = \frac{0.45}{\sqrt{0.00675 + 0.00833}} = \frac{0.45}{0.1228} = \mathbf{+3.66} \quad (p < 0.001)$$
        * **Decisión:** Se rechaza $H_0$. Existe una diferencia significativa a favor del Aula Invertida.
        """)

        st.info("**Nivel 2 (Intermedio) — Muestras Pareadas (Antes vs. Después):**")
        st.markdown(r"""
        A $n = 10$ estudiantes se les mide la nota antes y después de un taller. Las diferencias $d_i = \text{Post} - \text{Pre}$ tienen media $\bar{d} = +0.55$ y desviación $s_d = 0.42$. Probar $H_0: \mu_d = 0$ vs. $H_1: \mu_d > 0$ ($\alpha = 0.05, gl = 9 \implies t_{\text{crít}} = 1.833$):
        $$t = \frac{\bar{d} - 0}{s_d / \sqrt{n}} = \frac{0.55}{0.42 / \sqrt{10}} = \frac{0.55}{0.1328} = \mathbf{+4.14} > 1.833 \implies \textbf{Mejora significativa.}$$
        """)

        st.warning("**Nivel 3 (Avanzado) — Decisión Paramétrica vs. No Paramétrica (Mann-Whitney):**")
        st.markdown(r"""
        Cuando una variable como **tiempo de espera o ingresos** presenta fuerte asimetría y valores atípicos ($p_{\text{Shapiro}} < 0.05$), la media se distorsiona. En ese caso se aplica la prueba **U de Mann-Whitney**, que ordena todas las observaciones conjuntamente de menor a mayor y compara las sumas de rangos ($R_1, R_2$) para evaluar si las distribuciones de ambos grupos difieren.
        """)


def _vista_practica(df: pd.DataFrame):
    cols_num = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_cat = df.select_dtypes(exclude=[np.number]).columns.tolist()

    sub1, sub2, sub3 = st.tabs([
        "📏 1. Intervalos de Confianza y Prueba de 1 Muestra",
        "⚖️ 2. Comparación de 2 Muestras Independientes (t-Welch & Mann-Whitney)",
        "🔄 3. Muestras Pareadas: Antes vs. Después (t-Pareada & Wilcoxon)"
    ])

    # ==========================================================================
    # SUBPESTAÑA 1: IC Y PRUEBA DE 1 MUESTRA
    # ==========================================================================
    with sub1:
        if not cols_num:
            st.warning("La tabla activa no contiene columnas numéricas.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            var_1 = c1.selectbox("Variable numérica:", cols_num, key="inf_v1")
            mu_0 = c2.number_input("Valor hipotético de referencia (μ₀):", value=float(round(df[var_1].mean(), 2)))
            confianza = c3.selectbox("Nivel de confianza:", [0.90, 0.95, 0.99], index=1)
            alt_1 = c4.selectbox("Hipótesis alternativa (H₁):", ["two-sided (μ ≠ μ₀)", "greater (μ > μ₀)", "less (μ < μ₀)"])

            serie = df[var_1].dropna()
            n = len(serie)
            if n >= 3:
                alfa = 1.0 - confianza
                alt_code = alt_1.split()[0]
                media_m = float(serie.mean())
                std_m = float(serie.std(ddof=1))
                sem = std_m / math.sqrt(n)
                ic_low, ic_high = stats.t.interval(confianza, df=n - 1, loc=media_m, scale=sem)

                t_stat, p_val_t = stats.ttest_1samp(serie, popmean=mu_0, alternative=alt_code)
                shapiro_stat, p_shapiro = stats.shapiro(serie[:5000])
                decision = (
                    "Se rechaza H0; la media difiere del valor de referencia."
                    if p_val_t <= alfa
                    else "No se rechaza H0; no hay evidencia suficiente de diferencia."
                )
                registrar_resultado_analisis(
                    "m3_inf",
                    "Inferencia de una muestra",
                    {
                        "Variable": var_1,
                        "n": n,
                        "Media": f"{media_m:.4f}",
                        f"IC {int(confianza * 100)}%": f"[{ic_low:.4f}, {ic_high:.4f}]",
                        "t": f"{t_stat:.4f}",
                        "P-valor": f"{p_val_t:.6g}",
                        "P-valor Shapiro-Wilk": f"{p_shapiro:.6g}",
                        "Alfa": alfa
                    },
                    decision
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Media muestral (x̄)", f"{media_m:.4f}")
                m2.metric(f"IC {int(confianza*100)}%", f"[{ic_low:.3f}, {ic_high:.3f}]")
                m3.metric("Estadístico t / P-valor", f"t = {t_stat:.3f} | p = {p_val_t:.4g}")
                m4.metric("Normalidad Shapiro-Wilk", f"p = {p_shapiro:.4g}")
                if p_shapiro < alfa and n < 30:
                    st.warning(
                        "La muestra es pequeña y Shapiro-Wilk sugiere desviación de normalidad. "
                        "Revise el gráfico de los datos y considere un método robusto/no paramétrico; "
                        "la prueba no debe elegirse automáticamente solo por un p-valor."
                    )

                if p_val_t <= alfa:
                    st.success(f"✅ **Decisión (α = {alfa:.2f}):** Como $p = {p_val_t:.4g} \\le {alfa:.2f}$, **se rechaza $H_0$**. La media difiere significativamente de $\\mu_0 = {mu_0}$.")
                else:
                    st.info(f"ℹ️ **Decisión (α = {alfa:.2f}):** Como $p = {p_val_t:.4g} > {alfa:.2f}$, **no se rechaza $H_0$**.")

    # ==========================================================================
    # SUBPESTAÑA 2: 2 MUESTRAS INDEPENDIENTES
    # ==========================================================================
    with sub2:
        if not cols_num or not cols_cat:
            st.warning("Se requiere al menos una variable numérica y una variable categórica de agrupación.")
        else:
            c1, c2 = st.columns(2)
            vy = c1.selectbox("Variable numérica a comparar:", cols_num, key="inf2_y")
            vg = c2.selectbox("Variable categórica (grupos):", cols_cat, key="inf2_g")

            categorias = df[vg].dropna().unique().tolist()
            if len(categorias) < 2:
                st.warning("La variable seleccionada tiene menos de 2 categorías.")
            else:
                g1_col, g2_col, alfa_col = st.columns(3)
                g1 = g1_col.selectbox("Grupo 1:", categorias, index=0, key="inf2_g1")
                g2 = g2_col.selectbox("Grupo 2:", [c for c in categorias if c != g1], index=0, key="inf2_g2")
                alfa2 = alfa_col.selectbox("Nivel α:", [0.10, 0.05, 0.01], index=1, key="inf2_a")

                s1 = df[df[vg] == g1][vy].dropna()
                s2 = df[df[vg] == g2][vy].dropna()

                if len(s1) >= 2 and len(s2) >= 2:
                    t_stat, p_t = stats.ttest_ind(s1, s2, equal_var=False)
                    u_stat, p_u = stats.mannwhitneyu(s1, s2, alternative='two-sided')
                    _, p_norm1 = stats.shapiro(s1[:5000])
                    _, p_norm2 = stats.shapiro(s2[:5000])
                    registrar_resultado_analisis(
                        "m3_inf",
                        f"Comparación independiente: {vy} por {vg}",
                        {
                            "Grupos": f"{g1} (n={len(s1)}) vs. {g2} (n={len(s2)})",
                            "Media grupo 1": f"{s1.mean():.4f}",
                            "Media grupo 2": f"{s2.mean():.4f}",
                            "t de Welch": f"{t_stat:.4f}",
                            "P-valor Welch": f"{p_t:.6g}",
                            "U Mann-Whitney": f"{u_stat:.4f}",
                            "P-valor Mann-Whitney": f"{p_u:.6g}",
                            "Alfa": alfa2
                        },
                        (
                            "Welch indica diferencia estadísticamente significativa."
                            if p_t <= alfa2
                            else "Welch no detecta diferencia estadísticamente significativa."
                        )
                    )

                    res_df = pd.DataFrame({
                        "Grupo": [str(g1), str(g2)],
                        "n": [len(s1), len(s2)],
                        "Media": [round(s1.mean(), 4), round(s2.mean(), 4)],
                        "Desv. Estándar": [round(s1.std(ddof=1), 4), round(s2.std(ddof=1), 4)],
                        "Mediana": [round(s1.median(), 4), round(s2.median(), 4)],
                        "IQR": [round(s1.quantile(0.75) - s1.quantile(0.25), 4), round(s2.quantile(0.75) - s2.quantile(0.25), 4)],
                        "P-valor Shapiro": [round(p_norm1, 4), round(p_norm2, 4)]
                    })
                    st.dataframe(res_df, use_container_width=True, hide_index=True)

                    col_p1, col_p2 = st.columns(2)
                    with col_p1:
                        st.markdown("**Prueba Paramétrica (t de Welch):**")
                        st.metric("t-estadístico / P-valor", f"t = {t_stat:.4f} | p = {p_t:.4g}")
                        if p_t <= alfa2:
                            st.success(f"Rechaza $H_0$: Medias significativamente diferentes ($p \\le {alfa2}$).")
                        else:
                            st.info(f"No rechaza $H_0$: Sin diferencia significativa en medias ($p > {alfa2}$).")

                    with col_p2:
                        st.markdown("**Prueba No Paramétrica (U de Mann-Whitney):**")
                        st.metric("U-estadístico / P-valor", f"U = {u_stat:.1f} | p = {p_u:.4g}")
                        if p_u <= alfa2:
                            st.success(f"Rechaza $H_0$: Distribuciones/medianas diferentes ($p \\le {alfa2}$).")
                        else:
                            st.info(f"No rechaza $H_0$: Sin diferencia significativa ($p > {alfa2}$).")

    # ==========================================================================
    # SUBPESTAÑA 3: MUESTRAS PAREADAS (ANTES VS. DESPUÉS)
    # ==========================================================================
    with sub3:
        if len(cols_num) < 2:
            st.warning("Se requieren al menos dos columnas numéricas pareadas (ej. Nota_Pretest y Nota_Postest).")
        else:
            c1, c2, c3 = st.columns(3)
            v_pre = c1.selectbox("Medición 1 (Antes / Pretest):", cols_num, index=0, key="par_pre")
            v_post = c2.selectbox("Medición 2 (Después / Postest):", [c for c in cols_num if c != v_pre], index=0, key="par_post")
            alfa3 = c3.selectbox("Nivel α:", [0.10, 0.05, 0.01], index=1, key="par_a")

            pares = df[[v_pre, v_post]].dropna()
            if len(pares) >= 3:
                dif = pares[v_post] - pares[v_pre]
                t_par, p_tpar = stats.ttest_rel(pares[v_post], pares[v_pre])
                w_stat, p_wilc = stats.wilcoxon(dif)
                registrar_resultado_analisis(
                    "m3_inf",
                    f"Comparación pareada: {v_post} frente a {v_pre}",
                    {
                        "Pares válidos": len(pares),
                        "Diferencia media": f"{dif.mean():.4f}",
                        "t pareada": f"{t_par:.4f}",
                        "P-valor t pareada": f"{p_tpar:.6g}",
                        "W Wilcoxon": f"{w_stat:.4f}",
                        "P-valor Wilcoxon": f"{p_wilc:.6g}",
                        "Alfa": alfa3
                    },
                    (
                        "La prueba t pareada indica un cambio estadísticamente significativo."
                        if p_tpar <= alfa3
                        else "La prueba t pareada no detecta un cambio estadísticamente significativo."
                    )
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Pares válidos (n)", len(pares))
                m2.metric("Diferencia Media (Post - Pre)", f"{dif.mean():+.4f}")
                m3.metric("t-Pareada (P-valor)", f"t = {t_par:.3f} | p = {p_tpar:.4g}")
                m4.metric("Wilcoxon Pareado (P-valor)", f"W = {w_stat:.1f} | p = {p_wilc:.4g}")

                fig, ax = plt.subplots(figsize=(8.5, 3.6))
                ax.hist(dif, bins=12, color='#4c78a8', edgecolor='black', alpha=0.8)
                ax.axvline(0, color='black', linestyle='-', lw=1.5, label='Sin cambio (d = 0)')
                ax.axvline(dif.mean(), color='#e45756', linestyle='--', lw=2, label=f'Cambio promedio = {dif.mean():+.3f}')
                ax.set_title(f"Distribución de las Diferencias Pareadas ({v_post} - {v_pre})")
                ax.set_xlabel("Diferencia (d)")
                ax.set_ylabel("Frecuencia")
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.3)
                st.pyplot(fig)


def mostrar_modulo_inferencia(df: pd.DataFrame):
    st.title("⚖️ Módulo 3: Inferencia Estadística, Intervalos y Pruebas de Hipótesis")
    renderizar_flujo_pedagogico(
        clave_modulo="m3_inf",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Construir y interpretar intervalos de confianza.",
            "Plantear hipótesis nula y alternativa.",
            "Elegir una prueba compatible con el diseño y el tipo de datos.",
            "Distinguir significancia estadística de importancia práctica."
        ],
        errores_comunes=[
            "Interpretar el valor p como la probabilidad de que la hipótesis nula sea verdadera.",
            "No verificar los supuestos antes de ejecutar una prueba.",
            "Ignorar el intervalo de confianza y solo mirar si el valor p es significativo.",
            "Aceptar la hipótesis nula como verdadera porque no se rechazó."
        ]
    )