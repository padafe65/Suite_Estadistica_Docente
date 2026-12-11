import math
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico
from utils.intervalos_confianza import (
    intervalo_diferencia_medias,
    intervalo_media,
    intervalo_proporcion,
    intervalo_razon_varianzas,
    intervalo_varianza,
)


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
        r"La **inferencia estadística** permite extraer conclusiones válidas sobre una **población** "
        r"(parámetros $\mu, \sigma^2, p$) a partir de una **muestra aleatoria** (estadísticos $\bar{x}, s^2, \hat{p}$), "
        r"cuantificando el margen de error y el riesgo de decisión."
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
        * Se usa cuando se conoce la desviación poblacional $\sigma$; requiere población normal o una muestra suficientemente grande.
        * Si $\sigma$ es desconocida, se estima con $s$ y se usa $t$; con muestras grandes, $t$ se aproxima a $Z$.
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
        * Para muestras pequeñas o proporciones cercanas a 0 o 1, se prefiere Wilson sobre esta aproximación Wald.
        """)

    with st.expander("Más parámetros: varianza, diferencia de medias y razón de varianzas"):
        st.markdown(r"""
        * **Varianza poblacional ($\chi^2$):** si la población es normal,
          $$IC_{\sigma^2}=\left[\frac{(n-1)s^2}{\chi^2_{1-\alpha/2,\;n-1}},
          \frac{(n-1)s^2}{\chi^2_{\alpha/2,\;n-1}}\right].$$
        * **Diferencia de medias independientes (Welch):** estima $\bar{x}_1-\bar{x}_2$ con
          $SE=\sqrt{s_1^2/n_1+s_2^2/n_2}$ y grados de libertad aproximados de Welch.
        * **Razón de varianzas ($F$):** estima $s_1^2/s_2^2$; el intervalo se obtiene invirtiendo los cuantiles
          $F_{\alpha/2,\;n_1-1,\;n_2-1}$ y $F_{1-\alpha/2,\;n_1-1,\;n_2-1}$.

        **Ejemplo de lectura:** si el IC para $\mu_1-\mu_2$ es $[0.4,\,2.1]$, todos sus valores son positivos,
        por lo que los datos son compatibles con una media mayor en el grupo 1 al nivel de confianza elegido.
        Si un IC para $\sigma_1^2/\sigma_2^2$ contiene 1, la igualdad de varianzas sigue siendo plausible.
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
        st.success(r"**Nivel 1 (Básico) — IC del 95% para la Media con $\sigma$ conocida ($Z$):**")
        st.markdown(r"""
        **Enunciado:** El puntaje de una prueba tiene $\sigma = 15$. En una muestra de $n = 36$ estudiantes se obtuvo $\bar{x} = 72$. Construya el IC del $95\%$ ($z_{0.025} = 1.96$):
        $$IC_{95\%} = 72 \pm 1.96 \cdot \frac{15}{\sqrt{36}} = 72 \pm 1.96(2.5) = 72 \pm 4.90 = \mathbf{[67.10,\; 76.90]}$$
        * **Interpretación:** Con un $95\%$ de confianza, la media poblacional $\mu$ se encuentra entre $67.10$ y $76.90$ puntos.
        """)

        st.info(r"**Nivel 2 (Intermedio) — IC del 95% para la Media con $\sigma$ desconocida ($t$-Student):**")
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

        st.info(r"**Nivel 2 (Intermedio) — Prueba $t$ Bilateral ($\sigma$ desconocida):**")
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


def _leer_datos_manuales(texto: str) -> np.ndarray:
    tokens = [token for token in re.split(r"[\s,;]+", texto.strip()) if token]
    try:
        valores = np.asarray([float(token) for token in tokens], dtype=float)
    except ValueError as exc:
        raise ValueError("Use únicamente números separados por coma, espacio o salto de línea.") from exc
    if not len(valores) or not np.isfinite(valores).all():
        raise ValueError("Ingrese al menos un número finito.")
    return valores


def _p_valor_contraste(distribucion, estadistico: float, alternativa: str) -> float:
    if alternativa == "greater":
        return float(distribucion.sf(estadistico))
    if alternativa == "less":
        return float(distribucion.cdf(estadistico))
    return float(min(1.0, 2 * min(distribucion.cdf(estadistico), distribucion.sf(estadistico))))


def _grafico_contraste(distribucion, estadistico: float, alfa: float, alternativa: str, titulo: str):
    if alternativa == "two-sided":
        limites = [float(distribucion.ppf(alfa / 2)), float(distribucion.ppf(1 - alfa / 2))]
    elif alternativa == "less":
        limites = [float(distribucion.ppf(alfa))]
    else:
        limites = [float(distribucion.ppf(1 - alfa))]

    minimo = min(float(distribucion.ppf(0.001)), estadistico, *limites)
    maximo = max(float(distribucion.ppf(0.999)), estadistico, *limites)
    ancho = maximo - minimo
    minimo -= ancho * 0.05
    maximo += ancho * 0.05
    x = np.linspace(minimo, maximo, 500)
    y = distribucion.pdf(x)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(x, y, color="#1b365d", lw=2, label=titulo)
    if alternativa == "two-sided":
        regiones = [(minimo, limites[0]), (limites[1], maximo)]
    elif alternativa == "less":
        regiones = [(minimo, limites[0])]
    else:
        regiones = [(limites[0], maximo)]
    for inferior, superior in regiones:
        mask = (x >= inferior) & (x <= superior)
        ax.fill_between(x[mask], y[mask], color="#e45756", alpha=0.35, label="Región crítica" if inferior == regiones[0][0] else None)
    for i, limite in enumerate(limites):
        ax.axvline(limite, color="#e45756", linestyle="--", label=f"Crítico = {limite:.3f}" if i == 0 else None)
    ax.axvline(estadistico, color="#2ca02c", lw=2, label=f"Calculado = {estadistico:.3f}")
    ax.set_title(titulo)
    ax.set_xlabel("Estadístico bajo H₀")
    ax.set_ylabel("Densidad")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _vista_pruebas_manuales():
    st.subheader("Pruebas de hipótesis con ingreso manual")
    tipo = st.selectbox(
        "Prueba:",
        [
            "Media de una muestra (Z o t)",
            "Proporción de una muestra (Z)",
            "Varianza de una muestra (χ²)",
            "Dos medias independientes (t de Welch)",
            "Razón de dos varianzas (F)",
        ],
        key="prueba_manual_tipo"
    )
    alfa = st.select_slider(
        "Nivel de significancia (α):",
        options=[0.10, 0.05, 0.01],
        value=0.05,
        key="prueba_manual_alfa"
    )
    alternativa_etiqueta = st.selectbox(
        "Hipótesis alternativa:",
        ["Bilateral (≠)", "Cola derecha (>)", "Cola izquierda (<)"],
        key="prueba_manual_alternativa"
    )
    alternativa = {
        "Bilateral (≠)": "two-sided",
        "Cola derecha (>)": "greater",
        "Cola izquierda (<)": "less",
    }[alternativa_etiqueta]

    try:
        if tipo.startswith("Media"):
            datos = _leer_datos_manuales(st.text_area(
                "Observaciones de la muestra:",
                value="12, 15, 16, 18, 19, 20",
                key="prueba_manual_media_datos"
            ))
            media_0 = st.number_input("Media hipotética (μ₀):", value=15.0, key="prueba_manual_media_0")
            usar_z = st.checkbox("Conozco σ poblacional; usar Z", key="prueba_manual_media_z")
            media = float(np.mean(datos))
            if usar_z:
                sigma = st.number_input("Desviación poblacional (σ):", min_value=0.000001, value=2.0, key="prueba_manual_media_sigma")
                error = sigma / np.sqrt(len(datos))
                estadistico = (media - media_0) / error
                distribucion = stats.norm()
                nombre = "Z"
                formula = f"$Z=(\\bar{{x}}-\\mu_0)/(\\sigma/\\sqrt{{n}})=({media:.4f}-{media_0:.4f})/({sigma:.4f}/\\sqrt{{{len(datos)}}})={estadistico:.4f}$."
            else:
                if len(datos) < 2:
                    raise ValueError("La prueba t requiere al menos dos observaciones.")
                error = float(np.std(datos, ddof=1) / np.sqrt(len(datos)))
                if error == 0:
                    raise ValueError("La muestra no presenta variación; no se puede calcular el estadístico t.")
                gl = len(datos) - 1
                estadistico = (media - media_0) / error
                distribucion = stats.t(df=gl)
                nombre = f"t de Student (gl={gl})"
                formula = f"$t=(\\bar{{x}}-\\mu_0)/(s/\\sqrt{{n}})=({media:.4f}-{media_0:.4f})/{error:.4f}={estadistico:.4f}$; $gl={gl}$."
        elif tipo.startswith("Proporción"):
            columnas = st.columns(2)
            n = int(columnas[0].number_input("Tamaño muestral (n):", min_value=1, value=40, key="prueba_manual_prop_n"))
            exitos = int(columnas[1].number_input("Éxitos:", min_value=0, max_value=n, value=min(24, n), key="prueba_manual_prop_x"))
            p_0 = st.number_input("Proporción hipotética (p₀):", min_value=0.000001, max_value=0.999999, value=0.5, key="prueba_manual_prop_0")
            error = float(np.sqrt(p_0 * (1 - p_0) / n))
            estimacion = exitos / n
            estadistico = (estimacion - p_0) / error
            distribucion = stats.norm()
            nombre = "Z para proporción"
            formula = f"$\\hat{{p}}={exitos}/{n}={estimacion:.4f}$; $Z=(\\hat{{p}}-p_0)/\\sqrt{{p_0(1-p_0)/n}}={estadistico:.4f}$."
            if n * p_0 < 5 or n * (1 - p_0) < 5:
                st.warning("La aproximación normal puede ser débil: bajo H₀ se esperan menos de 5 éxitos o fracasos.")
        elif tipo.startswith("Varianza"):
            datos = _leer_datos_manuales(st.text_area(
                "Observaciones de la muestra:",
                value="12, 15, 16, 18, 19, 20",
                key="prueba_manual_var_datos"
            ))
            if len(datos) < 2:
                raise ValueError("La prueba de varianza requiere al menos dos observaciones.")
            st.warning("La prueba χ² para una varianza supone una muestra aleatoria de una población normal.")
            varianza_0 = st.number_input("Varianza hipotética (σ₀²):", min_value=0.000001, value=4.0, key="prueba_manual_var_0")
            gl = len(datos) - 1
            varianza = float(np.var(datos, ddof=1))
            estadistico = gl * varianza / varianza_0
            distribucion = stats.chi2(df=gl)
            nombre = f"χ² (gl={gl})"
            formula = f"$\\chi^2=(n-1)s^2/\\sigma_0^2={gl}({varianza:.4f})/{varianza_0:.4f}={estadistico:.4f}$."
        else:
            c1, c2 = st.columns(2)
            grupo_1 = _leer_datos_manuales(c1.text_area("Datos del grupo 1:", value="12, 15, 16, 18, 19", key="prueba_manual_g1"))
            grupo_2 = _leer_datos_manuales(c2.text_area("Datos del grupo 2:", value="10, 11, 13, 14, 15", key="prueba_manual_g2"))
            if tipo.startswith("Dos medias"):
                mu_dif_0 = st.number_input("Diferencia hipotética (μ₁ − μ₂):", value=0.0, key="prueba_manual_dif_0")
                intervalo = intervalo_diferencia_medias(grupo_1, grupo_2, 1 - alfa)
                estadistico = (intervalo["estimacion"] - mu_dif_0) / intervalo["error"]
                distribucion = stats.t(df=intervalo["gl"])
                nombre = f"t de Welch (gl≈{intervalo['gl']:.2f})"
                formula = f"$t=((\\bar{{x}}_1-\\bar{{x}}_2)-\\Delta_0)/SE=({intervalo['estimacion']:.4f}-{mu_dif_0:.4f})/{intervalo['error']:.4f}={estadistico:.4f}$."
            else:
                razon_0 = st.number_input("Razón hipotética (σ₁² / σ₂²):", min_value=0.000001, value=1.0, key="prueba_manual_razon_0")
                var_1 = float(np.var(grupo_1, ddof=1))
                var_2 = float(np.var(grupo_2, ddof=1))
                if var_1 == 0 or var_2 == 0:
                    raise ValueError("La prueba F requiere varianzas muestrales positivas.")
                gl_1, gl_2 = len(grupo_1) - 1, len(grupo_2) - 1
                estadistico = (var_1 / var_2) / razon_0
                distribucion = stats.f(gl_1, gl_2)
                nombre = f"F de Fisher (gl₁={gl_1}, gl₂={gl_2})"
                formula = f"$F=(s_1^2/s_2^2)/(\\sigma_1^2/\\sigma_2^2)_0=({var_1:.4f}/{var_2:.4f})/{razon_0:.4f}={estadistico:.4f}$."
                st.warning("La prueba F clásica supone muestras independientes de poblaciones normales; es sensible a la falta de normalidad.")
    except ValueError as exc:
        st.error(str(exc))
        return

    p_valor = _p_valor_contraste(distribucion, float(estadistico), alternativa)
    rechaza = p_valor <= alfa
    decision = "Se rechaza H₀" if rechaza else "No se rechaza H₀"
    st.markdown(f"**Distribución de referencia:** {nombre}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Estadístico calculado", f"{estadistico:.4f}")
    m2.metric("P-valor", f"{p_valor:.6g}")
    m3.metric("Decisión", decision)
    st.markdown(f"**Desarrollo:** {formula}")
    st.markdown(
        f"Con $α={alfa}$, p-valor {'≤' if rechaza else '>'} α; "
        f"por tanto, **{decision}** para la hipótesis nula. "
        "La conclusión estadística no reemplaza la revisión del diseño y sus supuestos."
    )
    _grafico_contraste(distribucion, float(estadistico), alfa, alternativa, f"{nombre}: región crítica")
    registrar_resultado_analisis(
        "m3_inf",
        f"Prueba manual: {nombre}",
        {"Estadístico": f"{estadistico:.4f}", "P-valor": f"{p_valor:.6g}", "Alfa": alfa},
        decision
    )


def _vista_intervalos_manuales():
    st.subheader("Intervalos de confianza con datos ingresados en clase")
    st.caption(
        "Elija el parámetro y la distribución de referencia. Puede pegar cualquier cantidad "
        "de observaciones; n se obtiene automáticamente. Use punto para los decimales."
    )
    modo = st.radio(
        "Análisis manual:",
        ["Construir intervalo de confianza", "Realizar prueba de hipótesis"],
        horizontal=True,
        key="modo_inferencia_manual"
    )
    if modo == "Realizar prueba de hipótesis":
        _vista_pruebas_manuales()
        return

    tipo = st.selectbox(
        "Parámetro / método:",
        [
            "Media con σ poblacional conocida (Z)",
            "Media con σ desconocida (t de Student)",
            "Proporción poblacional (Z, intervalo de Wilson)",
            "Varianza poblacional (χ²)",
            "Diferencia de dos medias independientes (t de Welch)",
            "Razón de dos varianzas (F de Fisher)",
        ],
        key="ic_manual_tipo"
    )
    nivel = st.select_slider(
        "Nivel de confianza:",
        options=[0.90, 0.95, 0.99],
        value=0.95,
        key="ic_manual_nivel"
    )

    resultado = None
    try:
        if tipo.startswith("Media con σ poblacional conocida"):
            datos = _leer_datos_manuales(st.text_area(
                "Observaciones de la muestra:",
                value="12, 15, 16, 18, 19, 20",
                key="ic_manual_datos_z"
            ))
            sigma = st.number_input(
                "Desviación estándar poblacional conocida (σ):",
                min_value=0.000001,
                value=2.0,
                step=0.5,
                key="ic_manual_sigma"
            )
            resultado = intervalo_media(datos, nivel, sigma_conocida=sigma)
            pasos = (
                f"1. Tamaño muestral: $n={resultado['n']}$; media: "
                f"$\\bar{{x}}={resultado['estimacion']:.4f}$.\n\n"
                f"2. Error estándar: $SE=\\sigma/\\sqrt{{n}}={sigma:.4f}/"
                f"\\sqrt{{{resultado['n']}}}={resultado['error']:.4f}$.\n\n"
                f"3. Valor crítico: $z_{{\\alpha/2}}={resultado['critico']:.4f}$.\n\n"
                f"4. $IC={resultado['estimacion']:.4f} \\pm "
                f"{resultado['critico']:.4f}({resultado['error']:.4f})="
                f"[{resultado['inferior']:.4f}, {resultado['superior']:.4f}]$."
            )
        elif tipo.startswith("Media con σ desconocida"):
            datos = _leer_datos_manuales(st.text_area(
                "Observaciones de la muestra:",
                value="12, 15, 16, 18, 19, 20",
                key="ic_manual_datos_t"
            ))
            resultado = intervalo_media(datos, nivel)
            desviacion = float(np.std(datos, ddof=1))
            pasos = (
                f"1. $n={resultado['n']}$, $\\bar{{x}}={resultado['estimacion']:.4f}$ y "
                f"$s={desviacion:.4f}$.\n\n"
                f"2. $gl=n-1={resultado['gl']}$; "
                f"$SE=s/\\sqrt{{n}}={resultado['error']:.4f}$.\n\n"
                f"3. $t_{{\\alpha/2,{resultado['gl']}}}={resultado['critico']:.4f}$.\n\n"
                f"4. $IC={resultado['estimacion']:.4f} \\pm "
                f"{resultado['critico']:.4f}({resultado['error']:.4f})="
                f"[{resultado['inferior']:.4f}, {resultado['superior']:.4f}]$."
            )
        elif tipo.startswith("Proporción"):
            c_exitos, c_n = st.columns(2)
            n = int(c_n.number_input("Tamaño de muestra (n):", min_value=1, value=40, step=1, key="ic_manual_prop_n"))
            exitos = int(c_exitos.number_input(
                "Número de éxitos:",
                min_value=0,
                max_value=n,
                value=min(24, n),
                step=1,
                key="ic_manual_prop_x"
            ))
            resultado = intervalo_proporcion(exitos, n, nivel)
            pasos = (
                f"1. Proporción observada: $\\hat{{p}}={exitos}/{n}="
                f"{resultado['estimacion']:.4f}$.\n\n"
                f"2. Se usa el intervalo de Wilson, que mantiene sus límites entre 0 y 1 "
                f"y evita el comportamiento deficiente del intervalo Wald en muestras pequeñas.\n\n"
                f"3. Valor crítico normal: $z_{{\\alpha/2}}={resultado['critico']:.4f}$.\n\n"
                f"4. IC de Wilson: $[{resultado['inferior']:.4f}, "
                f"{resultado['superior']:.4f}]$ "
                f"({resultado['inferior']:.1%} a {resultado['superior']:.1%})."
            )
        elif tipo.startswith("Varianza"):
            datos = _leer_datos_manuales(st.text_area(
                "Observaciones de la muestra:",
                value="12, 15, 16, 18, 19, 20",
                key="ic_manual_datos_chi2"
            ))
            st.warning("El intervalo χ² para la varianza supone que la población original es normal.")
            resultado = intervalo_varianza(datos, nivel)
            pasos = (
                f"1. $n={resultado['n']}$, $gl=n-1={resultado['gl']}$ y "
                f"$s^2={resultado['estimacion']:.4f}$.\n\n"
                f"2. Bajo normalidad, $(n-1)s^2/\\sigma^2$ sigue una distribución "
                f"$\\chi^2_{{{resultado['gl']}}}$.\n\n"
                f"3. Al invertir sus cuantiles se obtiene "
                f"$IC_{{\\sigma^2}}=[{resultado['inferior']:.4f}, "
                f"{resultado['superior']:.4f}]$."
            )
        else:
            c1, c2 = st.columns(2)
            datos_1 = _leer_datos_manuales(c1.text_area(
                "Datos del grupo 1:",
                value="12, 15, 16, 18, 19",
                key="ic_manual_grupo_1"
            ))
            datos_2 = _leer_datos_manuales(c2.text_area(
                "Datos del grupo 2:",
                value="10, 11, 13, 14, 15",
                key="ic_manual_grupo_2"
            ))
            if tipo.startswith("Diferencia"):
                resultado = intervalo_diferencia_medias(datos_1, datos_2, nivel)
                pasos = (
                    f"1. Diferencia estimada: $\\bar{{x}}_1-\\bar{{x}}_2="
                    f"{resultado['estimacion']:.4f}$.\n\n"
                    f"2. Error estándar de Welch: $SE={resultado['error']:.4f}$; "
                    f"grados de libertad aproximados $gl={resultado['gl']:.2f}$.\n\n"
                    f"3. $t^*={resultado['critico']:.4f}$; "
                    f"$IC=[{resultado['inferior']:.4f}, {resultado['superior']:.4f}]$."
                )
            else:
                resultado = intervalo_razon_varianzas(datos_1, datos_2, nivel)
                pasos = (
                    f"1. Razón estimada: $s_1^2/s_2^2={resultado['estimacion']:.4f}$.\n\n"
                    f"2. Grados de libertad: $gl_1={resultado['gl'][0]}$, "
                    f"$gl_2={resultado['gl'][1]}$.\n\n"
                    f"3. Al invertir los cuantiles de $F_{{gl_1,gl_2}}$, "
                    f"$IC=[{resultado['inferior']:.4f}, {resultado['superior']:.4f}]$."
                )
    except ValueError as exc:
        st.error(str(exc))
        return

    st.markdown(f"**Distribución de referencia:** {resultado['distribucion']}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimación puntual", f"{resultado['estimacion']:.4f}")
    m2.metric(f"IC {nivel:.0%}", f"[{resultado['inferior']:.4f}, {resultado['superior']:.4f}]")
    m3.metric("Tamaño muestral", resultado["n"])
    with st.expander("Desarrollo del cálculo paso a paso", expanded=True):
        st.markdown(pasos)

    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.errorbar(
        resultado["estimacion"],
        0,
        xerr=[[
            resultado["estimacion"] - resultado["inferior"]
        ], [
            resultado["superior"] - resultado["estimacion"]
        ]],
        fmt="o",
        color="#1b365d",
        ecolor="#4c78a8",
        capsize=8,
        markersize=7
    )
    referencia = 0 if tipo.startswith("Diferencia") else 1 if tipo.startswith("Razón") else None
    if referencia is not None:
        ax.axvline(referencia, color="#999999", linestyle=":", label="Valor de referencia")
    ax.set_yticks([])
    ax.set_xlabel("Estimación y límites del intervalo")
    ax.set_title(f"Intervalo de confianza del {nivel:.0%} — {resultado['distribucion']}")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "La cobertura del intervalo depende de los supuestos del modelo. "
        "El procedimiento cubre los casos usuales Z, t, χ² y F; no existe un único intervalo "
        "válido para toda distribución posible."
    )


def _vista_practica(df: pd.DataFrame | None):
    cols_num = df.select_dtypes(include=[np.number]).columns.tolist() if df is not None else []
    cols_cat = df.select_dtypes(exclude=[np.number]).columns.tolist() if df is not None else []

    sub1, sub2, sub3, sub4 = st.tabs([
        "📏 1. Intervalos de Confianza y Prueba de 1 Muestra",
        "⚖️ 2. Comparación de 2 Muestras Independientes (t-Welch & Mann-Whitney)",
        "🔄 3. Muestras Pareadas: Antes vs. Después (t-Pareada & Wilcoxon)",
        "🧮 4. IC dinámicos con ingreso manual"
    ])

    # ==========================================================================
    # SUBPESTAÑA 1: IC Y PRUEBA DE 1 MUESTRA
    # ==========================================================================
    with sub1:
        if not cols_num:
            st.warning("Carga un archivo con datos numéricos para usar esta prueba; también puedes ingresar una muestra en la pestaña de IC manual.")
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
            st.warning("Carga un archivo con una variable numérica y otra categórica para comparar grupos.")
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
            st.warning("Carga dos columnas numéricas pareadas para este análisis.")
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

    with sub4:
        _vista_intervalos_manuales()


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