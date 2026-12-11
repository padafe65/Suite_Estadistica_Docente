import numpy as np
from scipy import stats


def intervalo_media(datos, nivel: float, sigma_conocida: float | None = None) -> dict:
    valores = np.asarray(datos, dtype=float)
    if valores.ndim != 1 or len(valores) < 2 or not np.isfinite(valores).all():
        raise ValueError("Ingrese al menos dos observaciones numéricas válidas.")
    if not 0 < nivel < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")

    n = len(valores)
    media = float(np.mean(valores))
    alfa = 1 - nivel

    if sigma_conocida is not None:
        if not np.isfinite(sigma_conocida) or sigma_conocida <= 0:
            raise ValueError("La desviación poblacional conocida debe ser positiva.")
        error = sigma_conocida / np.sqrt(n)
        critico = float(stats.norm.ppf(1 - alfa / 2))
        distribucion = "Z"
        gl = None
    else:
        desviacion = float(np.std(valores, ddof=1))
        if desviacion == 0:
            raise ValueError("La muestra debe tener variabilidad para estimar la media con t.")
        error = desviacion / np.sqrt(n)
        gl = n - 1
        critico = float(stats.t.ppf(1 - alfa / 2, gl))
        distribucion = "t de Student"

    margen = critico * error
    return {
        "estimacion": media,
        "error": float(error),
        "critico": critico,
        "inferior": media - margen,
        "superior": media + margen,
        "n": n,
        "gl": gl,
        "distribucion": distribucion,
    }


def intervalo_proporcion(exitos: int, n: int, nivel: float) -> dict:
    if n < 1 or exitos < 0 or exitos > n:
        raise ValueError("Se requiere 0 ≤ éxitos ≤ n y n ≥ 1.")
    if not 0 < nivel < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")

    alfa = 1 - nivel
    z = float(stats.norm.ppf(1 - alfa / 2))
    p = exitos / n
    divisor = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / divisor
    semiancho = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / divisor
    return {
        "estimacion": p,
        "error": float(np.sqrt(p * (1 - p) / n)),
        "critico": z,
        "inferior": max(0.0, float(centro - semiancho)),
        "superior": min(1.0, float(centro + semiancho)),
        "n": n,
        "gl": None,
        "distribucion": "Z (intervalo de Wilson)",
    }


def intervalo_varianza(datos, nivel: float) -> dict:
    valores = np.asarray(datos, dtype=float)
    if valores.ndim != 1 or len(valores) < 2 or not np.isfinite(valores).all():
        raise ValueError("Ingrese al menos dos observaciones numéricas válidas.")
    if not 0 < nivel < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")

    n = len(valores)
    gl = n - 1
    varianza = float(np.var(valores, ddof=1))
    if varianza == 0:
        raise ValueError("La muestra debe tener variabilidad para estimar una varianza poblacional.")
    alfa = 1 - nivel
    inferior = gl * varianza / stats.chi2.ppf(1 - alfa / 2, gl)
    superior = gl * varianza / stats.chi2.ppf(alfa / 2, gl)
    return {
        "estimacion": varianza,
        "error": None,
        "critico": None,
        "inferior": float(inferior),
        "superior": float(superior),
        "n": n,
        "gl": gl,
        "distribucion": "χ²",
    }


def intervalo_diferencia_medias(grupo_1, grupo_2, nivel: float) -> dict:
    x1 = np.asarray(grupo_1, dtype=float)
    x2 = np.asarray(grupo_2, dtype=float)
    if any(x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() for x in (x1, x2)):
        raise ValueError("Cada grupo requiere al menos dos observaciones numéricas válidas.")
    if not 0 < nivel < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")

    n1, n2 = len(x1), len(x2)
    v1, v2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
    error = float(np.sqrt(v1 / n1 + v2 / n2))
    if error == 0:
        raise ValueError("La comparación requiere variabilidad muestral en al menos uno de los grupos.")
    denominador = (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    gl = float((v1 / n1 + v2 / n2) ** 2 / denominador) if denominador else float(n1 + n2 - 2)
    estimacion = float(np.mean(x1) - np.mean(x2))
    critico = float(stats.t.ppf(1 - (1 - nivel) / 2, gl))
    margen = critico * error
    return {
        "estimacion": estimacion,
        "error": error,
        "critico": critico,
        "inferior": estimacion - margen,
        "superior": estimacion + margen,
        "n": n1 + n2,
        "gl": gl,
        "distribucion": "t de Welch",
    }


def intervalo_razon_varianzas(grupo_1, grupo_2, nivel: float) -> dict:
    x1 = np.asarray(grupo_1, dtype=float)
    x2 = np.asarray(grupo_2, dtype=float)
    if any(x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() for x in (x1, x2)):
        raise ValueError("Cada grupo requiere al menos dos observaciones numéricas válidas.")
    if not 0 < nivel < 1:
        raise ValueError("El nivel de confianza debe estar entre 0 y 1.")

    v1, v2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
    if v1 == 0 or v2 == 0:
        raise ValueError("La razón de varianzas requiere varianzas muestrales positivas.")

    gl1, gl2 = len(x1) - 1, len(x2) - 1
    alfa = 1 - nivel
    estimacion = v1 / v2
    inferior = estimacion / stats.f.ppf(1 - alfa / 2, gl1, gl2)
    superior = estimacion / stats.f.ppf(alfa / 2, gl1, gl2)
    return {
        "estimacion": estimacion,
        "error": None,
        "critico": None,
        "inferior": float(inferior),
        "superior": float(superior),
        "n": len(x1) + len(x2),
        "gl": (gl1, gl2),
        "distribucion": "F",
    }
