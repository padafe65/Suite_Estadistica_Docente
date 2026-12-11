import unittest

import numpy as np

from utils.intervalos_confianza import (
    intervalo_diferencia_medias,
    intervalo_media,
    intervalo_proporcion,
    intervalo_razon_varianzas,
    intervalo_varianza,
)


class IntervalosConfianzaTests(unittest.TestCase):
    def test_media_con_sigma_conocida_usa_z(self):
        resultado = intervalo_media([8, 10, 12], 0.95, sigma_conocida=2)
        self.assertEqual(resultado["distribucion"], "Z")
        self.assertAlmostEqual(resultado["estimacion"], 10)
        self.assertAlmostEqual(resultado["inferior"], 10 - 1.9599639845 * 2 / np.sqrt(3))

    def test_media_con_sigma_desconocida_usa_t(self):
        resultado = intervalo_media([2, 4, 6, 8], 0.95)
        self.assertEqual(resultado["distribucion"], "t de Student")
        self.assertEqual(resultado["gl"], 3)
        self.assertLess(resultado["inferior"], resultado["estimacion"])
        self.assertGreater(resultado["superior"], resultado["estimacion"])

    def test_wilson_permanece_en_rango_de_proporciones(self):
        resultado = intervalo_proporcion(0, 20, 0.95)
        self.assertEqual(resultado["inferior"], 0)
        self.assertGreater(resultado["superior"], 0)
        self.assertLessEqual(resultado["superior"], 1)

    def test_intervalo_varianza_y_comparaciones(self):
        datos = [1, 2, 3, 4, 5]
        varianza = intervalo_varianza(datos, 0.95)
        diferencia = intervalo_diferencia_medias([5, 6, 7], [1, 2, 3], 0.95)
        razon = intervalo_razon_varianzas([1, 2, 3, 4], [2, 4, 6, 8], 0.95)
        self.assertLess(varianza["inferior"], varianza["estimacion"])
        self.assertGreater(varianza["superior"], varianza["estimacion"])
        self.assertAlmostEqual(diferencia["estimacion"], 4)
        self.assertEqual(razon["distribucion"], "F")
        self.assertLess(razon["inferior"], razon["estimacion"])
        self.assertGreater(razon["superior"], razon["estimacion"])

    def test_rechaza_parametros_fuera_de_rango(self):
        with self.assertRaises(ValueError):
            intervalo_proporcion(21, 20, 0.95)
        with self.assertRaises(ValueError):
            intervalo_media([1, 2], 1.0)
        with self.assertRaises(ValueError):
            intervalo_razon_varianzas([3, 3], [1, 2], 0.95)
        with self.assertRaises(ValueError):
            intervalo_media([3, 3, 3], 0.95)
        with self.assertRaises(ValueError):
            intervalo_varianza([3, 3, 3], 0.95)


if __name__ == "__main__":
    unittest.main()
