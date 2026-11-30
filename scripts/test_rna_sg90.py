import unittest

import numpy as np

from helpers.rna_sg90_helper import (
    L1_MM,
    L2_MM,
    entrenar_rna_sg90,
    indice_trazo_ruta,
    predecir_rna_sg90,
)


class RNASG90Tests(unittest.TestCase):
    def test_entrena_y_predice_en_geometria_sg90(self):
        modelo = entrenar_rna_sg90()
        q = np.array((np.radians(70.0), np.radians(80.0)))
        x = L1_MM * np.cos(q[0]) + L2_MM * np.cos(q.sum())
        y = L1_MM * np.sin(q[0]) + L2_MM * np.sin(q.sum())

        pred = predecir_rna_sg90(modelo, x, y)

        self.assertEqual(pred.shape, (2,))
        self.assertTrue(np.isfinite(pred).all())
        self.assertGreaterEqual(pred[0], np.radians(5.0))
        self.assertLessEqual(pred[0], np.radians(170.0))
        self.assertGreaterEqual(pred[1], np.radians(5.0))
        self.assertLessEqual(pred[1], np.radians(170.0))

    def test_error_de_posicion_en_muestra_de_validacion_virtual(self):
        modelo = entrenar_rna_sg90()
        rng = np.random.default_rng(2026)
        q = rng.uniform(np.radians(5.0), np.radians(170.0), (512, 2))
        x = L1_MM * np.cos(q[:, 0]) + L2_MM * np.cos(q.sum(axis=1))
        y = L1_MM * np.sin(q[:, 0]) + L2_MM * np.sin(q.sum(axis=1))
        pred = np.array([predecir_rna_sg90(modelo, xi, yi) for xi, yi in zip(x, y)])
        x_pred = L1_MM * np.cos(pred[:, 0]) + L2_MM * np.cos(pred.sum(axis=1))
        y_pred = L1_MM * np.sin(pred[:, 0]) + L2_MM * np.sin(pred.sum(axis=1))
        error = np.hypot(x_pred - x, y_pred - y)

        self.assertLess(float(np.mean(error)), 3.0)
        self.assertLess(float(np.percentile(error, 95)), 8.0)

    def test_prediccion_limita_topes(self):
        class ModeloPrueba:
            def predict(self, _):
                return np.array([[0.0, np.radians(300.0)]])

        pred = predecir_rna_sg90(ModeloPrueba(), 100.0, 100.0)
        np.testing.assert_array_less(pred, np.radians(171.0))
        self.assertGreaterEqual(pred[0], np.radians(5.0))

    def test_resuelve_trazo_rna_de_animacion(self):
        indices = {'Ruta Ideal (Setpoint)': 0, 'Ruta RNA (Predictiva)': 1, 'Brazo': 2}
        self.assertEqual(indice_trazo_ruta(indices, True), 1)

    def test_resuelve_trazo_real_de_animacion(self):
        indices = {'Ruta Ideal (Setpoint)': 0, 'Ruta Real (Robot)': 1, 'Brazo': 2}
        self.assertEqual(indice_trazo_ruta(indices, False), 1)


if __name__ == '__main__':
    unittest.main()
