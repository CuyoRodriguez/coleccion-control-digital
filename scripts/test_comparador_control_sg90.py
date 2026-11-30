"""Pruebas del KPI y comparación virtual, sin hardware."""

import unittest

import numpy as np

from helpers.comparador_control_sg90 import comparar_controladores, metricas_control
from helpers.classical_control_helper import (
    B_VISC, MODO_DINAMICO_FF, MODO_DINAMICO_FF_K, TORQUE_MAX,
    calcular_ganancia_estados_zoh, derivadas_referencia,
    dinamica_completa, matrices_estado_continuo, paso_control_clasico,
)
from assets.trayectoria_hmi_sg90 import planificar_articular


def ruta(q):
    q = np.asarray(q)
    return 100 * np.column_stack((np.cos(q[:, 0]) + np.cos(q.sum(axis=1)),
                                  np.sin(q[:, 0]) + np.sin(q.sum(axis=1))))


class ComparadorControlTests(unittest.TestCase):
    def test_umbral_final_y_fallo_por_salto(self):
        identidad = lambda q: np.asarray(q)
        referencia = [[0.0, 0.0]]
        aprobado = metricas_control([3, 4], [[3, 4]], referencia, 0.02, identidad)
        self.assertTrue(aprobado['exito'])
        self.assertEqual(sum(aprobado['criterios'].values()), 3)
        self.assertEqual(aprobado['error_final'], 5.0)
        fallido = metricas_control([3, 4.001], [[3, 4.001]], referencia, 0.02, identidad)
        self.assertFalse(fallido['exito'])
        salto = metricas_control([0, 0], [[np.radians(1), 0]], [[np.radians(1), 0]], 0.02, ruta)
        self.assertEqual(salto['error_final'], 0)
        self.assertGreater(salto['vel_max'], 40)
        self.assertGreater(salto['acel_max'], 120)
        self.assertFalse(salto['exito'])
        self.assertEqual(sum(salto['criterios'].values()), 1)

    def test_limites_de_velocidad_y_aceleracion_independientes(self):
        dentro = np.radians([[40 / 3, 0]])
        limite = metricas_control([0, 0], dentro, dentro, 1 / 3, ruta)
        self.assertAlmostEqual(limite['vel_max'], 40)
        self.assertAlmostEqual(limite['acel_max'], 120)
        self.assertTrue(limite['exito'])
        rapido = np.radians([[41, 0], [41, 0]])
        exceso_vel = metricas_control([0, 0], rapido, rapido, 1, ruta)
        self.assertGreater(exceso_vel['vel_max'], 40)
        self.assertLessEqual(exceso_vel['acel_max'], 120)
        self.assertFalse(exceso_vel['exito'])
        self.assertEqual(sum(exceso_vel['criterios'].values()), 2)
        brusco = np.radians([[2, 0], [0, 0]])
        exceso_acel = metricas_control([0, 0], brusco, brusco, 0.1, ruta)
        self.assertLessEqual(exceso_acel['vel_max'], 40)
        self.assertGreater(exceso_acel['acel_max'], 120)
        self.assertFalse(exceso_acel['exito'])

    def test_compara_misma_referencia_sin_modificar_entradas(self):
        inicial = np.radians([90, 90])
        referencia = np.repeat(inicial[None, :], 100, axis=0)
        referencia[:, 0] += np.radians(np.linspace(0, 5, 100))
        original = referencia.copy()
        resultados = comparar_controladores(inicial, referencia, (0.02, 0.005, 0.01), 0.02, ruta)
        self.assertEqual(list(resultados), [
            'Cinemático', 'PID', 'PID + Feedforward', MODO_DINAMICO_FF, MODO_DINAMICO_FF_K,
        ])
        np.testing.assert_array_equal(referencia, original)
        for resultado in resultados.values():
            np.testing.assert_allclose(resultado['xy_ref'], ruta(original))
            self.assertEqual(len(resultado['error']), len(original))
        self.assertAlmostEqual(resultados['Cinemático']['error_medio'], 0)
        self.assertGreater(resultados['PID']['error_medio'], 0)

    def test_rechaza_datos_no_finitos_o_desalineados(self):
        with self.assertRaises(ValueError):
            metricas_control([0, 0], [[0, 0]], [[0, 0], [1, 1]], 0.02, ruta)
        with self.assertRaises(ValueError):
            comparar_controladores([0, 0], [[float('nan'), 0]], (0.02, 0, 0), 0.02, ruta)

    def test_derivadas_y_estabilidad_en_reposo(self):
        q = np.radians([90, 90])
        derivadas = list(derivadas_referencia(q, [q, q], 0.02))
        for velocidad, aceleracion in derivadas:
            np.testing.assert_array_equal(velocidad, [0, 0])
            np.testing.assert_array_equal(aceleracion, [0, 0])
        (siguiente, _, _), cuadro = paso_control_clasico(
            q, np.zeros(2), np.zeros(2), q, MODO_DINAMICO_FF, 0.02, 0.005, 0.01,
            dt=0.02, dq_d=np.zeros(2), ddq_d=np.zeros(2),
        )
        np.testing.assert_allclose(siguiente, q, atol=1e-12)
        np.testing.assert_allclose(cuadro['u_ff'], cuadro['G'])
        with self.assertRaisesRegex(ValueError, 'requiere velocidad'):
            paso_control_clasico(q, np.zeros(2), np.zeros(2), q, MODO_DINAMICO_FF,
                                 0.02, 0.005, 0.01, dt=0.02)
        with self.assertRaisesRegex(ValueError, 'vectores finitos'):
            paso_control_clasico(q, np.zeros(2), np.zeros(2), q, MODO_DINAMICO_FF,
                                 0.02, 0.005, 0.01, dt=0.02,
                                 dq_d=np.array([float('nan'), 0]), ddq_d=np.zeros(2))

    def test_prealimentacion_dinamica_y_saturacion(self):
        q = np.radians([75, 100])
        dq = np.array([0.3, -0.2])
        dq_d = np.array([0.5, 0.4])
        ddq_d = np.array([1000.0, -1000.0])
        _, cuadro = paso_control_clasico(q, dq, np.zeros(2), q, MODO_DINAMICO_FF,
                                         0.02, 0.005, 0.01, dt=0.02,
                                         dq_d=dq_d, ddq_d=ddq_d)
        M, C, G = dinamica_completa(q, dq)
        np.testing.assert_allclose(cuadro['u_ff'], M @ ddq_d + C @ dq_d + G + B_VISC * dq_d)
        np.testing.assert_allclose(cuadro['u_pid'], 0.005 * (dq_d - dq))
        np.testing.assert_allclose(cuadro['tau'], np.clip(cuadro['u_ff'] + cuadro['u_pid'],
                                                        -TORQUE_MAX, TORQUE_MAX))
        self.assertAlmostEqual(np.max(np.abs(cuadro['tau'])), TORQUE_MAX)

    def test_k_asignada_se_aplica_al_torque_y_respeta_saturacion(self):
        q0 = np.radians([90, 90])
        A, B = matrices_estado_continuo(q0)
        K, Phi, Gamma, polos_z = calcular_ganancia_estados_zoh(A, B, 0.02)
        np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(Phi - Gamma @ K)),
                                   np.sort_complex(polos_z), atol=1e-8)
        self.assertTrue(np.all(np.abs(polos_z) < 1))

        q = q0 + np.radians([5, -4])
        dq = np.array([0.3, -0.2])
        q_d = q0
        dq_d = np.zeros(2)
        ddq_d = np.zeros(2)
        _, cuadro = paso_control_clasico(
            q, dq, np.zeros(2), q_d, MODO_DINAMICO_FF_K, 0.02, 0.005, 0.01,
            dt=0.02, dq_d=dq_d, ddq_d=ddq_d, K_estado=K,
        )
        M, C, G = dinamica_completa(q, dq)
        referencia = M @ ddq_d + C @ dq_d + G + B_VISC * dq_d
        error_estado = np.concatenate((q - q_d, dq - dq_d))
        torque_k = -K @ error_estado
        np.testing.assert_allclose(cuadro['u_estado'], torque_k)
        np.testing.assert_allclose(cuadro['u_ff'], referencia)
        np.testing.assert_allclose(cuadro['tau'], np.clip(referencia + torque_k,
                                                          -TORQUE_MAX, TORQUE_MAX))
        self.assertGreater(np.linalg.norm(torque_k), 0)

    def test_realimentacion_estados_rechaza_k_invalida_o_ausente(self):
        q = np.radians([90, 90])
        kwargs = dict(dt=0.02, dq_d=np.zeros(2), ddq_d=np.zeros(2))
        with self.assertRaisesRegex(ValueError, 'requiere una matriz K'):
            paso_control_clasico(q, np.zeros(2), np.zeros(2), q, MODO_DINAMICO_FF_K,
                                 0.02, 0.005, 0.01, **kwargs)
        with self.assertRaisesRegex(ValueError, 'dimensiones 2×4'):
            paso_control_clasico(q, np.zeros(2), np.zeros(2), q, MODO_DINAMICO_FF_K,
                                 0.02, 0.005, 0.01, K_estado=np.eye(2), **kwargs)

    def test_trayectoria_nominal_mejora_seguimiento_sin_promesa_general(self):
        inicial = np.radians([90, 90])
        referencia = planificar_articular(inicial, [np.radians([110, 70])], 60, 0.02)
        referencia.extend([referencia[-1]] * 100)
        resultados = comparar_controladores(inicial, referencia, (0.02, 0.005, 0.01), 0.02, ruta)
        nuevo = resultados[MODO_DINAMICO_FF]
        anterior = resultados['PID + Feedforward']
        mejorado = resultados[MODO_DINAMICO_FF_K]
        self.assertLess(nuevo['error_medio'], anterior['error_medio'])
        self.assertLess(nuevo['error_final'], anterior['error_final'])
        self.assertTrue(nuevo['exito'])
        self.assertLess(mejorado['error_medio'], anterior['error_medio'])
        self.assertLess(mejorado['error_final'], anterior['error_final'])
        self.assertTrue(mejorado['exito'])


if __name__ == '__main__':
    unittest.main()
