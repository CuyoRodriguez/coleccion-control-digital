"""Comparación virtual de controladores SG90 sobre una referencia común."""

import numpy as np

from assets.hardware_sg90.reproducir_simulacion_sg90 import ACEL_MAX_DEG_S2, VEL_MAX_DEG_S
from helpers.classical_control_helper import (
    MODO_DINAMICO_FF, MODO_DINAMICO_FF_K, Q_OPERACION_ESTADOS,
    calcular_ganancia_estados_zoh, derivadas_referencia, matrices_estado_continuo,
    paso_control_clasico,
)
from scripts.auditar_trayectoria_sg90 import diferencias


MODOS_COMPARADOS = (
    'Cinemático', 'PID', 'PID + Feedforward', MODO_DINAMICO_FF, MODO_DINAMICO_FF_K,
)
TOLERANCIA_FINAL_MM = 5.0


def metricas_control(q_inicial, q, referencia, dt, ruta_efector):
    """Evalúa error cartesiano y picos articulares discretos con reposo en extremos."""
    inicial = np.asarray(q_inicial, dtype=float)
    q = np.asarray(q, dtype=float)
    referencia = np.asarray(referencia, dtype=float)
    if (inicial.shape != (2,) or q.ndim != 2 or q.shape[1] != 2 or not len(q)
            or referencia.shape != q.shape or not np.isfinite(inicial).all()
            or not np.isfinite(q).all() or not np.isfinite(referencia).all()
            or not np.isfinite(dt) or dt <= 0):
        raise ValueError('Se requieren estados y referencias finitos, alineados y un periodo positivo.')
    xy = ruta_efector(q)
    xy_ref = ruta_efector(referencia)
    error = np.linalg.norm(xy - xy_ref, axis=1)
    velocidad, aceleracion = diferencias(
        np.vstack((inicial, q)), dt, escala=180 / np.pi, reposo=True,
    )
    vel_max = float(np.max(np.abs(velocidad)))
    acel_max = float(np.max(np.abs(aceleracion)))
    error_final = float(error[-1])
    criterios = {
        'llegada': error_final <= TOLERANCIA_FINAL_MM,
        'velocidad': vel_max <= VEL_MAX_DEG_S + 1e-10,
        'aceleracion': acel_max <= ACEL_MAX_DEG_S2 + 1e-10,
    }
    return {
        'exito': all(criterios.values()),
        'criterios': criterios,
        'error_final': error_final,
        'error_medio': float(np.mean(error)),
        'vel_max': vel_max,
        'acel_max': acel_max,
        'error': error,
        'xy': xy,
        'xy_ref': xy_ref,
    }


def comparar_controladores(q_inicial, referencia, ganancias, dt, ruta_efector):
    """Repite la misma referencia desde reposo sin modificar el estado de sesión."""
    inicial = np.asarray(q_inicial, dtype=float)
    referencia = np.asarray(referencia, dtype=float)
    if (inicial.shape != (2,) or referencia.ndim != 2 or referencia.shape[1] != 2
            or not len(referencia) or not np.isfinite(inicial).all()
            or not np.isfinite(referencia).all() or not np.isfinite(dt) or dt <= 0
            or len(ganancias) != 3 or not all(np.isfinite(v) for v in ganancias)):
        raise ValueError('La comparación requiere una referencia y parámetros finitos y válidos.')
    resultados = {}
    A, B = matrices_estado_continuo(Q_OPERACION_ESTADOS)
    K_estado, _, _, _ = calcular_ganancia_estados_zoh(A, B, dt)
    for modo in MODOS_COMPARADOS:
        q, dq, integral = inicial.copy(), np.zeros(2), np.zeros(2)
        poses = []
        for q_d, (dq_d, ddq_d) in zip(referencia, derivadas_referencia(inicial, referencia, dt)):
            (q, dq, integral), _ = paso_control_clasico(
                q, dq, integral, q_d, modo, *ganancias, dt=dt, dq_d=dq_d, ddq_d=ddq_d,
                K_estado=K_estado if modo == MODO_DINAMICO_FF_K else None,
            )
            poses.append(q.copy())
        resultados[modo] = metricas_control(inicial, poses, referencia, dt, ruta_efector)
    return resultados
