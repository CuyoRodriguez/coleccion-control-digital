"""Composición del plan de soldadura A→X sin dependencias de Streamlit."""

import numpy as np

from assets.trayectoria_hmi_sg90 import planificar_articular, planificar_recorrido


def construir_plan_soldadura(q_inicio, punto_a, punto_x, *, fk, ik, ruta_efector, pasos, dt):
    """Genera una aproximación articular y una pasada A→X recta en cartesiano, validando cada muestra por IK."""
    punto_a = np.asarray(punto_a, dtype=float)
    punto_x = np.asarray(punto_x, dtype=float)
    q_a = ik(*punto_a)
    q_x = ik(*punto_x)
    if q_a[0] is None or q_x[0] is None:
        raise ValueError('A y X deben ser alcanzables dentro del espacio de trabajo y los límites articulares.')

    q_inicio = np.asarray(q_inicio, dtype=float)
    aproximacion = (
        planificar_articular(q_inicio, [q_a], pasos, dt)
        if not np.allclose(q_inicio, q_a, atol=1e-9)
        else []
    )
    trayectoria_soldadura = planificar_recorrido(q_a, [punto_x], fk, ik, pasos, dt=dt)
    puntos_xy = ruta_efector(trayectoria_soldadura)
    trayectoria_q = [*aproximacion, *trayectoria_soldadura]
    indice_inicio = len(aproximacion)
    indice_fin = indice_inicio + len(trayectoria_soldadura)
    return (
        tuple(tuple(float(valor) for valor in q) for q in trayectoria_q),
        tuple(tuple(float(valor) for valor in xy) for xy in puntos_xy),
        indice_inicio,
        indice_fin,
    )
