"""RNA experimental de cinemática inversa para el brazo planar SG90."""

import numpy as np
from sklearn.neural_network import MLPRegressor


L1_MM = 100.0
L2_MM = 100.0
Q_MIN_RAD = np.radians(5.0)
Q_MAX_RAD = np.radians(170.0)


def entrenar_rna_sg90(muestras=6000, semilla=42):
    """Entrena una MLP (XY mm) -> (q1, q2 rad) sin persistir pesos ni tocar hardware."""
    rng = np.random.default_rng(semilla)
    q1 = rng.uniform(Q_MIN_RAD, Q_MAX_RAD, muestras)
    q2 = rng.uniform(Q_MIN_RAD, Q_MAX_RAD, muestras)
    x = L1_MM * np.cos(q1) + L2_MM * np.cos(q1 + q2)
    y = L1_MM * np.sin(q1) + L2_MM * np.sin(q1 + q2)
    xy = np.column_stack((x, y)).astype(np.float32) / (L1_MM + L2_MM)
    q = np.column_stack((q1, q2)).astype(np.float32)
    q_normalizado = (q - Q_MIN_RAD) / (Q_MAX_RAD - Q_MIN_RAD)
    modelo = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=0.003,
        max_iter=250,
        random_state=semilla,
        early_stopping=True,
        n_iter_no_change=12,
        validation_fraction=0.1,
    )
    modelo.fit(xy, q_normalizado)
    return modelo


def predecir_rna_sg90(modelo, x_mm, y_mm):
    """Predice q1/q2 y los limita a la rama y los topes seguros del SG90."""
    xy = np.asarray([[x_mm, y_mm]], dtype=np.float32) / (L1_MM + L2_MM)
    salida = np.asarray(modelo.predict(xy)[0], dtype=float)
    q1, q2 = Q_MIN_RAD + salida * (Q_MAX_RAD - Q_MIN_RAD)
    return np.asarray((
        np.clip(q1, Q_MIN_RAD, Q_MAX_RAD),
        np.clip(q2, Q_MIN_RAD, Q_MAX_RAD),
    ), dtype=float)


def indice_trazo_ruta(indices, con_rna):
    """Resuelve el trazo real o predictivo sin asumir que solo existe el modo clásico."""
    nombre = "Ruta RNA (Predictiva)" if con_rna else "Ruta Real (Robot)"
    if nombre not in indices:
        raise KeyError(f"No existe el trazo de trayectoria esperado: {nombre}")
    return indices[nombre]
