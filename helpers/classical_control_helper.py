"""Dinámica y paso de control clásico del simulador SG90, sin Streamlit."""

import numpy as np
from scipy.signal import cont2discrete, place_poles


L1, L2 = 100.0, 100.0        # mm (geometría y espacio de trabajo)
LM1, LM2 = L1 / 1000, L2 / 1000   # m (dinámica)
m1, m2 = 0.05, 0.05          # kg por eslabón (eslabón + servo)
g = 9.81
TORQUE_MAX = 0.15            # N·m, valor pico del SG90
DQ_MAX = 10.0                # rad/s
SUBPASOS = 10                # la integración con un solo paso de 20 ms diverge con estas inercias
I_MAX = 0.05                 # N·m, anti-windup del término integral
B_VISC = 0.003               # Fricción viscosa articular (N·m·s/rad), valor base del entorno v0.2
MODOS_DINAMICOS = ('PID', 'PID + Feedforward')
MODO_DINAMICO_FF = 'PID + Feedforward dinámico'
MODO_DINAMICO_FF_K = 'Feedforward dinámico + Realimentación de estados (K)'
MODOS_SOLO_SIMULACION = ('Cinemático con RNA', MODO_DINAMICO_FF, MODO_DINAMICO_FF_K)
Q_OPERACION_ESTADOS = np.radians([90.0, 90.0])
POLOS_ESTADO = np.array([-2.4 + 1.8j, -2.4 - 1.8j, -3.2 + 2.4j, -3.2 - 2.4j])


def matrices_estado_continuo(q, M=None):
    """Lineariza el modelo articular alrededor de una pose de equilibrio."""
    q = np.asarray(q, dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all():
        raise ValueError('La pose de operación debe ser un vector finito de dos articulaciones.')
    if M is None:
        M, _, _ = dinamica_completa(q, np.zeros(2))
    a = m2 * (LM2 / 2) * g * np.sin(q[0] + q[1])
    Kg = -np.array([[(m1 * LM1 / 2 + m2 * LM1) * g * np.sin(q[0]) + a, a],
                    [a, a]])
    Minv = np.linalg.solve(M, np.eye(2))
    A = np.block([[np.zeros((2, 2)), np.eye(2)],
                  [-Minv @ Kg, -Minv * B_VISC]])
    B = np.vstack([np.zeros((2, 2)), Minv])
    return A, B


def calcular_ganancia_estados(A, B, polos=POLOS_ESTADO):
    """Obtiene K para u=-Kx y rechaza sistemas no controlables."""
    A, B, polos = np.asarray(A, dtype=float), np.asarray(B, dtype=float), np.asarray(polos, dtype=complex)
    if (A.shape != (4, 4) or B.shape != (4, 2) or polos.shape != (4,)
            or not np.isfinite(A).all() or not np.isfinite(B).all()
            or not np.isfinite(polos).all()):
        raise ValueError('A, B y los cuatro polos deben tener dimensiones y valores válidos.')
    controlabilidad = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(4)])
    if np.linalg.matrix_rank(controlabilidad) != 4:
        raise ValueError('El modelo no es completamente controlable; no se puede calcular K.')
    return np.asarray(place_poles(A, B, polos).gain_matrix, dtype=float)


def calcular_ganancia_estados_zoh(A, B, dt, polos_continuos=POLOS_ESTADO):
    """Diseña K discreta por ZOH, mapeando polos continuos deseados al plano z."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('El periodo de muestreo debe ser finito y positivo.')
    Phi, Gamma, *_ = cont2discrete(
        (np.asarray(A, dtype=float), np.asarray(B, dtype=float), np.eye(4), np.zeros((4, 2))),
        dt,
        method='zoh',
    )
    polos_z = np.exp(np.asarray(polos_continuos, dtype=complex) * dt)
    K = calcular_ganancia_estados(Phi, Gamma, polos_z)
    return K, Phi, Gamma, polos_z


def derivadas_validas(
    dq_d: np.ndarray | None, ddq_d: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if dq_d is None or ddq_d is None:
        raise ValueError('El controlador requiere velocidad y aceleración de referencia.')
    velocidad = np.asarray(dq_d, dtype=float)
    aceleracion = np.asarray(ddq_d, dtype=float)
    if (velocidad.shape != (2,) or aceleracion.shape != (2,)
            or not np.isfinite(velocidad).all() or not np.isfinite(aceleracion).all()):
        raise ValueError('Las derivadas de referencia deben ser dos vectores finitos.')
    return velocidad, aceleracion


def derivadas_referencia(inicio, trayectoria, dt):
    """Derivadas causales de la consigna, partiendo de reposo."""
    anterior = np.asarray(inicio, dtype=float)
    velocidad_anterior = np.zeros(2)
    for punto in trayectoria:
        punto = np.asarray(punto, dtype=float)
        velocidad = (punto - anterior) / dt
        aceleracion = (velocidad - velocidad_anterior) / dt
        yield velocidad, aceleracion
        anterior, velocidad_anterior = punto, velocidad


def dinamica_completa(q, dq):
    """M(q), C(q, dq), G(q) de dos varillas uniformes (centro de masa en L/2, inercia m·L²/12), en SI."""
    r1, r2 = LM1 / 2, LM2 / 2
    i1, i2 = m1 * LM1**2 / 12, m2 * LM2**2 / 12
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    m12 = i2 + m2 * (r2**2 + LM1 * r2 * c2)
    M = np.array([[i1 + m1 * r1**2 + i2 + m2 * (LM1**2 + r2**2 + 2 * LM1 * r2 * c2), m12],
                  [m12, i2 + m2 * r2**2]])
    h = -m2 * LM1 * r2 * s2
    C = np.array([[h * dq[1], h * (dq[0] + dq[1])], [-h * dq[0], 0.0]])
    G = np.array([(m1 * r1 + m2 * LM1) * g * np.cos(q[0]) + m2 * r2 * g * np.cos(q[0] + q[1]),
                  m2 * r2 * g * np.cos(q[0] + q[1])])
    return M, C, G


def calcular_dinamica(q):
    M, _, G = dinamica_completa(q, np.zeros(2))
    return M, G


def paso_control_clasico(
    q: np.ndarray, dq: np.ndarray, err_int: np.ndarray, q_d: np.ndarray,
    modo: str, Kp: float, Kd: float, Ki: float, *, dt: float,
    dq_d: np.ndarray | None = None, ddq_d: np.ndarray | None = None,
    K_estado: np.ndarray | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, np.ndarray]]:
    """Devuelve (q, dq, err_int) y el cuadro numérico, sin modificar las entradas."""
    error = q_d - q
    u_estado = np.zeros(2)
    if modo != MODO_DINAMICO_FF_K:
        err_int = err_int + error * dt
        if Ki > 0:
            err_int = np.clip(err_int, -I_MAX / Ki, I_MAX / Ki)
        u_pid = Kp * error + Kd * (0.0 - dq) + Ki * err_int
    else:
        u_pid = np.zeros(2)
    M, G = calcular_dinamica(q)
    u_ff = np.zeros(2)

    if modo == 'Cinemático':
        q, dq, tau = q_d.copy(), np.zeros(2), u_pid
    elif modo in (*MODOS_DINAMICOS, MODO_DINAMICO_FF, MODO_DINAMICO_FF_K):
        if modo == 'PID + Feedforward':
            u_ff = G  # gravedad evaluada en la posición medida, no en la consigna
        elif modo in (MODO_DINAMICO_FF, MODO_DINAMICO_FF_K):
            dq_ref, ddq_ref = derivadas_validas(dq_d, ddq_d)
            _, C, _ = dinamica_completa(q, dq)
            u_ff = M @ ddq_ref + C @ dq_ref + G + B_VISC * dq_ref
            if modo == MODO_DINAMICO_FF:
                u_pid += Kd * dq_ref
            else:
                ganancia_estado = K_estado
                if ganancia_estado is None:
                    raise ValueError('La realimentación de estados requiere una matriz K.')
                ganancia_estado = np.asarray(ganancia_estado, dtype=float)
                if ganancia_estado.shape != (2, 4) or not np.isfinite(ganancia_estado).all():
                    raise ValueError('K debe ser una matriz finita de dimensiones 2×4.')
                error_estado = np.concatenate((q - q_d, dq - dq_ref))
                u_estado = -ganancia_estado @ error_estado
        tau = np.clip(u_pid + u_ff + u_estado, -TORQUE_MAX, TORQUE_MAX)
        h = dt / SUBPASOS
        for _ in range(SUBPASOS):
            Mh, C, Gh = dinamica_completa(q, dq)
            friccion = B_VISC * dq
            dq = np.clip(dq + np.linalg.solve(Mh, tau - C @ dq - Gh - friccion) * h, -DQ_MAX, DQ_MAX)
            q = q + dq * h
            # Topes del estado integrado, distintos de los límites de la consigna.
            tope = (q < 0.0) | (q > np.pi)
            q = np.clip(q, 0.0, np.pi)
            dq = np.where(tope, 0.0, dq)
    else:
        raise ValueError(f'Modo no disponible para el SG90: {modo}')

    cuadro = {
        'q': q.copy(), 'dq': dq.copy(), 'q_d': q_d.copy(), 'error': error, 'u_pid': u_pid,
        'u_ff': u_ff, 'u_estado': u_estado, 'tau': tau, 'M': M, 'G': G,
    }
    return (q, dq, err_int), cuadro
