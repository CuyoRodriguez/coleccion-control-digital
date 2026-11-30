# Anexo técnico — Control del brazo planar SG90 de 2 GDL

**Versión del código:** `v0.7`, fuente revisada el 29 de noviembre de 2026.
**Propósito:** anexo técnico adaptable a Word. Distingue el modelo y los
resultados virtuales de la evidencia del prototipo físico.

> **Alcance de la evidencia:** las matrices y métricas de este anexo se
> calcularon en el modelo de simulación. No son mediciones del brazo físico.
> Las fotografías, los enlaces de video y las lecturas físicas deben agregarse
> solo después de obtenerlos y revisarlos.

## 1. Geometría y cinemática

El manipulador modelado es planar, con articulaciones de hombro `q1` y codo
`q2`, medidas desde la horizontal. Las longitudes nominales son
`L1 = L2 = 100 mm`; la rama cinemática usa `q2 ≥ 0` y la consigna se limita a
`5°–170°` (Spong et al., 2006).

La cinemática directa usada por el simulador es:

```text
x = L1 cos(q1) + L2 cos(q1 + q2)
y = L1 sin(q1) + L2 sin(q1 + q2)
```

Para una meta cartesiana `(x,y)`, la cinemática inversa de codo positivo calcula:

```text
D  = (x² + y² - L1² - L2²) / (2 L1 L2)
q2 = atan2(sqrt(1 - D²), D)
q1 = atan2(y, x) - atan2(L2 sin(q2), L1 + L2 cos(q2))
```

La meta se rechaza si `|D| > 1` o si los ángulos quedan fuera de los límites.
El código canónico está en [`pages/8_Simulador_Brazo_SG90.py`](../../pages/8_Simulador_Brazo_SG90.py),
funciones `fk` e `ik`.

## 2. Modelo dinámico y acoplamiento

La ecuación dinámica nominal es:

```text
M(q) q̈ + C(q,q̇) q̇ + G(q) + Bv q̇ = τ
```

`M(q)` es la matriz de inercia; `C(q,q̇)q̇` reúne los términos centrífugos y de
Coriolis; `G(q)` es el torque gravitacional; y `Bv q̇` modela fricción viscosa.
Las entradas son los torques articulares `τ = [τ1, τ2]ᵀ` en N·m.

Para eslabones uniformes, `ri = Li/2` e `Ii = mi Li²/12`. La entrada de inercia
del hombro se simplifica a:

```text
M11(q2) = m1 L1²/3 + m2 (L1² + L2²/3 + L1 L2 cos(q2))
```

Por tanto, el codo cambia el acoplamiento hombro-codo mediante `cos(q2)`.
Cuando el codo se acerca a la extensión (`q2 = 5°`), la masa distal queda más
lejos del eje del hombro y `M11` aumenta. Al plegarse (`q2 = 170°`), el término
cruzado disminuye `M11`.

| Pose de comparación | `M11` nominal |
|---|---:|
| Codo casi extendido, `q2 = 5°` | `1.33143 × 10⁻³ kg·m²` |
| Codo plegado, `q2 = 170°` | `0.34093 × 10⁻³ kg·m²` |

Es una comparación del modelo de varillas uniformes, no una medición de inercia
del kit. La diferencia es de aproximadamente `3.91×` entre esos extremos.
La matriz completa y los términos están implementados en
[`dinamica_completa`](../../helpers/classical_control_helper.py).

## 3. Supuestos nominales del SG90

| Parámetro | Valor usado | Alcance / limitación |
|---|---:|---|
| Longitud `L1`, `L2` | 0.100 m cada una | Geometría planar nominal |
| Masa `m1`, `m2` | 0.050 kg cada eslabón | Valor de modelo; no pesada individual |
| Centro de masa | `Li/2` | Varilla uniforme ideal |
| Inercia de cada eslabón | `mi Li²/12` | No incluye holgura ni flexión |
| Gravedad | `9.81 m/s²` | Convención del modelo |
| Fricción viscosa `Bv` | `0.003 N·m·s/rad` | No se modela fricción seca |
| Límites de consigna | `5°–170°` por articulación | Límite lógico, requiere calibración real |
| Saturación nominal de torque | `±0.15 N·m` | Aproximación; no es curva torque-velocidad medida |
| Límite de velocidad del estado | `10 rad/s` | Saturación numérica del modelo |
| Paso de simulación | `0.02 s` | Los modos dinámicos usan 10 subpasos |
| Encoder externo | No modelado/no instalado en el flujo actual | No afirmar medición articular física |
| Control real documentado | PCA9685, CH0 hombro y CH1 codo | El firmware recibe consignas PWM/posición |

Los topes internos de integración `0–π rad` no sustituyen los límites de
consigna de `5°–170°`. Las masas, fricción y torque son nominales; no incluyen
incertidumbre, backlash, deformación, zona muerta ni carga de la herramienta.

## 4. Estados, entradas y salidas

Para el modelo lineal local se usa el vector de estado:

```text
x = [q1, q2, q̇1, q̇2]ᵀ
```

Las dos entradas son torques articulares `u = [τ1, τ2]ᵀ` en N·m. La salida
nominal del modelo de posición es `y = [q1, q2]ᵀ`, con:

```text
C_y = [[1, 0, 0, 0],
       [0, 1, 0, 0]]
D   = [[0, 0],
       [0, 0]]
```

`C_y` describe una salida conceptual del modelo; **no significa que el brazo
instale encoders**. En el hardware actual, el programa anfitrión transmite
consignas de posición y no recibe mediciones de `q`, `q̇` ni torque del servo.
La realimentación de estados `K` mostrada en la aplicación actúa solo en la
simulación. El módulo PCA9685 genera las señales PWM para los servos por sus
canales I²C (Adafruit Industries, s. f.).

## 5. Linealización en espacio de estados

La linealización nominal se calcula alrededor de
`q0 = [90°, 90°]`, `q̇0 = [0,0]`, con equilibrio de gravedad compensado. Para
la perturbación `δx = [δq1, δq2, δq̇1, δq̇2]ᵀ` y el torque incremental `δτ`:

```text
δẋ = A δx + B δτ
```

Valores obtenidos directamente de `matrices_estado_continuo` con los parámetros
anteriores:

```text
A =
[[   0,        0,       1,     0],
 [   0,        0,       0,     1],
 [ 110.3625,   0,      -4.5,   4.5],
 [-110.3625,   0,       4.5, -22.5]]

B =
[[    0,     0],
 [    0,     0],
 [ 1500, -1500],
 [-1500,  7500]]
```

`A` tiene las cuatro filas de estado; `B` relaciona dos torques con cuatro
estados. Son matrices de una linealización local del modelo nominal, no una
identificación experimental del prototipo.

## 6. Discretización ZOH y diseño de K

Con retención de orden cero (ZOH) y `T = 0.02 s`:

```text
δx[k+1] = Φ δx[k] + Γ δτ[k]
Φ = exp(A T)
Γ = integral( exp(A t) B dt ), t=0..T
```

Matrices calculadas por `scipy.signal.cont2discrete(..., method="zoh")`
(Ogata, 1995; SciPy Community, s. f.):

```text
Φ =
[[ 1.020933270,  0,           0.019287730, 0.000758620],
 [-0.018605144,  1,           0.000629279, 0.016123912],
 [ 2.044918963,  0,           0.937552273, 0.069725846],
 [-1.710026368,  0,           0.051120702, 0.640043746]]

Γ =
[[  0.284516079,  -0.252873179],
 [ -0.252873179,   1.292029472],
 [ 27.793665824, -23.241948600],
 [-23.241948600, 119.985418109]]
```

 Con `δy = C_y δx`, la matriz de transferencia discreta desde los torques
 incrementales a las posiciones articulares es
 `P(z) = C_y (zI - Φ)⁻¹ Γ + D`. Usando un denominador común no reducido:

 ```text
 P(z) = 1 / d(z) · [[n11(z), n12(z)],
                     [n21(z), n22(z)]]

 d(z)   = z⁴ - 3.598529290 z³ + 4.767515000 z² - 2.751733960 z + 0.582748250
 n11(z) = 0.284516079 z³ - 0.214922584 z² - 0.256637764 z + 0.187044269
 n12(z) = -0.252873179 z³ + 0.294543751 z² + 0.169532036 z - 0.211202607
 n21(z) = -0.252873179 z³ + 0.294543751 z² + 0.169532036 z - 0.211202607
 n22(z) = 1.292029472 z³ - 1.432663084 z² - 0.970288213 z + 1.028976293
 ```

 Para este modelo discreto, `Wc = [Γ, ΦΓ, Φ²Γ, Φ³Γ]` y
 `Wo = [C_y; C_yΦ; C_yΦ²; C_yΦ³]` tienen ambos rango `4/4`. Es una propiedad
 matemática de las matrices nominales; no indica que el prototipo disponga de
 sensores para observar esos estados.

Se eligieron polos continuos nominales
`s = {-2.4 ± 1.8j, -3.2 ± 2.4j}` y se mapearon a `z = exp(sT)`:

```text
z =
0.952516223 ± 0.034305405j
0.936924625 ± 0.045006953j
```

La ganancia discreta por asignación de polos es:

```text
K =
[[ 0.083083841, -0.000773667,  0.002235351,  0.000265792],
 [ 0.001297312,  0.001839898,  0.000735052, -0.002042773]]
```

Las dos filas corresponden a `τ1` y `τ2`; las columnas a
`[δq1, δq2, δq̇1, δq̇2]`. El torque simulado usa:

```text
τ = sat(τref - K (x - xd), ±0.15 N·m)
```

La implementación confirma que los autovalores de `Φ - ΓK` coinciden con los
polos asignados dentro de tolerancia numérica. El módulo de esos polos es menor
que uno, por lo que el **modelo lineal discreto nominal** es estable en la pose
de diseño. Esto no demuestra estabilidad global, robustez ante saturación ni
estabilidad del brazo físico.

El diseño y la integración están en
[`classical_control_helper.py`](../../helpers/classical_control_helper.py),
funciones `matrices_estado_continuo`, `calcular_ganancia_estados_zoh` y
`paso_control_clasico`.

## 7. Control PID + Feedforward implementado

El controlador usado como referencia de la Actividad 15 es PID más compensación
de gravedad en el modelo:

```text
e       = qd - q
uPID    = Kp e - Kd q̇ + Ki integral(e dt)
uFF     = G(q)
τ       = sat(uPID + uFF, ±0.15 N·m)
```

Ganancias iniciales en la interfaz: `Kp = 0.02`, `Kd = 0.005`,
`Ki = 0.01` (unidades compatibles con el modelo articular). El modelo integra
la dinámica; luego la trayectoria calculada se puede convertir a consignas de
posición para el protocolo existente. La señal `uPID + uFF` no se envía como
torque al servo. El controlador K es otra estrategia de simulación y no debe
presentarse como una mejora ya instalada en el hardware.

## 8. RNA cinemática experimental específica del SG90

La opción **Cinemático con RNA** aproxima `(x,y) mm → (q1,q2) rad`. No usa
`modelo_rna_brazo.pkl` (brazo de 9 m) ni la política PPO de 2 GDL. En cada
sesión de uso, con caché en memoria, genera 6,000 muestras sintéticas al
muestrear articulaciones entre 5° y 170° y calcular su FK. Entrena una MLP
`(64,64)`, ReLU, Adam, semilla `42`, normalización y parada temprana. No guarda
un archivo de pesos.

Validación reproducible con 512 configuraciones articulares aleatorias fuera de
la muestra de entrenamiento (semilla de validación `2026`):

| Métrica cartesiana sobre FK predicha | Resultado |
|---|---:|
| Error medio | 2.90 mm |
| Percentil 95 | 7.13 mm |
| Máximo observado | 15.35 mm |

Estas cifras miden la aproximación cinemática en poses virtuales muestreadas;
no comparan seguimiento temporal, PID, estabilidad ni movimiento real. La MLP
se limita a los topes articulares y su modo está incluido en
`MODOS_SOLO_SIMULACION`, por lo que no se exporta ni se envía a USB. Véase
[`rna_sg90_helper.py`](../../helpers/rna_sg90_helper.py) (Scikit-learn
developers, s. f.) y
[`test_rna_sg90.py`](../../scripts/test_rna_sg90.py).

## 9. Resultado de simulación y resultado físico

Registro previo de interfaz para la ruta `(-80,110) → (-70,120) mm`:
KPI virtual de 100 %, error final 0.00 mm, pico de velocidad 17.81 °/s y pico
de aceleración 53.79 °/s². El usuario lo verificó en la interfaz; no es una
medición del brazo y no se volvió a medir al cambiar la RNA.

En cuanto al prototipo, existe un reporte cualitativo previo de que una
secuencia autónoma se ejecutó lentamente y presentó zigzag. No se cuenta aquí
con archivo de video, calibración, tabla de coordenadas ni medición cuantitativa
para atribuir la causa o estimar error. No describirlo como validación exitosa.

Para la evidencia cuantitativa, ejecutar el protocolo de cámara documentado en
[`05_comandos_y_pruebas.md`](../../Contexto%20Chat%20Copilo/05_comandos_y_pruebas.md)
y adjuntar la tabla de error temporal/geométrico junto con el video original.

## 10. Extracto de código del modelo dinámico

Extracto del archivo de fuente [`classical_control_helper.py`](../../helpers/classical_control_helper.py):

```python
def dinamica_completa(q, dq):
    r1, r2 = LM1 / 2, LM2 / 2
    i1, i2 = m1 * LM1**2 / 12, m2 * LM2**2 / 12
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    m12 = i2 + m2 * (r2**2 + LM1 * r2 * c2)
    M = np.array([
        [i1 + m1 * r1**2 + i2 + m2 * (LM1**2 + r2**2 + 2 * LM1 * r2 * c2), m12],
        [m12, i2 + m2 * r2**2],
    ])
    h = -m2 * LM1 * r2 * s2
    C = np.array([
        [h * dq[1], h * (dq[0] + dq[1])],
        [-h * dq[0], 0.0],
    ])
    G = np.array([
        (m1 * r1 + m2 * LM1) * g * np.cos(q[0])
        + m2 * r2 * g * np.cos(q[0] + q[1]),
        m2 * r2 * g * np.cos(q[0] + q[1]),
    ])
    return M, C, G
```

Los valores de `LM1`, `LM2`, `m1`, `m2`, `g` y `B_VISC` se definen en el
mismo archivo. El listado precedente es un extracto para explicar el modelo;
la fuente enlazada es la versión ejecutable.

## Referencias

Adafruit Industries. (s. f.). *Adafruit 16-Channel 12-bit PWM/Servo Driver*.
https://learn.adafruit.com/16-channel-pwm-servo-driver

Ogata, K. (1995). *Discrete-time control systems* (2.ª ed.). Prentice Hall.

Scikit-learn developers. (s. f.). *Neural network models (supervised)*.
https://scikit-learn.org/stable/modules/neural_networks_supervised.html

SciPy Community. (s. f.). *scipy.signal.cont2discrete*.
https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.cont2discrete.html

SciPy Community. (s. f.). *scipy.signal.place_poles*.
https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.place_poles.html

Spong, M. W., Hutchinson, S., & Vidyasagar, M. (2006). *Robot modeling and
control*. Wiley.
