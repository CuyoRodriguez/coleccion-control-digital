# Cierre de retroalimentación — Actividad 15 / SG90

**Uso:** lista de revisión y material de preparación para Word. No sustituye la
consigna original, las mediciones del prototipo ni los archivos de evidencia.

## Alcance documental revisado

Los Markdown más recientes en
`Seccion_Proyecto_Six_Sigma/Contexto Chat Copilo` pertenecen al dashboard DMAIC
de reservas/CNC y no describen el brazo SG90. No se usaron como fuente de esta
actividad. La fuente del brazo es `v0.7/Contexto Chat Copilo` y el código
ejecutable de `v0.7`.

## Matriz de los criterios

| Criterio | Debe aparecer en la entrega | Evidencia actual | Estado antes de enviar |
|---|---|---|---|
| C1.1 | Acoplamiento de `M`, `C`, `G`; efecto de extender/plegar codo en `M11` | Derivación y valores nominales en el anexo | Listo como modelo; identificarlo como nominal |
| C1.2 | Entradas, cuatro estados y salidas con unidades | `τ1,τ2`; `x=[q1,q2,q̇1,q̇2]`; salida modelada `[q1,q2]` | Aclarar que no hay encoder externo disponible al código |
| C1.3 | FK, IK, espacio de estados, ZOH y supuestos | Fórmulas, `A,B,Φ,Γ`, geometría y parámetros en el anexo | Listo como simulación |
| C1.4 | Comparar y elegir exactamente una alternativa A/B/C de la consigna | El código implementa PID + Feedforward; no se encontró la consigna A/B/C en los Markdown revisados | **Pendiente:** transcribir A/B/C y mapear la elección, sin adivinar |
| C1.5 | Estabilidad, comparación, límites y resultado físico medido | Resultado simulado previo y polos nominales disponibles | **Parcial:** adjuntar mediciones físicas; no llamar al resultado simulado “prototipo” |
| C2.1 | Método seleccionado, `Φ`, `Γ`, polos discretos y matriz `K` | Valores calculados desde el helper y verificados por eigenvalores | Listo para el diseño virtual; describir saturación y pose de linealización |
| C2.2 | Qué controlador mueve la referencia y qué recibe el hardware | Firmware Uno + PCA9685, CH0/CH1, consignas de posición; K/RNA sin envío | Listo si se distingue control simulado de ejecución del servo |
| C2.3 | Tabla/gráfica con error medido y procedimiento repetible | No hay dataset físico adjunto | **Pendiente:** filmar/calibrar/medir y anexar resultados originales |
| C3.1 | Foto propia completa y etapas de construcción/cableado | No hay fotografías adjuntas a esta carpeta | **Pendiente:** agregar fotos no recortadas, identificadas y propias |
| C3.2 | Dos videos que identifiquen explícitamente la operación física | No se hallaron enlaces de video en los Markdown del brazo | **Pendiente:** confirmar URLs y títulos, no inventarlos |
| C4.1 | Citas en el texto y bibliografía alfabética | Referencias técnicas incluidas en el anexo | Integrar citas en el cuerpo de Word y añadir la consigna/fuentes del curso |
| C4.2 | Diagramas coherentes, cableado correcto y figuras sin duplicar/omitir | La arquitectura se describe; no se adjuntó el documento Word actual | Revisar el Word final, sus llamadas y leyendas automáticas |
| C4.3 | Código explicado, unidades, interfaces y trazabilidad | Anexo con extracto, unidades y rutas al código ejecutable | Adjuntar el anexo y citar la versión/commit que se presente |

## Texto técnico que puede integrarse al informe

El modelo virtual representa un manipulador planar de dos articulaciones con
eslabones nominales de 100 mm y masas nominales de 50 g. La dinámica usa
`M(q)q̈ + C(q,q̇)q̇ + G(q) + Bv q̇ = τ`. El cambio de `q2` modifica el término
`m2 L1 L2 cos(q2)` de `M11`: acercar el codo a extensión aumenta la inercia
aparente respecto al hombro y plegarlo la reduce. Para los extremos de consigna
de 5° y 170°, el modelo calcula `M11 = 1.33143×10⁻³` y
`0.34093×10⁻³ kg·m²`, respectivamente.

El estado linealizado es `x=[δq1,δq2,δq̇1,δq̇2]ᵀ`, la entrada es el torque
incremental `[δτ1,δτ2]ᵀ`, y la salida matemática es la posición articular.
Se linealiza alrededor de `[90°,90°]`, se discretiza con ZOH a 20 ms y se
asignan los polos discretos descritos en el anexo. Esa estabilidad pertenece al
modelo lineal local nominal; no prueba estabilidad global ni desempeño físico.

En el flujo real del proyecto, el Arduino Uno comunica por I²C con el PCA9685:
CH0 corresponde al hombro y CH1 al codo. La aplicación envía consignas de
posición; el firmware no recibe la matriz `K`, ni torques, ni lecturas de un
encoder externo. Por ello, K y la RNA son opciones virtuales. La MLP SG90
actual aproxima cinemática inversa y también se bloquea para exportación/USB.
El PID + Feedforward puede calcular trayectorias, pero no debe describirse como
un controlador de torque externo instalado en los servos.

## Decisión entre A/B/C — completar con la consigna

La consigna oficial con la definición de las tres opciones no está en la
carpeta revisada. Antes de entregar, copiar su redacción exacta y completar:

| Opción | Redacción literal de la consigna | Ventaja / limitación para este SG90 |
|---|---|---|
| A | `[copiar]` | `[analizar con fuente]` |
| B | `[copiar]` | `[analizar con fuente]` |
| C | `[copiar]` | `[analizar con fuente]` |

**Opción elegida:** `[A/B/C]`
**Justificación de selección:** `[comparar criterios, sensores, actuadores,
tiempo, límites y disponibilidad real]`
**Adaptación al SG90:** `[definir entradas, salidas, unidades, medición y qué
se implementó]`

PID + Feedforward es el nombre de una implementación existente en el código;
no se debe llamar opción A, B o C salvo que la consigna lo establezca.

## Tabla mínima para resultados del prototipo

Registrar el ensayo sin fabricar valores. Conservar el video original, el JSON
enviado y el archivo de calibración usado.

| Ensayo | Control/consigna | Objetivo (mm) | Punta medida (mm) | Error geométrico (mm) | Error temporal (mm) | Repetición/observación |
|---|---|---:|---:|---:|---:|---|
| 1 | `[completar]` | `[x,y]` | `[x,y]` | `[calcular]` | `[calcular]` | `[completar]` |
| 2 | `[completar]` | `[x,y]` | `[x,y]` | `[calcular]` | `[calcular]` | `[completar]` |
| 3 | `[completar]` | `[x,y]` | `[x,y]` | `[calcular]` | `[calcular]` | `[completar]` |

Registrar también fecha, frecuencia de cámara, escala/perspectiva, coordenadas
de calibración, configuración de fuente, masa/herramienta, periodo solicitado y
fallas. No usar la tabla de KPI virtual como sustituto de estos datos.

## Evidencia visual pendiente

### Foto y construcción (C3.1)

- Foto general sin recortar: base, dos articulaciones, dos servos, bolígrafo,
  placa Arduino, PCA9685, fuente y conexiones visibles.
- Foto de cableado con etiquetas: I²C (`SDA=A4`, `SCL=A5` en Uno), alimentación
  lógica, `V+` externo, GND común, CH0 y CH1. No dibujar D9/D10 para esta versión.
- Una foto por etapa real de construcción, con pies de foto que expliquen qué
  se ensambló y qué se comprobó. No presentar renders como fotos.

### Videos (C3.2)

Antes de enviar, comprobar que ambos enlaces abren y que el video muestra el
brazo físico operando, no solo el simulador.

| Evidencia | Título recomendado (ajustar a lo que realmente muestra) | Enlace |
|---|---|---|
| Video 1 — recorrido | `Brazo SG90 físico en operación — PID + Feedforward — recorrido [fecha]` | `[pegar URL confirmada]` |
| Video 2 — prueba/medición | `Brazo SG90 físico — prueba repetida y medición de punta — [fecha]` | `[pegar URL confirmada]` |

Si un video no muestra claramente el controlador o la conexión, no afirmarlo en
el título ni en el texto.

## Figuras y consistencia (C4.2)

1. Insertar el diagrama cinemático con marcos, ejes, `L1`, `L2`, `q1`, `q2`.
2. Separar visualmente el lazo virtual de torque del flujo físico por
   consignas PWM.
3. Numerar figuras con la función automática de Word; no escribir números a
   mano. Comprobar que todas se citan en orden y que no se repite ni omite
   ninguna después de moverlas.
4. El diagrama de cableado debe coincidir con `brazo_sg90.ino`: Uno + PCA9685,
   I²C, CH0/CH1, fuente externa para V+ y tierras comunes.
5. Si se incluye el banco de resultados, rotularlo “Simulación” o “Medición
   física” y especificar la fuente de cada dato.

## Código y trazabilidad (C4.3)

Para cada listado de código en Word, añadir:

- Nombre de archivo y función; versión/commit de la que se extrajo.
- Propósito, entradas, salidas, dimensiones, unidades y saturaciones.
- Descripción de lo que hace el bloque y qué parte pertenece solo al modelo.
- Referencia desde el texto (“véase Anexo técnico, listado N”) y no solo una
  captura ilegible.

La fuente vigente está en `pages/8_Simulador_Brazo_SG90.py`,
`helpers/classical_control_helper.py` y `helpers/rna_sg90_helper.py`. Las
pruebas enfocadas no conectan al puerto ni mueven servos.

## Citas y bibliografía (C4.1)

- Mantener citas autor-año junto a ecuaciones, discretización, asignación de
  polos, MLP y hardware; no dejar las fuentes solo al final.
- Ordenar la lista por autor o entidad, alfabéticamente.
- Añadir la guía de Actividad 15 y las fuentes de curso que realmente se usaron.
- Citar la implementación como código del proyecto y la evidencia física como
  material propio, con fecha y enlace que se pueda verificar.
- No atribuir a los libros resultados, mediciones o parámetros que proceden del
  modelo local.

## Criterio de honestidad para el cierre

Con el contenido local es posible documentar el modelo, las ecuaciones, el
diseño virtual y la RNA experimental. **No es posible cerrar C1.4, C2.3, C3.1
ni C3.2 solo con código:** faltan la consigna A/B/C y evidencia física
confirmada. Adjuntar esos materiales antes de afirmar que la actividad quedó
lista para entrega.
