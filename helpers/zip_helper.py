"""Armado del paquete de reproducción SG90, sin dependencias de Streamlit."""

import io
from pathlib import Path
import zipfile


def crear_zip_sg90(dir_hw: str | Path, trayectoria_json: bytes | None = None) -> bytes:
    dir_hw = Path(dir_hw)
    archivos = (
        ('entorno_entrenamiento_sg90.py', dir_hw / 'entorno_entrenamiento_sg90.py'),
        ('geometria_bloques_sg90.py', dir_hw / 'geometria_bloques_sg90.py'),
        ('hardware/enviar_trayectoria_sg90.py', dir_hw / 'enviar_trayectoria_sg90.py'),
        ('hardware/reproducir_simulacion_sg90.py', dir_hw / 'reproducir_simulacion_sg90.py'),
        ('hardware/control_vivo_sg90.py', dir_hw.parent / 'control_vivo_sg90.py'),
        # Arduino exige que el sketch esté en una carpeta con su mismo nombre.
        ('hardware/brazo_sg90/brazo_sg90.ino', dir_hw / 'brazo_sg90.ino'),
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for destino, origen in archivos:
            z.writestr(f'brazo_sg90_export/{destino}', origen.read_bytes())
        if trayectoria_json is not None:
            z.writestr('brazo_sg90_export/hardware/trayectoria.json', trayectoria_json)
        z.writestr('brazo_sg90_export/LEEME.txt', (
            'Reproduccion de la simulacion desde el PC por USB.\n'
            + ('Incluye trayectoria.json v2 con los pulsos nominales y tiempos calculados por la web.\n'
               if trayectoria_json is not None else
               'SIN TRAYECTORIA. Agrega puntos, simula y vuelve a exportar para incluirla.\n')
            + 'El firmware no ejecuta movimientos al descargar ni al cargar el sketch.\n'
            'Instala Adafruit PWM Servo Driver Library en Arduino IDE y calibra antes de mover.\n'
            'Conserva la calibracion PWM verificada del robot; el ejemplo usa 1000-2000 us.\n'
            'En una terminal, desde la carpeta hardware:\n'
            'python -m pip install pyserial\n'
            'python reproducir_simulacion_sg90.py --seco\n'
            'python reproducir_simulacion_sg90.py --puerto COM3\n'
            'Sustituye COM3 por tu puerto. loop:// es solo eco, no mueve hardware.\n'
            'El programa pide confirmacion y aplica la pose inicial sin rampa; espera 1 s antes del recorrido.\n'
            'Usa el firmware de este ZIP para las consignas en microsegundos. El PCA9685 aplica su propia resolucion.\n'
            'El ACK confirma recepcion, no posicion. Si el serial se retrasa, interrumpe sin recuperar en rafaga.\n'
            'Ctrl+C detiene el envio, no corta la alimentacion de los servos.\n'
        ))
    return buf.getvalue()
