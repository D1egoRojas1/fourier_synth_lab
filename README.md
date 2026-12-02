# Fourier Synth Lab

Sintetizador digital de audio y analizador espectral en tiempo real.
Aplicación de escritorio en Python que sintetiza señales con un banco de osciladores
las reproduce de forma continua, las analia con DFT/FFT y las reconstruye con la IDFT.

## Características
- Banco de 8 a 16 osciladores sinusoidales con frecuencia k·f₀, amplitud, fase, activación, acumulador de fase
- Formas de onda por series de Fourier: sinusoidal, cuadrada, triangular y diente de sierra
- Audio por bloques de 512 muestras con continuidad de fase, transiciones suaves, volumen inicial reducido y protección contra saturación
- Osciloscopio con disparo, analizador espectral, ventanas rectangular y Hann.
- DFT por definición comparada con la FFT
- Carga de WAV análisis y reconstrucción.
- Protección Nyquist para observar aliasing.

## Requisitos
Python 3.10 o superior. Librerías: NumPy, SciPy, SoundDevice (necesita PortAudio) PySide6, PyQtGraph, Matplotlib.

## Instalación
Windows (PowerShell):
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Linux / macOS:
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución
```
python main.py                  # usa el dispositivo de audio predeterminado

```
Si no hay dispositivo de audio, la aplicación pasa automáticamente al reloj virtual y lo indica en la barra de estado.

## Arquitectura
```
PENDIENTE
tests/  scripts/  docs/  results/  assets/
```

## Uso de la aplicación
PENDIENTE
