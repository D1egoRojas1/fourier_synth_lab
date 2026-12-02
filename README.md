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
### Capa de Procesamiento Digital (`signal_processing.py`)

* **Banco de osciladores (`OscillatorBank`, `OscillatorState`)**:
  - Almacena los parámetros de los 12 armónicos ($k = 1 \dots 12$): habilitación, amplitud, fase, frecuencia fundamental $f_0$, frecuencia de muestreo $f_s$ y estado de protección de Nyquist.
  - Calcula los coeficientes teóricos de Fourier para las formas de onda preestablecidas (Sinusoidal, Cuadrada, Triangular, Diente de sierra) y convierte los coeficientes negativos en amplitud positiva con fase de $\pi\text{ rad}$.
  - Entrega instantáneas atómicas (`get_synthesis_snapshot()`) protegidas con `threading.RLock`.

* **Motor de síntesis (`SynthesisEngine`)**:
  - Implementa $x[n] = \sum_{k=1}^{K} A_k \sin(2\pi f_k n / f_s + \phi_k)$ con $f_k = k f_0$.
  - Mantiene acumuladores de fase continuos (`_phase_acc`) e interpolación lineal intra-bloque para amplitud y fase, eliminando saltos o clics cuando el usuario modifica controles durante la reproducción.
  - Provee `synthesize_static_signal()` para cálculos puntuales en los experimentos sin alterar la fase del flujo en vivo.

* **Analizador espectral (`SpectralAnalyzer`)**:
  - Implementa la DFT e IDFT matemáticas directas por bloques matriciales (`compute_dft`, `compute_idft`) y la FFT mediante NumPy, junto con la comparación numérica entre ambas.
  - Aplica ventanas (Hann o Rectangular) con compensación de ganancia coherente para normalizar el espectro unilateral en escala lineal y logarítmica (dB).
  - Gestiona la lectura/normalización a mono de archivos WAV, la selección del 100 %, 10 % y 1 % de componentes espectrales con simetría conjugada, la reconstrucción IDFT y el cálculo de MSE y SER (dB).

### Capa de Audio en Tiempo Real (`audio_engine.py`)

* **Búfer de muestras (`SampleBuffer`)**:
  - Búfer circular `float32` (32 768 muestras por defecto) protegido por `threading.Lock`.
  - Actúa como único punto de verdad compartida: recibe los bloques generados en el hilo de audio y entrega ventanas recientes al hilo gráfico.

* **Motor de audio (`AudioEngine`)**:
  - Administra `sounddevice.OutputStream` en mono `float32` a 48 000 Hz con bloques iniciales de 512 muestras.
  - Dentro de `_audio_callback` invoca a `SynthesisEngine.generate_block()`, aplica interpolación del volumen maestro, recorta picos superiores a $\pm 0.999$ para evitar saturación y escribe simultáneamente al DAC (`outdata`) y al `SampleBuffer`.
  - Expone `play_oneshot()` para reproducir señales WAV originales o reconstruidas sin mezclarlas con el flujo continuo.

### Capa de Interfaz Gráfica (`main.py`)

* **Monitor temporal (`TimeDomainMonitor`)**:
  - Renderiza en PyQtGraph el segmento más reciente extraído de `SampleBuffer` con estabilización opcional por cruce por cero, unidades en milisegundos y lectura de RMS y valor pico.

* **Interfaz gráfica y coordinación (`MainWindow` y paneles)**:
  - `MainWindow`: Coordina el ciclo de refresco a ~30 Hz mediante `QTimer`, enlaza los controles del panel izquierdo y distribuye las vistas en un `QSplitter` horizontal de tres zonas.
  - `OscillatorBankPanel` / `OscillatorRowWidget`: Panel derecho fijo con controles individuales en tiempo real y marcadores visuales de estado (`[> Nyquist]` o `[Aliasing]`).
  - `ReconstructionTab` y `ExperimentsTab`: Pestañas del panel central completamente desacopladas del flujo en vivo; pueden activarse o ocultarse comentando únicamente su registro en `_build_center_panel()`.


```

## Uso de la aplicación
PENDIENTE
