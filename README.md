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
python main.py --virtual-audio  # sin salida de sonido 
python -m pytest                # pruebas unitarias y de integración
```
Si no hay dispositivo de audio, la aplicación pasa automáticamente al reloj virtual y lo indica en la barra de estado.

## Arquitectura
```
main.py                     punto de entrada
src/config.py               parámetros por defecto (48 kHz, mono, float32, 440 Hz, bloques 512/4096, 20-30 Hz gráfico)
src/synthesis/              oscillator.py · synthesizer.py · fourier_series.py        (banco, mezclador, series)
src/audio/                  audio_engine.py · sample_buffer.py                         (SoundDevice, búfer circular)
src/analysis/               dft.py · fft_analyzer.py · windows.py · spectral_analysis.py
src/reconstruction/         idft.py · reconstruction_engine.py
src/experiments/            experiment_a|b|c.py · sampling_lab.py · plotting.py
src/gui/                    main_window.py · control_panel.py · oscillator_panel.py · waveform_plot.py
                            spectrum_plot.py · reconstruction_panel.py · lab_panel.py · style.py
src/utils/                  metrics.py · audio_loader.py · playback.py · plot_helpers.py
tests/  scripts/  docs/  results/  assets/
```

## Uso de la aplicación
PENDIENTE