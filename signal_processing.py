"""
signal_processing.py
Módulos lógicos:
1. Banco de osciladores (OscillatorBank)
2. Motor de síntesis aditiva con continuidad de fase (SynthesisEngine)
3. Analizador espectral: DFT matemática, FFT, ventanas, picos, IDFT y métricas (SpectralAnalyzer)
"""

from __future__ import annotations  # Permite usar anotaciones de tipo modernas antes de que se evalúen en tiempo de ejecución.

import threading  # Provee cerrojos (RLock) para proteger el acceso concurrente entre el hilo de GUI y el hilo de audio.
import time  # Se utiliza para medir el tiempo de ejecución en milisegundos de la DFT y la FFT.
from dataclasses import dataclass  # Decorador que simplifica la creación de clases contenedoras de datos (OscillatorState).
from typing import Dict, List, Tuple  # Tipos genéricos para documentar diccionarios, listas y tuplas en las firmas.

import numpy as np  # Biblioteca principal para cálculo numérico, arreglos vectorizados y FFT.
from scipy import signal as scipy_signal  # Módulo de SciPy usado para generar ventanas (Hann) y detectar picos espectrales.
from scipy.io import wavfile  # Módulo de SciPy para leer archivos de audio WAV y obtener su frecuencia de muestreo y muestras.


WAVEFORM_TYPES = (  # Tupla constante con los nombres de las formas de onda disponibles en la interfaz.
    "Sinusoidal",  # Onda pura con un único componente en la frecuencia fundamental.
    "Cuadrada",  # Onda formada por armónicos impares con decaimiento 1/k.
    "Triangular",  # Onda formada por armónicos impares con decaimiento 1/k^2 y signo alternado.
    "Diente de sierra",  # Onda formada por armónicos pares e impares con decaimiento 1/k y signo alternado.
    "Personalizada",  # Modo que se activa cuando el usuario modifica manualmente cualquier oscilador.
)  # Cierra la tupla de formas de onda.


@dataclass  # Genera automáticamente __init__, __repr__ y comparación para la clase OscillatorState.
class OscillatorState:  # Representa el estado individual de un oscilador armónico dentro del banco.
    harmonic: int  # Número de armónico k (1 = fundamental, 2 = segundo armónico, etc.).
    enabled: bool  # Indica si el oscilador está activo (True) o silenciado (False).
    amplitude: float  # Amplitud lineal del oscilador (>= 0).
    phase: float  # Desplazamiento de fase inicial en radianes dentro del rango [0, 2*pi].


class OscillatorBank:  # Administra el conjunto de osciladores armónicos de manera segura entre hilos.
    """Administra la configuración de los osciladores armónicos de forma segura entre hilos."""  # Docstring de la clase.

    def __init__(  # Constructor del banco de osciladores con valores iniciales por defecto.
        self,  # Referencia a la instancia actual de OscillatorBank.
        num_oscillators: int = 12,  # Cantidad total de osciladores disponibles en el banco (por defecto 12).
        fundamental_freq: float = 440.0,  # Frecuencia fundamental inicial f0 en Hz (440 Hz = La4).
        sample_rate: int = 48000,  # Frecuencia de muestreo inicial fs en Hz.
        active_count: int = 8,  # Número inicial de osciladores habilitados por defecto.
    ) -> None:  # Indica que el constructor no retorna ningún valor.
        if num_oscillators < 8:  # Verifica que el banco cumpla el requisito mínimo de 8 osciladores configurables.
            raise ValueError("Se requieren al menos 8 osciladores configurables.")  # Lanza un error si se piden menos de 8.

        self._lock = threading.RLock()  # Crea un cerrojo reentrante para sincronizar lecturas y escrituras entre hilos.
        self.num_oscillators = num_oscillators  # Guarda la cantidad total de osciladores del banco.
        self.fundamental_freq = float(fundamental_freq)  # Almacena f0 como flotante de doble precisión.
        self.sample_rate = int(sample_rate)  # Almacena la frecuencia de muestreo fs como entero.
        self.active_count = min(int(active_count), num_oscillators)  # Asegura que el conteo activo no supere el total.
        self.nyquist_protection = True  # Activa por defecto la protección contra frecuencias >= fs/2 (aliasing).
        self.waveform = "Sinusoidal"  # Define la forma de onda inicial del sintetizador.

        self.oscillators: List[OscillatorState] = [  # Inicializa la lista de objetos OscillatorState del 1 al total.
            OscillatorState(  # Crea el estado de cada oscilador armónico k.
                harmonic=k,  # Asigna el número de armónico k.
                enabled=(k <= self.active_count),  # Habilita únicamente los primeros active_count osciladores.
                amplitude=(1.0 if k == 1 else 0.0),  # Asigna amplitud 1.0 a la fundamental y 0.0 al resto (onda sinusoidal).
                phase=0.0,  # Inicializa la fase de cada oscilador en 0 radianes.
            )  # Cierra la instanciación de OscillatorState.
            for k in range(1, num_oscillators + 1)  # Itera desde el armónico 1 hasta num_oscillators inclusive.
        ]  # Cierra la lista de osciladores.

    @staticmethod  # Define un método estático que no depende del estado de una instancia específica.
    def theoretical_fourier_term(waveform: str, harmonic: int) -> Tuple[float, float]:  # Calcula amplitud y fase teóricas de Fourier.
        """
        Calcula (amplitud >= 0, fase_rad) para el armónico k según la serie de Fourier.
        Los coeficientes negativos se representan con amplitud positiva y fase = pi rad.
        """  # Docstring del método estático.
        k = int(harmonic)  # Convierte el índice de armónico a entero por seguridad.
        if k < 1:  # Comprueba que el número de armónico sea válido (>= 1).
            return 0.0, 0.0  # Retorna amplitud y fase nulas si k no es válido.

        if waveform == "Sinusoidal":  # Caso 1: onda sinusoidal pura.
            return (1.0, 0.0) if k == 1 else (0.0, 0.0)  # Solo el armónico k=1 tiene amplitud 1.0; el resto es 0.

        if waveform == "Cuadrada":  # Caso 2: onda cuadrada según su serie de Fourier.
            if k % 2 == 1:  # Solo existen armónicos impares (k = 1, 3, 5, ...).
                return (4.0 / (np.pi * k)), 0.0  # Amplitud 4/(pi*k) y fase 0 radianes.
            return 0.0, 0.0  # Los armónicos pares tienen amplitud cero.

        if waveform == "Triangular":  # Caso 3: onda triangular según su serie de Fourier.
            if k % 2 == 1:  # Solo existen armónicos impares.
                m = (k - 1) // 2  # Índice auxiliar m = 0, 1, 2... para alternar el signo en cada impar.
                amp = 8.0 / ((np.pi ** 2) * (k ** 2))  # Amplitud teórica 8 / (pi^2 * k^2).
                phase = 0.0 if (m % 2 == 0) else float(np.pi)  # Signo positivo -> fase 0; signo negativo -> fase pi rad.
                return amp, phase  # Retorna la amplitud positiva y el desfase calculado.
            return 0.0, 0.0  # Los armónicos pares tienen amplitud cero.

        if waveform == "Diente de sierra":  # Caso 4: onda diente de sierra según su serie de Fourier.
            amp = 2.0 / (np.pi * k)  # Todos los armónicos (pares e impares) tienen amplitud 2/(pi*k).
            # Serie: (2/pi) * sum_{k=1..inf} ((-1)^(k+1) / k) * sin(k*w0*t)  # Fórmula de referencia de la serie.
            phase = 0.0 if (k % 2 == 1) else float(np.pi)  # Armónicos impares positivos (0 rad) y pares negativos (pi rad).
            return amp, phase  # Retorna amplitud y fase correspondientes.

        return 0.0, 0.0  # Valor por defecto si la forma de onda no coincide con ningún preset.

    def apply_waveform_preset(self, waveform: str) -> None:  # Aplica los coeficientes de Fourier de una forma de onda al banco.
        with self._lock:  # Bloquea el acceso concurrente mientras se actualizan todos los osciladores.
            self.waveform = waveform  # Registra el nombre de la forma de onda seleccionada.
            if waveform == "Personalizada":  # Si el modo es personalizado, no sobrescribe los valores del usuario.
                return  # Sale del método sin modificar amplitud ni fase.
            for idx, osc in enumerate(self.oscillators):  # Recorre cada oscilador del banco con su índice.
                amp, phase = self.theoretical_fourier_term(waveform, osc.harmonic)  # Obtiene el término teórico para el armónico k.
                osc.amplitude = float(amp)  # Asigna la amplitud calculada al oscilador.
                osc.phase = float(phase)  # Asigna la fase calculada al oscilador.
                osc.enabled = (idx + 1) <= self.active_count  # Activa el oscilador si está dentro del límite active_count.

    def set_fundamental_freq(self, freq: float) -> None:  # Cambia la frecuencia fundamental f0.
        with self._lock:  # Adquiere el cerrojo para actualizar f0 de forma atómica.
            self.fundamental_freq = max(1.0, float(freq))  # Garantiza que f0 sea al menos 1.0 Hz.

    def set_sample_rate(self, sample_rate: int) -> None:  # Actualiza la frecuencia de muestreo fs usada para calcular Nyquist.
        with self._lock:  # Adquiere el cerrojo antes de modificar fs.
            self.sample_rate = max(1000, int(sample_rate))  # Establece un mínimo seguro de 1000 Hz.

    def set_active_count(self, count: int) -> None:  # Cambia cuántos osciladores consecutivos desde k=1 están habilitados.
        with self._lock:  # Adquiere el cerrojo.
            self.active_count = max(1, min(int(count), self.num_oscillators))  # Acota el valor entre 1 y num_oscillators.
            for idx, osc in enumerate(self.oscillators):  # Recorre todos los osciladores.
                osc.enabled = (idx + 1) <= self.active_count  # Activa los primeros active_count y desactiva los demás.

    def set_nyquist_protection(self, enabled: bool) -> None:  # Activa o desactiva el filtro de protección contra aliasing.
        with self._lock:  # Adquiere el cerrojo.
            self.nyquist_protection = bool(enabled)  # Almacena el estado booleano de la protección de Nyquist.

    def update_oscillator(  # Actualiza parámetros individuales de un oscilador en tiempo real.
        self,  # Referencia a la instancia.
        index: int,  # Índice base 0 del oscilador dentro de self.oscillators.
        enabled: bool | None = None,  # Nuevo estado de activación (o None para no modificarlo).
        amplitude: float | None = None,  # Nueva amplitud (o None para no modificarla).
        phase: float | None = None,  # Nueva fase en radianes (o None para no modificarla).
        mark_custom: bool = True,  # Indica si el cambio debe marcar la forma de onda como "Personalizada".
    ) -> None:  # No retorna valor.
        with self._lock:  # Adquiere el cerrojo para evitar lecturas inconsistentes desde el hilo de audio.
            if not (0 <= index < self.num_oscillators):  # Valida que el índice esté dentro del rango del banco.
                return  # Ignora índices inválidos sin lanzar excepción.
            osc = self.oscillators[index]  # Obtiene la referencia al oscilador objetivo.
            if enabled is not None:  # Si se proporcionó nuevo estado habilitado/deshabilitado...
                osc.enabled = bool(enabled)  # ...actualiza la bandera enabled.
            if amplitude is not None:  # Si se proporcionó nueva amplitud...
                osc.amplitude = max(0.0, float(amplitude))  # ...la asigna evitando valores negativos.
            if phase is not None:  # Si se proporcionó nueva fase...
                osc.phase = float(phase) % (2.0 * np.pi)  # ...la normaliza al intervalo [0, 2*pi).
            if mark_custom:  # Si la edición proviene del usuario...
                self.waveform = "Personalizada"  # ...cambia el modo actual a "Personalizada".

    def set_custom_two_tone(  # Configura rápidamente la señal de dos componentes del Experimento B.
        self, fundamental_freq: float, amp_main: float, phase_third: float  # Recibe f0, amplitud A y fase phi del 3er armónico.
    ) -> None:  # No retorna valor.
        """Configura el banco para reproducir el Experimento B en tiempo real."""  # Docstring del método.
        with self._lock:  # Adquiere el cerrojo para configurar todos los osciladores en un solo bloque atómico.
            self.fundamental_freq = float(fundamental_freq)  # Fija la frecuencia fundamental solicitada.
            self.active_count = 3  # Ajusta el contador lógico hasta el tercer armónico.
            self.waveform = "Personalizada"  # Marca la configuración como personalizada.
            for idx, osc in enumerate(self.oscillators):  # Recorre todos los osciladores del banco.
                k = osc.harmonic  # Obtiene el número de armónico k del oscilador actual.
                if k == 1:  # Para la componente fundamental (w0)...
                    osc.enabled = True  # ...habilita el oscilador 1.
                    osc.amplitude = float(amp_main)  # ...asigna la amplitud A.
                    osc.phase = 0.0  # ...fija su fase en 0 rad.
                elif k == 3:  # Para el tercer armónico (3*w0)...
                    osc.enabled = True  # ...habilita el oscilador 3.
                    osc.amplitude = float(amp_main) * 0.5  # ...asigna amplitud A/2 según la fórmula del Experimento B.
                    osc.phase = float(phase_third) % (2.0 * np.pi)  # ...asigna el desfase phi normalizado a [0, 2*pi).
                else:  # Para cualquier otro armónico (k != 1 y k != 3)...
                    osc.enabled = False  # ...lo deshabilita.
                    osc.amplitude = 0.0  # ...pone su amplitud en 0.
                    osc.phase = 0.0  # ...pone su fase en 0.

    def get_synthesis_snapshot(  # Toma una copia instantánea segura de todos los parámetros para el callback de audio.
        self,  # Referencia a la instancia.
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:  # Tipo de retorno con 4 arreglos NumPy y fs.
        """
        Retorna arreglos atómicos para síntesis:
        (frecuencias_Hz, amplitudes_efectivas, fases_rad, excede_nyquist, sample_rate)
        """  # Docstring explicativo.
        with self._lock:  # Bloquea brevemente para leer un estado consistente sin mezclar cambios a medias.
            fs = self.sample_rate  # Copia la frecuencia de muestreo actual.
            nyquist = fs * 0.5  # Calcula la frecuencia límite de Nyquist (fs / 2).
            freqs = np.empty(self.num_oscillators, dtype=np.float64)  # Reserva el arreglo de frecuencias f_k.
            amps = np.empty(self.num_oscillators, dtype=np.float64)  # Reserva el arreglo de amplitudes efectivas A_k.
            phases = np.empty(self.num_oscillators, dtype=np.float64)  # Reserva el arreglo de fases phi_k.
            over_nyquist = np.zeros(self.num_oscillators, dtype=bool)  # Reserva arreglo booleano para marcar si f_k >= fs/2.

            for i, osc in enumerate(self.oscillators):  # Recorre cada oscilador del banco.
                fk = osc.harmonic * self.fundamental_freq  # Calcula la frecuencia armónica f_k = k * f_0.
                freqs[i] = fk  # Almacena f_k en el arreglo de frecuencias.
                phases[i] = osc.phase  # Almacena la fase del oscilador.
                exceeds = fk >= nyquist  # Evalúa si f_k viola la condición estricta f_k < fs/2.
                over_nyquist[i] = exceeds  # Guarda el resultado de la verificación de Nyquist.

                if not osc.enabled or (self.nyquist_protection and exceeds):  # Si está apagado o bloqueado por Nyquist...
                    amps[i] = 0.0  # ...su amplitud efectiva para síntesis es 0.0.
                else:  # Si está habilitado y permitido...
                    amps[i] = osc.amplitude  # ...usa su amplitud configurada.

            return freqs, amps, phases, over_nyquist, fs  # Devuelve todos los arreglos y la frecuencia de muestreo.

    def get_ui_state(self) -> Dict:  # Empaqueta el estado del banco en un diccionario legible para actualizar la interfaz.
        with self._lock:  # Adquiere el cerrojo.
            nyquist = self.sample_rate * 0.5  # Calcula el límite de Nyquist actual.
            rows = []  # Lista que contendrá los diccionarios de estado de cada fila de oscilador.
            for osc in self.oscillators:  # Recorre todos los osciladores.
                fk = osc.harmonic * self.fundamental_freq  # Calcula la frecuencia f_k correspondiente.
                rows.append(  # Añade el estado individual del oscilador a la lista.
                    {  # Diccionario con los campos mostrados en el panel derecho.
                        "harmonic": osc.harmonic,  # Número de armónico.
                        "enabled": osc.enabled,  # Si el checkbox está marcado.
                        "amplitude": osc.amplitude,  # Valor configurado de amplitud.
                        "phase": osc.phase,  # Valor configurado de fase.
                        "freq": fk,  # Frecuencia en Hz.
                        "over_nyquist": fk >= nyquist,  # Indicador para resaltar alertas de Nyquist/aliasing en la GUI.
                    }  # Cierra el diccionario de la fila.
                )  # Cierra el append.
            return {  # Retorna el diccionario global del banco para sincronizar la UI.
                "fundamental_freq": self.fundamental_freq,  # Frecuencia fundamental actual.
                "sample_rate": self.sample_rate,  # Frecuencia de muestreo actual.
                "active_count": self.active_count,  # Cantidad de osciladores activos.
                "nyquist_protection": self.nyquist_protection,  # Estado de la protección de Nyquist.
                "waveform": self.waveform,  # Forma de onda seleccionada.
                "nyquist_limit": nyquist,  # Valor de fs/2 en Hz.
                "oscillators": rows,  # Lista de estados de todos los osciladores.
            }  # Cierra el diccionario retornado.


class SynthesisEngine:  # Genera bloques continuos de audio y señales estáticas mediante síntesis aditiva.
    """
    Motor de síntesis aditiva por bloques con acumuladores de fase continuos
    e interpolación de parámetros para evitar clics o saltos de fase.
    """  # Docstring de la clase.

    def __init__(self, num_oscillators: int = 12) -> None:  # Constructor del motor de síntesis.
        self.num_oscillators = num_oscillators  # Guarda cuántos acumuladores de fase debe mantener.
        self._phase_acc = np.zeros(num_oscillators, dtype=np.float64)  # Acumulador continuo de fase theta_k por oscilador.
        self._prev_amps = np.zeros(num_oscillators, dtype=np.float64)  # Amplitud del bloque anterior para interpolación suave.
        self._prev_phases = np.zeros(num_oscillators, dtype=np.float64)  # Fase del bloque anterior para transiciones sin saltos.

    def reset_state(self) -> None:  # Reinicia los acumuladores internos del motor de síntesis.
        self._phase_acc.fill(0.0)  # Pone a cero todos los acumuladores de fase.
        self._prev_amps.fill(0.0)  # Pone a cero las amplitudes previas.
        self._prev_phases.fill(0.0)  # Pone a cero las fases previas.

    def generate_block(self, num_samples: int, bank: OscillatorBank) -> np.ndarray:  # Genera un bloque de num_samples muestras.
        """
        Genera un bloque de audio manteniendo continuidad de fase entre bloques:
        x[n] = sum_{k=1}^K A_k * sin(theta_k[n] + phi_k)
        """  # Docstring del método.
        freqs, target_amps, target_phases, _, sample_rate = bank.get_synthesis_snapshot()  # Obtiene parámetros actuales del banco.
        n_idx = np.arange(num_samples, dtype=np.float64)  # Vector de índices de muestra [0, 1, ..., num_samples-1].
        output = np.zeros(num_samples, dtype=np.float64)  # Inicializa en cero el búfer de salida donde se sumarán los armónicos.
        two_pi = 2.0 * np.pi  # Precalcula la constante 2*pi para evitar multiplicaciones repetidas.

        for i in range(self.num_oscillators):  # Procesa cada oscilador i de 0 a num_oscillators-1.
            a0 = self._prev_amps[i]  # Amplitud al final del bloque anterior.
            a1 = target_amps[i]  # Amplitud objetivo para el bloque actual.
            fk = freqs[i]  # Frecuencia del oscilador i en Hz.
            delta_theta = two_pi * fk / float(sample_rate)  # Incremento de fase por muestra (2*pi*f_k/f_s).

            if a0 == 0.0 and a1 == 0.0:  # Si el oscilador estuvo y sigue estando silenciado, evita calcular senos.
                # Mantener sincronizado el acumulador aunque el oscilador esté silenciado  # Comentario explicativo.
                self._phase_acc[i] = (self._phase_acc[i] + delta_theta * num_samples) % two_pi  # Avanza la fase acumulada del bloque.
                self._prev_phases[i] = target_phases[i]  # Actualiza la fase previa registrada.
                continue  # Pasa directamente al siguiente oscilador.

            # Rampa lineal de amplitud para evitar discontinuidades al activar/desactivar o mover sliders  # Comentario explicativo.
            if a0 == a1:  # Si la amplitud no cambió entre bloques...
                amp_env = a1  # ...usa un escalar constante (más rápido).
            else:  # Si la amplitud cambió...
                amp_env = np.linspace(a0, a1, num_samples, endpoint=False, dtype=np.float64)  # ...interpola linealmente de a0 a a1.

            # Rampa suave del desplazamiento de fase por el camino más corto en [-pi, pi]  # Comentario explicativo.
            p0 = self._prev_phases[i]  # Desfase phi previo.
            p1 = target_phases[i]  # Desfase phi nuevo.
            diff_p = (p1 - p0 + np.pi) % two_pi - np.pi  # Calcula la diferencia angular mínima dentro de [-pi, pi].
            if abs(diff_p) < 1e-9:  # Si prácticamente no hubo cambio de fase...
                phi_env = p1  # ...usa el valor escalar directamente.
            else:  # Si el usuario movió la fase...
                phi_env = p0 + np.linspace(0.0, diff_p, num_samples, endpoint=False, dtype=np.float64)  # ...interpola la fase suavemente.

            inst_phase = self._phase_acc[i] + delta_theta * n_idx + phi_env  # Fase instantánea completa en cada muestra del bloque.
            output += amp_env * np.sin(inst_phase)  # Suma la contribución sinusoidal A_k * sin(...) a la señal resultante.

            self._phase_acc[i] = (self._phase_acc[i] + delta_theta * num_samples) % two_pi  # Guarda la fase final módulo 2*pi para el siguiente bloque.
            self._prev_amps[i] = a1  # Almacena la amplitud alcanzada para el próximo bloque.
            self._prev_phases[i] = p1  # Almacena la fase alcanzada para el próximo bloque.

        return output  # Retorna el bloque sintetizado completo en float64.

    @staticmethod  # Método estático independiente del estado en tiempo real.
    def synthesize_static_signal(  # Genera una señal completa de longitud fija para cálculos experimentales.
        freqs: np.ndarray,  # Arreglo con las frecuencias f_k en Hz.
        amps: np.ndarray,  # Arreglo con las amplitudes A_k.
        phases: np.ndarray,  # Arreglo con las fases iniciales phi_k en radianes.
        sample_rate: int,  # Frecuencia de muestreo f_s en Hz.
        num_samples: int,  # Cantidad total de muestras N a generar.
    ) -> np.ndarray:  # Retorna el vector de la señal resultante.
        """
        Implementación explícita de la ecuación de síntesis aditiva para análisis estático:
        x[n] = sum_k A_k * sin(2 * pi * f_k * n / f_s + phi_k)
        """  # Docstring del método.
        n = np.arange(num_samples, dtype=np.float64)  # Crea el vector discreto de tiempo n = [0, 1, ..., N-1].
        signal_out = np.zeros(num_samples, dtype=np.float64)  # Inicializa la señal acumulada en ceros.
        for fk, ak, phik in zip(freqs, amps, phases):  # Recorre cada terna (frecuencia, amplitud, fase).
            if ak != 0.0:  # Solo evalúa el seno si la amplitud no es nula.
                signal_out += ak * np.sin(2.0 * np.pi * fk * n / float(sample_rate) + phik)  # Suma el armónico k según la ecuación exacta.
        return signal_out  # Devuelve la señal discreta sintetizada.


class SpectralAnalyzer:  # Implementa análisis de Fourier (DFT/FFT), detección de armónicos e IDFT de archivos WAV.
    """
    Implementa DFT matemática directa, IDFT matemática directa, FFT con NumPy,
    comparación espectral, detección de armónicos y reconstrucción de archivos WAV.
    """  # Docstring de la clase.

    @staticmethod  # Método estático auxiliar para crear ventanas temporales.
    def get_window(window_type: str, length: int) -> np.ndarray:  # Retorna un vector ventana de longitud N.
        if window_type == "Hann":  # Si se eligió la ventana de Hann...
            return scipy_signal.windows.hann(length, sym=False).astype(np.float64)  # ...genera una ventana Hann periódica (sym=False) para análisis FFT.
        return np.ones(length, dtype=np.float64)  # En caso contrario ("Rectangular"), devuelve un vector de unos.

    @staticmethod  # Método estático que calcula la DFT sin usar FFT.
    def compute_dft(signal: np.ndarray, num_bins: int | None = None) -> np.ndarray:  # Calcula X[k] por definición matemática.
        """
        Transformada Discreta de Fourier mediante su definición matemática:
        X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * k * n / N)
        Ejecutada en bloques de frecuencia para controlar el consumo de memoria.
        """  # Docstring explicativo.
        x = np.asarray(signal, dtype=np.float64)  # Asegura que la señal de entrada sea un arreglo NumPy float64.
        n_len = x.shape[0]  # Obtiene la longitud N de la señal.
        total_k = n_len if num_bins is None else min(int(num_bins), n_len)  # Determina cuántos bins k calcular (todos o solo unilaterales).
        n = np.arange(n_len, dtype=np.float64)  # Crea el vector de índices temporales n = 0..N-1.
        spectrum = np.empty(total_k, dtype=np.complex128)  # Reserva el arreglo complejo de salida para los coeficientes X[k].

        chunk_size = 256  # Define el tamaño de bloque de filas k para no crear una matriz N x N gigante en RAM.
        for k_start in range(0, total_k, chunk_size):  # Itera sobre los bins de frecuencia en bloques de 256.
            k_end = min(k_start + chunk_size, total_k)  # Calcula el límite superior del bloque actual.
            k = np.arange(k_start, k_end, dtype=np.float64)[:, None]  # Vector columna con los índices k del bloque actual.
            kernel = np.exp(-2j * np.pi * k * n[None, :] / float(n_len))  # Matriz de exponenciales complejas exp(-j*2*pi*k*n/N).
            spectrum[k_start:k_end] = kernel @ x  # Producto matriz-vector que ejecuta la sumatoria de la DFT para esos k.

        return spectrum  # Retorna el espectro complejo calculado.

    @staticmethod  # Método estático que calcula la IDFT por definición matemática.
    def compute_idft(spectrum: np.ndarray) -> np.ndarray:  # Reconstruye x[n] a partir de X[k].
        """
        Transformada Discreta de Fourier Inversa mediante su definición matemática:
        x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(j * 2 * pi * k * n / N)
        """  # Docstring explicativo.
        x_spec = np.asarray(spectrum, dtype=np.complex128)  # Asegura que el espectro de entrada sea complejo de 128 bits.
        n_len = x_spec.shape[0]  # Obtiene el número total de puntos N del espectro.
        k = np.arange(n_len, dtype=np.float64)  # Vector de índices de frecuencia k = 0..N-1.
        reconstructed = np.empty(n_len, dtype=np.complex128)  # Reserva memoria para la señal reconstruida.

        chunk_size = 256  # Procesa en lotes de 256 muestras temporales para controlar el uso de memoria.
        for n_start in range(0, n_len, chunk_size):  # Recorre los índices temporales n por bloques.
            n_end = min(n_start + chunk_size, n_len)  # Límite superior del bloque temporal actual.
            n = np.arange(n_start, n_end, dtype=np.float64)[:, None]  # Vector columna con los índices n del bloque.
            kernel = np.exp(2j * np.pi * n * k[None, :] / float(n_len))  # Matriz exponencial inversa exp(+j*2*pi*n*k/N).
            reconstructed[n_start:n_end] = (kernel @ x_spec) / float(n_len)  # Multiplica por X[k] y divide entre N.

        return np.real(reconstructed)  # Devuelve únicamente la parte real (eliminando residuo imaginario ~1e-16).

    @staticmethod  # Método estático para normalizar amplitudes de espectro de un solo lado.
    def _normalize_unilateral(  # Convierte magnitudes DFT/FFT crudas a amplitudes físicas reales.
        x_uni: np.ndarray, n_len: int, window: np.ndarray  # Recibe bins unilaterales, longitud N y ventana usada.
    ) -> np.ndarray:  # Retorna el arreglo de magnitudes normalizadas.
        """Normaliza el espectro unilateral compensando la ganancia coherente de la ventana."""  # Docstring del método.
        coherent_gain = float(np.mean(window))  # Calcula el promedio de la ventana para compensar la atenuación de amplitud.
        if coherent_gain <= 0.0:  # Previene división por cero si se pasara una ventana inválida.
            coherent_gain = 1.0  # Valor de respaldo seguro.
        mag = np.abs(x_uni) / (float(n_len) * coherent_gain)  # Obtiene la magnitud dividida por N y la ganancia coherente.
        if n_len > 2:  # Si hay frecuencias positivas interiores además de DC (y Nyquist)...
            if n_len % 2 == 0:  # Si N es par, el último bin es la frecuencia de Nyquist y no se duplica.
                mag[1:-1] *= 2.0  # Duplica los bins interiores para sumar la energía del espectro negativo simétrico.
            else:  # Si N es impar, no existe bin exacto de Nyquist.
                mag[1:] *= 2.0  # Duplica todos los bins desde k=1 hasta el final.
        return mag  # Retorna el espectro de magnitud unilateral normalizado.

    def analyze_spectrum(  # Ejecuta el análisis espectral completo (magnitud, fase, picos y comparación DFT/FFT).
        self,  # Referencia a la instancia.
        signal: np.ndarray,  # Señal temporal real a analizar.
        sample_rate: int,  # Frecuencia de muestreo fs en Hz.
        window_type: str = "Hann",  # Tipo de ventana ("Hann" o "Rectangular").
        method: str = "FFT (NumPy)",  # Método de cálculo ("FFT (NumPy)", "DFT (Matemática)" o comparación).
        fundamental_hint: float | None = None,  # Pista opcional de f0 para localizar la fundamental en el espectro.
        phase_threshold_ratio: float = 0.02,  # Umbral relativo de magnitud (2%) debajo del cual se oculta el ruido de fase.
    ) -> Dict:  # Retorna un diccionario con todos los resultados espectrales.
        x = np.asarray(signal, dtype=np.float64)  # Convierte la señal de entrada a arreglo NumPy float64.
        n_len = x.shape[0]  # Obtiene la longitud del bloque de análisis N.
        window = self.get_window(window_type, n_len)  # Genera la ventana seleccionada de longitud N.
        xw = x * window  # Aplica la ventana multiplicando punto a punto con la señal.

        freqs = np.fft.rfftfreq(n_len, d=1.0 / float(sample_rate))  # Calcula el eje de frecuencias en Hz para el espectro unilateral.
        n_uni = freqs.shape[0]  # Número de bins unilaterales (N//2 + 1).

        t0 = time.perf_counter()  # Inicia el cronómetro de alta precisión.
        if method == "DFT (Matemática)":  # Si se seleccionó únicamente la DFT directa...
            x_uni = self.compute_dft(xw, num_bins=n_uni)  # ...calcula los n_uni bins con la fórmula matemática.
            elapsed_ms = (time.perf_counter() - t0) * 1000.0  # Calcula el tiempo empleado en milisegundos.
            fft_mag = None  # No hay curva secundaria de comparación.
            dft_fft_max_err = None  # No hay error comparativo que reportar.
            fft_time_ms = None  # No se ejecutó FFT.
            dft_time_ms = elapsed_ms  # Registra el tiempo de la DFT.
        elif method == "Comparar DFT vs FFT":  # Si se pidió comparar ambas implementaciones...
            x_dft_full = self.compute_dft(xw)  # ...calcula la DFT completa de N puntos.
            dft_time_ms = (time.perf_counter() - t0) * 1000.0  # Mide la duración de la DFT en ms.

            t1 = time.perf_counter()  # Inicia segundo cronómetro para la FFT.
            x_fft_full = np.fft.fft(xw)  # Calcula la FFT completa de N puntos usando NumPy.
            fft_time_ms = (time.perf_counter() - t1) * 1000.0  # Mide la duración de la FFT en ms.

            dft_fft_max_err = float(np.max(np.abs(x_dft_full - x_fft_full)))  # Obtiene la diferencia máxima absoluta entre DFT y FFT.
            x_uni = x_fft_full[:n_uni]  # Toma la mitad unilateral de la FFT como espectro principal.
            fft_mag = self._normalize_unilateral(x_dft_full[:n_uni], n_len, window)  # Normaliza la curva de la DFT para graficarla encima.
        else:  # Caso por defecto: "FFT (NumPy)".
            x_uni = np.fft.rfft(xw)  # Calcula la FFT real unilateral optimizada de NumPy.
            fft_time_ms = (time.perf_counter() - t0) * 1000.0  # Mide el tiempo de cómputo en ms.
            dft_time_ms = None  # No se ejecutó DFT.
            fft_mag = None  # No hay curva de comparación.
            dft_fft_max_err = None  # No hay cálculo de error comparativo.

        mag = self._normalize_unilateral(x_uni, n_len, window)  # Normaliza el espectro unilateral de magnitud.
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))  # Convierte la magnitud a decibeles (20*log10) evitando log(0).

        raw_phase = np.angle(x_uni)  # Extrae la fase en radianes [-pi, pi] de cada bin complejo.
        max_mag = float(np.max(mag)) if mag.size > 0 else 0.0  # Encuentra el pico máximo de magnitud del espectro.
        threshold = max(max_mag * phase_threshold_ratio, 1e-5)  # Calcula el umbral mínimo para considerar un bin significativo.
        significant_mask = mag >= threshold  # Máscara booleana con los bins que tienen energía real (no ruido numérico).
        masked_phase = np.where(significant_mask, raw_phase, 0.0)  # Conserva la fase en bins significativos y pone 0 en el resto.

        # Detección de picos directamente sobre el espectro calculado  # Comentario explicativo.
        detected_peaks: List[Tuple[float, float]] = []  # Lista de tuplas (frecuencia_Hz, magnitud) de los picos hallados.
        detected_f0 = 0.0  # Inicializa la frecuencia fundamental detectada en 0 Hz.
        if max_mag > 1e-5:  # Solo busca picos si la señal tiene energía apreciable.
            min_dist = max(1, int(round(15.0 * n_len / float(sample_rate))))  # Distancia mínima entre picos equivalente a ~15 Hz.
            peak_indices, _ = scipy_signal.find_peaks(  # Busca máximos locales en el espectro de magnitud.
                mag, height=max(max_mag * 0.03, 1e-4), distance=min_dist  # Exige al menos 3% del máximo y separación min_dist.
            )  # Cierra la llamada a find_peaks.
            for idx in peak_indices:  # Recorre los índices de los picos encontrados.
                detected_peaks.append((float(freqs[idx]), float(mag[idx])))  # Guarda su frecuencia en Hz y magnitud.

            if detected_peaks:  # Si se encontró al menos un pico espectral...
                # Ordenar picos por frecuencia ascendente para identificar fundamental real  # Comentario explicativo.
                peaks_by_freq = sorted(detected_peaks, key=lambda p: p[0])  # Ordena los picos de menor a mayor frecuencia.
                if fundamental_hint is not None and fundamental_hint > 0.0:  # Si se conoce una pista aproximada de f0...
                    nearest = min(  # Busca el pico detectado más cercano a fundamental_hint.
                        peaks_by_freq,  # Lista de picos candidatos.
                        key=lambda p: abs(p[0] - fundamental_hint),  # Criterio: menor distancia en Hz respecto a f0.
                    )  # Cierra la búsqueda del pico más cercano.
                    if abs(nearest[0] - fundamental_hint) <= max(25.0, 2.5 * sample_rate / n_len):  # Si está dentro de tolerancia...
                        detected_f0 = nearest[0]  # ...asigna ese pico como la frecuencia fundamental detectada.
                    else:  # Si la fundamental fue desactivada o está muy lejos...
                        detected_f0 = max(detected_peaks, key=lambda p: p[1])[0]  # ...toma el pico de mayor magnitud como principal.
                else:  # Si no se dio ninguna pista de frecuencia fundamental...
                    detected_f0 = max(detected_peaks, key=lambda p: p[1])[0]  # ...elige el pico dominante en magnitud.

        return {  # Retorna el paquete completo de resultados del análisis espectral.
            "freqs": freqs,  # Eje X de frecuencias en Hz.
            "magnitude": mag,  # Espectro de magnitud en escala lineal.
            "magnitude_db": mag_db,  # Espectro de magnitud en escala logarítmica (dB).
            "phase": raw_phase,  # Fase cruda en radianes de todos los bins.
            "phase_masked": masked_phase,  # Fase filtrada (cero donde no hay componente significativa).
            "significant_mask": significant_mask,  # Máscara booleana para graficar puntos de fase válidos.
            "detected_f0": detected_f0,  # Frecuencia fundamental identificada en el espectro.
            "detected_peaks": detected_peaks,  # Lista de picos (frecuencia, magnitud) detectados.
            "dft_magnitude": fft_mag,  # Magnitud de la DFT en modo comparación (o None).
            "dft_time_ms": dft_time_ms,  # Tiempo de cómputo de la DFT en ms (o None).
            "fft_time_ms": fft_time_ms,  # Tiempo de cómputo de la FFT en ms (o None).
            "dft_fft_max_error": dft_fft_max_err,  # Diferencia máxima entre DFT y FFT (o None).
        }  # Cierra el diccionario retornado.

    @staticmethod  # Método estático auxiliar para medir armónicos en los experimentos.
    def measure_harmonic_amplitudes(  # Mide frecuencia, amplitud y fase experimentales alrededor de cada k*f0.
        freqs: np.ndarray,  # Vector de frecuencias del espectro en Hz.
        mag: np.ndarray,  # Vector de magnitudes normalizadas.
        phase: np.ndarray,  # Vector de fases en radianes.
        fundamental_freq: float,  # Frecuencia fundamental esperada f0.
        num_harmonics: int,  # Cantidad de armónicos k=1..K a medir.
        tolerance_hz: float = 25.0,  # Ventana de búsqueda en ±Hz alrededor de k*f0.
    ) -> List[Tuple[int, float, float, float]]:  # Lista de tuplas (k, freq_medida, amp_medida, fase_medida).
        """
        Extrae (armónico, freq_medida, amplitud_medida, fase_medida) desde el espectro calculado.
        """  # Docstring del método.
        results = []  # Lista acumuladora de mediciones armónicas.
        for k in range(1, num_harmonics + 1):  # Itera sobre cada número de armónico k.
            target_f = k * fundamental_freq  # Calcula la frecuencia teórica del armónico k*f0.
            mask = np.abs(freqs - target_f) <= tolerance_hz  # Selecciona los bins dentro de ±tolerance_hz alrededor de target_f.
            if np.any(mask):  # Si existe al menos un bin dentro de la tolerancia...
                sub_idx = np.where(mask)[0]  # Obtiene los índices globales de esos bins candidatos.
                best_local = sub_idx[int(np.argmax(mag[sub_idx]))]  # Elige el bin con mayor magnitud dentro de la ventana.
                results.append(  # Agrega la medición experimental a la lista.
                    (  # Tupla de resultados para el armónico k.
                        k,  # Índice del armónico.
                        float(freqs[best_local]),  # Frecuencia medida del bin pico.
                        float(mag[best_local]),  # Amplitud experimental medida.
                        float(phase[best_local]),  # Fase experimental medida.
                    )  # Cierra la tupla.
                )  # Cierra el append.
            else:  # Si no hay bins en el rango (por ejemplo, si supera Nyquist)...
                results.append((k, target_f, 0.0, 0.0))  # ...registra amplitud y fase en cero.
        return results  # Retorna todas las mediciones armónicas.

    @staticmethod  # Método estático para leer y normalizar archivos de audio WAV.
    def load_wav_mono(filepath: str) -> Tuple[int, np.ndarray, int]:  # Carga un WAV, lo pasa a mono y devuelve (fs, señal, canales).
        """Carga un archivo WAV, lo convierte a mono si es multicanal y normaliza a [-1, 1]."""  # Docstring del método.
        fs, data = wavfile.read(filepath)  # Lee la frecuencia de muestreo y la matriz de muestras crudas del archivo WAV.
        if data.size == 0:  # Comprueba que el archivo contenga muestras de audio.
            raise ValueError("El archivo WAV está vacío.")  # Lanza error si el archivo no tiene datos.

        orig_channels = 1 if data.ndim == 1 else data.shape[1]  # Determina si es mono (1D) o cuántos canales tiene (2D).

        if data.dtype == np.uint8:  # Formato PCM de 8 bits sin signo (rango 0..255).
            arr = (data.astype(np.float64) - 128.0) / 128.0  # Centra en 0 y normaliza a [-1.0, 1.0).
        elif data.dtype == np.int16:  # Formato PCM de 16 bits con signo (el más común en WAV).
            arr = data.astype(np.float64) / 32768.0  # Divide por 2^15 para normalizar a [-1.0, 1.0).
        elif data.dtype == np.int32:  # Formato PCM de 32 bits con signo.
            arr = data.astype(np.float64) / 2147483648.0  # Divide por 2^31 para normalizar a [-1.0, 1.0).
        elif np.issubdtype(data.dtype, np.floating):  # Formato WAV en punto flotante (float32/float64).
            arr = data.astype(np.float64)  # Convierte a doble precisión.
            peak = float(np.max(np.abs(arr)))  # Busca el valor absoluto máximo.
            if peak > 1.0:  # Si excede el rango unitario...
                arr = arr / peak  # ...escala la señal para mantenerla dentro de [-1.0, 1.0].
        else:  # Cualquier otro tipo numérico inesperado.
            arr = data.astype(np.float64)  # Convierte a float64.
            peak = float(np.max(np.abs(arr)))  # Obtiene el pico máximo.
            if peak > 0.0:  # Evita división por cero si todo es silencio.
                arr = arr / peak  # Normaliza al rango unitario.

        if arr.ndim > 1:  # Si el audio tiene más de un canal (ej. estéreo)...
            arr = np.mean(arr, axis=1)  # ...promedia los canales para convertirlo a señal monoaural.

        return int(fs), arr.astype(np.float64), int(orig_channels)  # Retorna frecuencia de muestreo, señal mono y canales originales.

    def reconstruct_wav_idft(  # Comprime y reconstruye una señal conservando un porcentaje de componentes espectrales.
        self, signal: np.ndarray, keep_ratio: float  # Recibe la señal original y la proporción a conservar (1.0, 0.10 o 0.01).
    ) -> Dict:  # Retorna señal reconstruida, conteo de bins y métricas de error.
        """
        Calcula la DFT unilateral del audio, conserva las componentes de mayor magnitud
        según keep_ratio (1.0, 0.10, 0.01) manteniendo magnitud, fase y simetría conjugada,
        y reconstruye mediante IDFT (irfft / idft matemática para arreglos cortos).
        """  # Docstring del método.
        x = np.asarray(signal, dtype=np.float64)  # Asegura que la señal sea un arreglo float64.
        n_len = x.shape[0]  # Obtiene el número total de muestras de la señal.
        x_uni = np.fft.rfft(x)  # Calcula la DFT unilateral compleja conservando magnitud y fase en cada bin.
        n_bins = x_uni.shape[0]  # Cantidad total de bins unilaterales (N//2 + 1).

        k_keep = max(1, min(n_bins, int(np.ceil(n_bins * keep_ratio))))  # Calcula cuántos bins conservar (mínimo 1, máximo n_bins).
        if k_keep >= n_bins:  # Caso 100%: se conservan todas las componentes.
            x_filtered = x_uni.copy()  # Copia el espectro completo sin descartar ningún bin.
        else:  # Casos 10% o 1%: filtrado por magnitud conservando las componentes dominantes.
            order = np.argsort(np.abs(x_uni))[::-1]  # Ordena los índices de bins de mayor a menor magnitud.
            top_indices = order[:k_keep]  # Toma los k_keep índices con mayor magnitud espectral.
            x_filtered = np.zeros_like(x_uni)  # Crea un espectro complejo vacío lleno de ceros.
            x_filtered[top_indices] = x_uni[top_indices]  # Copia magnitud y fase complejas de las componentes seleccionadas.

        # Reconstrucción mediante IDFT garantizando señal real (simetría conjugada)  # Comentario explicativo.
        if n_len <= 1024 and keep_ratio < 1.0:  # Para señales cortas (<= 1024 muestras) usa la IDFT matemática explícita.
            # Reconstrucción explícita usando simetría conjugada completa + IDFT matemática  # Comentario explicativo.
            x_full = np.zeros(n_len, dtype=np.complex128)  # Crea el espectro bilateral completo de N puntos.
            x_full[:n_bins] = x_filtered  # Coloca la mitad positiva en las primeras n_bins posiciones.
            if n_len % 2 == 0:  # Si N es par, los bins de Nyquist y DC no se duplican en el espejo.
                x_full[n_bins:] = np.conj(x_filtered[1:-1][::-1])  # Rellena la parte negativa con el conjugado invertido.
            else:  # Si N es impar, solo DC queda fuera del espejo conjugado.
                x_full[n_bins:] = np.conj(x_filtered[1:][::-1])  # Rellena la parte negativa con el conjugado invertido.
            reconstructed = self.compute_idft(x_full)  # Ejecuta la IDFT matemática directa sobre el espectro simétrico.
        else:  # Para archivos WAV largos, usa irfft que aplica internamente la simetría conjugada en O(N log N).
            reconstructed = np.fft.irfft(x_filtered, n=n_len)  # Reconstruye la señal real en el dominio del tiempo.

        error = x - reconstructed  # Calcula la señal de error muestra a muestra.
        mse = float(np.mean(error ** 2))  # Calcula el Error Cuadrático Medio (MSE).
        signal_power = float(np.sum(x ** 2))  # Calcula la energía total de la señal original.
        error_power = float(np.sum(error ** 2))  # Calcula la energía total del error de reconstrucción.

        if error_power <= 1e-18:  # Si el error es prácticamente nulo (ej. reconstrucción del 100%)...
            ser_db = float("inf")  # ...la relación señal a error tiende a infinito.
        elif signal_power <= 1e-18:  # Si la señal original fuera puro silencio...
            ser_db = 0.0  # ...evita indeterminación asignando 0 dB.
        else:  # Caso general con señal y error medibles.
            ser_db = float(10.0 * np.log10(signal_power / error_power))  # Calcula el SER en decibeles: 10*log10(P_señal / P_error).

        return {  # Retorna los datos de reconstrucción y métricas de evaluación.
            "reconstructed": reconstructed,  # Arreglo temporal con la señal reconstruida.
            "kept_bins": int(k_keep),  # Número entero de componentes espectrales conservadas.
            "total_bins": int(n_bins),  # Número total de bins espectrales del espectro unilateral.
            "kept_percent": (100.0 * k_keep / n_bins),  # Porcentaje exacto de componentes conservadas.
            "mse": mse,  # Error cuadrático medio entre original y reconstruida.
            "ser_db": ser_db,  # Relación señal a error (SER) expresada en dB.
            "spectrum_filtered": x_filtered,  # Espectro complejo filtrado usado para la reconstrucción.
        }  # Cierra el diccionario retornado.