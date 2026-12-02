"""
signal_processing.py
Módulos lógicos:
1. Banco de osciladores (OscillatorBank)
2. Motor de síntesis aditiva con continuidad de fase (SynthesisEngine)
3. Analizador espectral: DFT matemática, FFT, ventanas, picos, IDFT y métricas (SpectralAnalyzer)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal as scipy_signal
from scipy.io import wavfile


WAVEFORM_TYPES = (
    "Sinusoidal",
    "Cuadrada",
    "Triangular",
    "Diente de sierra",
    "Personalizada",
)


@dataclass
class OscillatorState:
    harmonic: int
    enabled: bool
    amplitude: float
    phase: float  # radianes en [0, 2*pi]


class OscillatorBank:
    """Administra la configuración de los osciladores armónicos de forma segura entre hilos."""

    def __init__(
        self,
        num_oscillators: int = 12,
        fundamental_freq: float = 440.0,
        sample_rate: int = 48000,
        active_count: int = 8,
    ) -> None:
        if num_oscillators < 8:
            raise ValueError("Se requieren al menos 8 osciladores configurables.")

        self._lock = threading.RLock()
        self.num_oscillators = num_oscillators
        self.fundamental_freq = float(fundamental_freq)
        self.sample_rate = int(sample_rate)
        self.active_count = min(int(active_count), num_oscillators)
        self.nyquist_protection = True
        self.waveform = "Sinusoidal"

        self.oscillators: List[OscillatorState] = [
            OscillatorState(
                harmonic=k,
                enabled=(k <= self.active_count),
                amplitude=(1.0 if k == 1 else 0.0),
                phase=0.0,
            )
            for k in range(1, num_oscillators + 1)
        ]

    @staticmethod
    def theoretical_fourier_term(waveform: str, harmonic: int) -> Tuple[float, float]:
        """
        Calcula (amplitud >= 0, fase_rad) para el armónico k según la serie de Fourier.
        Los coeficientes negativos se representan con amplitud positiva y fase = pi rad.
        """
        k = int(harmonic)
        if k < 1:
            return 0.0, 0.0

        if waveform == "Sinusoidal":
            return (1.0, 0.0) if k == 1 else (0.0, 0.0)

        if waveform == "Cuadrada":
            if k % 2 == 1:
                return (4.0 / (np.pi * k)), 0.0
            return 0.0, 0.0

        if waveform == "Triangular":
            if k % 2 == 1:
                m = (k - 1) // 2
                amp = 8.0 / ((np.pi ** 2) * (k ** 2))
                phase = 0.0 if (m % 2 == 0) else float(np.pi)
                return amp, phase
            return 0.0, 0.0

        if waveform == "Diente de sierra":
            amp = 2.0 / (np.pi * k)
            # Serie: (2/pi) * sum_{k=1..inf} ((-1)^(k+1) / k) * sin(k*w0*t)
            phase = 0.0 if (k % 2 == 1) else float(np.pi)
            return amp, phase

        return 0.0, 0.0

    def apply_waveform_preset(self, waveform: str) -> None:
        with self._lock:
            self.waveform = waveform
            if waveform == "Personalizada":
                return
            for idx, osc in enumerate(self.oscillators):
                amp, phase = self.theoretical_fourier_term(waveform, osc.harmonic)
                osc.amplitude = float(amp)
                osc.phase = float(phase)
                osc.enabled = (idx + 1) <= self.active_count

    def set_fundamental_freq(self, freq: float) -> None:
        with self._lock:
            self.fundamental_freq = max(1.0, float(freq))

    def set_sample_rate(self, sample_rate: int) -> None:
        with self._lock:
            self.sample_rate = max(1000, int(sample_rate))

    def set_active_count(self, count: int) -> None:
        with self._lock:
            self.active_count = max(1, min(int(count), self.num_oscillators))
            for idx, osc in enumerate(self.oscillators):
                osc.enabled = (idx + 1) <= self.active_count

    def set_nyquist_protection(self, enabled: bool) -> None:
        with self._lock:
            self.nyquist_protection = bool(enabled)

    def update_oscillator(
        self,
        index: int,
        enabled: bool | None = None,
        amplitude: float | None = None,
        phase: float | None = None,
        mark_custom: bool = True,
    ) -> None:
        with self._lock:
            if not (0 <= index < self.num_oscillators):
                return
            osc = self.oscillators[index]
            if enabled is not None:
                osc.enabled = bool(enabled)
            if amplitude is not None:
                osc.amplitude = max(0.0, float(amplitude))
            if phase is not None:
                osc.phase = float(phase) % (2.0 * np.pi)
            if mark_custom:
                self.waveform = "Personalizada"

    def set_custom_two_tone(
        self, fundamental_freq: float, amp_main: float, phase_third: float
    ) -> None:
        """Configura el banco para reproducir el Experimento B en tiempo real."""
        with self._lock:
            self.fundamental_freq = float(fundamental_freq)
            self.active_count = 3
            self.waveform = "Personalizada"
            for idx, osc in enumerate(self.oscillators):
                k = osc.harmonic
                if k == 1:
                    osc.enabled = True
                    osc.amplitude = float(amp_main)
                    osc.phase = 0.0
                elif k == 3:
                    osc.enabled = True
                    osc.amplitude = float(amp_main) * 0.5
                    osc.phase = float(phase_third) % (2.0 * np.pi)
                else:
                    osc.enabled = False
                    osc.amplitude = 0.0
                    osc.phase = 0.0

    def get_synthesis_snapshot(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """
        Retorna arreglos atómicos para síntesis:
        (frecuencias_Hz, amplitudes_efectivas, fases_rad, excede_nyquist, sample_rate)
        """
        with self._lock:
            fs = self.sample_rate
            nyquist = fs * 0.5
            freqs = np.empty(self.num_oscillators, dtype=np.float64)
            amps = np.empty(self.num_oscillators, dtype=np.float64)
            phases = np.empty(self.num_oscillators, dtype=np.float64)
            over_nyquist = np.zeros(self.num_oscillators, dtype=bool)

            for i, osc in enumerate(self.oscillators):
                fk = osc.harmonic * self.fundamental_freq
                freqs[i] = fk
                phases[i] = osc.phase
                exceeds = fk >= nyquist
                over_nyquist[i] = exceeds

                if not osc.enabled or (self.nyquist_protection and exceeds):
                    amps[i] = 0.0
                else:
                    amps[i] = osc.amplitude

            return freqs, amps, phases, over_nyquist, fs

    def get_ui_state(self) -> Dict:
        with self._lock:
            nyquist = self.sample_rate * 0.5
            rows = []
            for osc in self.oscillators:
                fk = osc.harmonic * self.fundamental_freq
                rows.append(
                    {
                        "harmonic": osc.harmonic,
                        "enabled": osc.enabled,
                        "amplitude": osc.amplitude,
                        "phase": osc.phase,
                        "freq": fk,
                        "over_nyquist": fk >= nyquist,
                    }
                )
            return {
                "fundamental_freq": self.fundamental_freq,
                "sample_rate": self.sample_rate,
                "active_count": self.active_count,
                "nyquist_protection": self.nyquist_protection,
                "waveform": self.waveform,
                "nyquist_limit": nyquist,
                "oscillators": rows,
            }


class SynthesisEngine:
    """
    Motor de síntesis aditiva por bloques con acumuladores de fase continuos
    e interpolación de parámetros para evitar clics o saltos de fase.
    """

    def __init__(self, num_oscillators: int = 12) -> None:
        self.num_oscillators = num_oscillators
        self._phase_acc = np.zeros(num_oscillators, dtype=np.float64)
        self._prev_amps = np.zeros(num_oscillators, dtype=np.float64)
        self._prev_phases = np.zeros(num_oscillators, dtype=np.float64)

    def reset_state(self) -> None:
        self._phase_acc.fill(0.0)
        self._prev_amps.fill(0.0)
        self._prev_phases.fill(0.0)

    def generate_block(self, num_samples: int, bank: OscillatorBank) -> np.ndarray:
        """
        Genera un bloque de audio manteniendo continuidad de fase entre bloques:
        x[n] = sum_{k=1}^K A_k * sin(theta_k[n] + phi_k)
        """
        freqs, target_amps, target_phases, _, sample_rate = bank.get_synthesis_snapshot()
        n_idx = np.arange(num_samples, dtype=np.float64)
        output = np.zeros(num_samples, dtype=np.float64)
        two_pi = 2.0 * np.pi

        for i in range(self.num_oscillators):
            a0 = self._prev_amps[i]
            a1 = target_amps[i]
            fk = freqs[i]
            delta_theta = two_pi * fk / float(sample_rate)

            if a0 == 0.0 and a1 == 0.0:
                # Mantener sincronizado el acumulador aunque el oscilador esté silenciado
                self._phase_acc[i] = (self._phase_acc[i] + delta_theta * num_samples) % two_pi
                self._prev_phases[i] = target_phases[i]
                continue

            # Rampa lineal de amplitud para evitar discontinuidades al activar/desactivar o mover sliders
            if a0 == a1:
                amp_env = a1
            else:
                amp_env = np.linspace(a0, a1, num_samples, endpoint=False, dtype=np.float64)

            # Rampa suave del desplazamiento de fase por el camino más corto en [-pi, pi]
            p0 = self._prev_phases[i]
            p1 = target_phases[i]
            diff_p = (p1 - p0 + np.pi) % two_pi - np.pi
            if abs(diff_p) < 1e-9:
                phi_env = p1
            else:
                phi_env = p0 + np.linspace(0.0, diff_p, num_samples, endpoint=False, dtype=np.float64)

            inst_phase = self._phase_acc[i] + delta_theta * n_idx + phi_env
            output += amp_env * np.sin(inst_phase)

            self._phase_acc[i] = (self._phase_acc[i] + delta_theta * num_samples) % two_pi
            self._prev_amps[i] = a1
            self._prev_phases[i] = p1

        return output

    @staticmethod
    def synthesize_static_signal(
        freqs: np.ndarray,
        amps: np.ndarray,
        phases: np.ndarray,
        sample_rate: int,
        num_samples: int,
    ) -> np.ndarray:
        """
        Implementación explícita de la ecuación de síntesis aditiva para análisis estático:
        x[n] = sum_k A_k * sin(2 * pi * f_k * n / f_s + phi_k)
        """
        n = np.arange(num_samples, dtype=np.float64)
        signal_out = np.zeros(num_samples, dtype=np.float64)
        for fk, ak, phik in zip(freqs, amps, phases):
            if ak != 0.0:
                signal_out += ak * np.sin(2.0 * np.pi * fk * n / float(sample_rate) + phik)
        return signal_out


class SpectralAnalyzer:
    """
    Implementa DFT matemática directa, IDFT matemática directa, FFT con NumPy,
    comparación espectral, detección de armónicos y reconstrucción de archivos WAV.
    """

    @staticmethod
    def get_window(window_type: str, length: int) -> np.ndarray:
        if window_type == "Hann":
            return scipy_signal.windows.hann(length, sym=False).astype(np.float64)
        return np.ones(length, dtype=np.float64)

    @staticmethod
    def compute_dft(signal: np.ndarray, num_bins: int | None = None) -> np.ndarray:
        """
        Transformada Discreta de Fourier mediante su definición matemática:
        X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2 * pi * k * n / N)
        Ejecutada en bloques de frecuencia para controlar el consumo de memoria.
        """
        x = np.asarray(signal, dtype=np.float64)
        n_len = x.shape[0]
        total_k = n_len if num_bins is None else min(int(num_bins), n_len)
        n = np.arange(n_len, dtype=np.float64)
        spectrum = np.empty(total_k, dtype=np.complex128)

        chunk_size = 256
        for k_start in range(0, total_k, chunk_size):
            k_end = min(k_start + chunk_size, total_k)
            k = np.arange(k_start, k_end, dtype=np.float64)[:, None]
            kernel = np.exp(-2j * np.pi * k * n[None, :] / float(n_len))
            spectrum[k_start:k_end] = kernel @ x

        return spectrum

    @staticmethod
    def compute_idft(spectrum: np.ndarray) -> np.ndarray:
        """
        Transformada Discreta de Fourier Inversa mediante su definición matemática:
        x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(j * 2 * pi * k * n / N)
        """
        x_spec = np.asarray(spectrum, dtype=np.complex128)
        n_len = x_spec.shape[0]
        k = np.arange(n_len, dtype=np.float64)
        reconstructed = np.empty(n_len, dtype=np.complex128)

        chunk_size = 256
        for n_start in range(0, n_len, chunk_size):
            n_end = min(n_start + chunk_size, n_len)
            n = np.arange(n_start, n_end, dtype=np.float64)[:, None]
            kernel = np.exp(2j * np.pi * n * k[None, :] / float(n_len))
            reconstructed[n_start:n_end] = (kernel @ x_spec) / float(n_len)

        return np.real(reconstructed)

    @staticmethod
    def _normalize_unilateral(
        x_uni: np.ndarray, n_len: int, window: np.ndarray
    ) -> np.ndarray:
        """Normaliza el espectro unilateral compensando la ganancia coherente de la ventana."""
        coherent_gain = float(np.mean(window))
        if coherent_gain <= 0.0:
            coherent_gain = 1.0
        mag = np.abs(x_uni) / (float(n_len) * coherent_gain)
        if n_len > 2:
            if n_len % 2 == 0:
                mag[1:-1] *= 2.0
            else:
                mag[1:] *= 2.0
        return mag

    def analyze_spectrum(
        self,
        signal: np.ndarray,
        sample_rate: int,
        window_type: str = "Hann",
        method: str = "FFT (NumPy)",
        fundamental_hint: float | None = None,
        phase_threshold_ratio: float = 0.02,
    ) -> Dict:
        x = np.asarray(signal, dtype=np.float64)
        n_len = x.shape[0]
        window = self.get_window(window_type, n_len)
        xw = x * window

        freqs = np.fft.rfftfreq(n_len, d=1.0 / float(sample_rate))
        n_uni = freqs.shape[0]

        t0 = time.perf_counter()
        if method == "DFT (Matemática)":
            x_uni = self.compute_dft(xw, num_bins=n_uni)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            fft_mag = None
            dft_fft_max_err = None
            fft_time_ms = None
            dft_time_ms = elapsed_ms
        elif method == "Comparar DFT vs FFT":
            x_dft_full = self.compute_dft(xw)
            dft_time_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            x_fft_full = np.fft.fft(xw)
            fft_time_ms = (time.perf_counter() - t1) * 1000.0

            dft_fft_max_err = float(np.max(np.abs(x_dft_full - x_fft_full)))
            x_uni = x_fft_full[:n_uni]
            fft_mag = self._normalize_unilateral(x_dft_full[:n_uni], n_len, window)
        else:
            x_uni = np.fft.rfft(xw)
            fft_time_ms = (time.perf_counter() - t0) * 1000.0
            dft_time_ms = None
            fft_mag = None
            dft_fft_max_err = None

        mag = self._normalize_unilateral(x_uni, n_len, window)
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-12))

        raw_phase = np.angle(x_uni)
        max_mag = float(np.max(mag)) if mag.size > 0 else 0.0
        threshold = max(max_mag * phase_threshold_ratio, 1e-5)
        significant_mask = mag >= threshold
        masked_phase = np.where(significant_mask, raw_phase, 0.0)

        # Detección de picos directamente sobre el espectro calculado
        detected_peaks: List[Tuple[float, float]] = []
        detected_f0 = 0.0
        if max_mag > 1e-5:
            min_dist = max(1, int(round(15.0 * n_len / float(sample_rate))))
            peak_indices, _ = scipy_signal.find_peaks(
                mag, height=max(max_mag * 0.03, 1e-4), distance=min_dist
            )
            for idx in peak_indices:
                detected_peaks.append((float(freqs[idx]), float(mag[idx])))

            if detected_peaks:
                # Ordenar picos por frecuencia ascendente para identificar fundamental real
                peaks_by_freq = sorted(detected_peaks, key=lambda p: p[0])
                if fundamental_hint is not None and fundamental_hint > 0.0:
                    nearest = min(
                        peaks_by_freq,
                        key=lambda p: abs(p[0] - fundamental_hint),
                    )
                    if abs(nearest[0] - fundamental_hint) <= max(25.0, 2.5 * sample_rate / n_len):
                        detected_f0 = nearest[0]
                    else:
                        detected_f0 = max(detected_peaks, key=lambda p: p[1])[0]
                else:
                    detected_f0 = max(detected_peaks, key=lambda p: p[1])[0]

        return {
            "freqs": freqs,
            "magnitude": mag,
            "magnitude_db": mag_db,
            "phase": raw_phase,
            "phase_masked": masked_phase,
            "significant_mask": significant_mask,
            "detected_f0": detected_f0,
            "detected_peaks": detected_peaks,
            "dft_magnitude": fft_mag,
            "dft_time_ms": dft_time_ms,
            "fft_time_ms": fft_time_ms,
            "dft_fft_max_error": dft_fft_max_err,
        }

    @staticmethod
    def measure_harmonic_amplitudes(
        freqs: np.ndarray,
        mag: np.ndarray,
        phase: np.ndarray,
        fundamental_freq: float,
        num_harmonics: int,
        tolerance_hz: float = 25.0,
    ) -> List[Tuple[int, float, float, float]]:
        """
        Extrae (armónico, freq_medida, amplitud_medida, fase_medida) desde el espectro calculado.
        """
        results = []
        for k in range(1, num_harmonics + 1):
            target_f = k * fundamental_freq
            mask = np.abs(freqs - target_f) <= tolerance_hz
            if np.any(mask):
                sub_idx = np.where(mask)[0]
                best_local = sub_idx[int(np.argmax(mag[sub_idx]))]
                results.append(
                    (
                        k,
                        float(freqs[best_local]),
                        float(mag[best_local]),
                        float(phase[best_local]),
                    )
                )
            else:
                results.append((k, target_f, 0.0, 0.0))
        return results

    @staticmethod
    def load_wav_mono(filepath: str) -> Tuple[int, np.ndarray, int]:
        """Carga un archivo WAV, lo convierte a mono si es multicanal y normaliza a [-1, 1]."""
        fs, data = wavfile.read(filepath)
        if data.size == 0:
            raise ValueError("El archivo WAV está vacío.")

        orig_channels = 1 if data.ndim == 1 else data.shape[1]

        if data.dtype == np.uint8:
            arr = (data.astype(np.float64) - 128.0) / 128.0
        elif data.dtype == np.int16:
            arr = data.astype(np.float64) / 32768.0
        elif data.dtype == np.int32:
            arr = data.astype(np.float64) / 2147483648.0
        elif np.issubdtype(data.dtype, np.floating):
            arr = data.astype(np.float64)
            peak = float(np.max(np.abs(arr)))
            if peak > 1.0:
                arr = arr / peak
        else:
            arr = data.astype(np.float64)
            peak = float(np.max(np.abs(arr)))
            if peak > 0.0:
                arr = arr / peak

        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)

        return int(fs), arr.astype(np.float64), int(orig_channels)

    def reconstruct_wav_idft(
        self, signal: np.ndarray, keep_ratio: float
    ) -> Dict:
        """
        Calcula la DFT unilateral del audio, conserva las componentes de mayor magnitud
        según keep_ratio (1.0, 0.10, 0.01) manteniendo magnitud, fase y simetría conjugada,
        y reconstruye mediante IDFT (irfft / idft matemática para arreglos cortos).
        """
        x = np.asarray(signal, dtype=np.float64)
        n_len = x.shape[0]
        x_uni = np.fft.rfft(x)
        n_bins = x_uni.shape[0]

        k_keep = max(1, min(n_bins, int(np.ceil(n_bins * keep_ratio))))
        if k_keep >= n_bins:
            x_filtered = x_uni.copy()
        else:
            order = np.argsort(np.abs(x_uni))[::-1]
            top_indices = order[:k_keep]
            x_filtered = np.zeros_like(x_uni)
            x_filtered[top_indices] = x_uni[top_indices]

        # Reconstrucción mediante IDFT garantizando señal real (simetría conjugada)
        if n_len <= 1024 and keep_ratio < 1.0:
            # Reconstrucción explícita usando simetría conjugada completa + IDFT matemática
            x_full = np.zeros(n_len, dtype=np.complex128)
            x_full[:n_bins] = x_filtered
            if n_len % 2 == 0:
                x_full[n_bins:] = np.conj(x_filtered[1:-1][::-1])
            else:
                x_full[n_bins:] = np.conj(x_filtered[1:][::-1])
            reconstructed = self.compute_idft(x_full)
        else:
            reconstructed = np.fft.irfft(x_filtered, n=n_len)

        error = x - reconstructed
        mse = float(np.mean(error ** 2))
        signal_power = float(np.sum(x ** 2))
        error_power = float(np.sum(error ** 2))

        if error_power <= 1e-18:
            ser_db = float("inf")
        elif signal_power <= 1e-18:
            ser_db = 0.0
        else:
            ser_db = float(10.0 * np.log10(signal_power / error_power))

        return {
            "reconstructed": reconstructed,
            "kept_bins": int(k_keep),
            "total_bins": int(n_bins),
            "kept_percent": (100.0 * k_keep / n_bins),
            "mse": mse,
            "ser_db": ser_db,
            "spectrum_filtered": x_filtered,
        }