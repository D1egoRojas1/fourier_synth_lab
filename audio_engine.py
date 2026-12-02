"""
audio_engine.py
Módulos lógicos:
3. Búfer de muestras circular seguro entre hilos (SampleBuffer)
4. Motor de audio continuo con SoundDevice, bloques de 512 muestras y control de saturación (AudioEngine)
"""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import sounddevice as sd

from signal_processing import OscillatorBank, SynthesisEngine


class SampleBuffer:
    """Búfer circular thread-safe compartido entre el motor de audio, el monitor temporal y el espectral."""

    def __init__(self, capacity: int = 32768) -> None:
        self.capacity = int(capacity)
        self._buffer = np.zeros(self.capacity, dtype=np.float32)
        self._write_idx = 0
        self._filled = 0
        self._lock = threading.Lock()

    def write(self, block: np.ndarray) -> None:
        data = np.asarray(block, dtype=np.float32).ravel()
        n = data.shape[0]
        if n == 0:
            return
        with self._lock:
            if n >= self.capacity:
                self._buffer[:] = data[-self.capacity :]
                self._write_idx = 0
                self._filled = self.capacity
                return

            end = self._write_idx + n
            if end <= self.capacity:
                self._buffer[self._write_idx : end] = data
            else:
                first = self.capacity - self._write_idx
                self._buffer[self._write_idx :] = data[:first]
                self._buffer[: n - first] = data[first:]

            self._write_idx = end % self.capacity
            self._filled = min(self.capacity, self._filled + n)

    def read_latest(self, num_samples: int) -> np.ndarray:
        n = min(int(num_samples), self.capacity)
        with self._lock:
            out = np.zeros(n, dtype=np.float32)
            available = min(n, self._filled)
            if available == 0:
                return out

            start = (self._write_idx - available) % self.capacity
            if start + available <= self.capacity:
                out[-available:] = self._buffer[start : start + available]
            else:
                first = self.capacity - start
                out[-available : -available + first] = self._buffer[start:]
                out[-available + first :] = self._buffer[: available - first]
            return out

    def clear(self) -> None:
        with self._lock:
            self._buffer.fill(0.0)
            self._write_idx = 0
            self._filled = 0


class AudioEngine:
    """Motor de reproducción continua en tiempo real mediante sounddevice.OutputStream."""

    def __init__(
        self,
        bank: OscillatorBank,
        synthesis_engine: SynthesisEngine,
        sample_buffer: SampleBuffer,
        sample_rate: int = 48000,
        block_size: int = 512,
        initial_volume: float = 0.25,
    ) -> None:
        self.bank = bank
        self.synthesis_engine = synthesis_engine
        self.sample_buffer = sample_buffer

        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)

        self._volume_lock = threading.Lock()
        self._target_volume = float(np.clip(initial_volume, 0.0, 1.0))
        self._prev_volume = self._target_volume

        self._stream: sd.OutputStream | None = None
        self.is_playing = False
        self.clipping_detected = False
        self.on_error: Callable[[str], None] | None = None

    def set_volume(self, volume: float) -> None:
        with self._volume_lock:
            self._target_volume = float(np.clip(volume, 0.0, 1.0))

    def get_volume(self) -> float:
        with self._volume_lock:
            return self._target_volume

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        try:
            raw_block = self.synthesis_engine.generate_block(frames, self.bank)

            with self._volume_lock:
                v0 = self._prev_volume
                v1 = self._target_volume
                self._prev_volume = v1

            if v0 == v1:
                scaled = raw_block * v1
            else:
                vol_env = np.linspace(v0, v1, frames, endpoint=False, dtype=np.float64)
                scaled = raw_block * vol_env

            peak = float(np.max(np.abs(scaled))) if frames > 0 else 0.0
            self.clipping_detected = peak > 0.999

            # Prevención estricta de saturación en el DAC
            safe_block = np.clip(scaled, -0.999, 0.999).astype(np.float32)
            outdata[:, 0] = safe_block

            # Las mismas muestras enviadas al DAC alimentan al monitor y analizador
            self.sample_buffer.write(safe_block)
        except Exception:
            outdata.fill(0.0)

    def start(self) -> None:
        if self.is_playing and self._stream is not None:
            return
        try:
            sd.stop()
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            self.is_playing = True
        except Exception as exc:
            self.is_playing = False
            self._stream = None
            raise RuntimeError(f"Error al iniciar el motor de audio: {exc}") from exc

    def pause(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None
        self.is_playing = False
        self.clipping_detected = False

    def reconfigure(self, sample_rate: int, block_size: int) -> None:
        was_playing = self.is_playing
        self.pause()
        self.sample_rate = int(sample_rate)
        self.block_size = int(block_size)
        self.bank.set_sample_rate(self.sample_rate)
        self.sample_buffer.clear()
        if was_playing:
            self.start()

    def play_oneshot(self, signal: np.ndarray, sample_rate: int) -> None:
        """Reproduce un segmento de audio (WAV o prueba experimental) deteniendo el flujo continuo previo."""
        if self.is_playing:
            self.pause()
        try:
            sd.stop()
            audio = np.asarray(signal, dtype=np.float32)
            peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
            if peak > 0.999:
                audio = np.clip(audio / peak * 0.95, -0.999, 0.999)
            sd.play(audio, int(sample_rate))
        except Exception as exc:
            raise RuntimeError(f"Error al reproducir audio: {exc}") from exc

    @staticmethod
    def stop_oneshot() -> None:
        try:
            sd.stop()
        except Exception:
            pass