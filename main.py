"""
main.py
Punto de entrada de Fourier Synth Lab.
Módulos lógicos integrados:
6. Monitor temporal (TimeDomainMonitor)
7. Interfaz gráfica y coordinación general (MainWindow y paneles especializados)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from audio_engine import AudioEngine, SampleBuffer
from signal_processing import (
    WAVEFORM_TYPES,
    OscillatorBank,
    SpectralAnalyzer,
    SynthesisEngine,
)


class OscillatorRowWidget(QFrame):
    """Fila individual del banco de osciladores en el panel derecho."""

    changed = Signal(int, bool, float, float)

    def __init__(self, index: int, harmonic: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index = index
        self.harmonic = harmonic
        self.setFrameShape(QFrame.Shape.StyledPanel)

        layout = QGridLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setHorizontalSpacing(6)
        layout.setVerticalSpacing(3)

        self.enable_cb = QCheckBox(f"OSC {harmonic}")
        self.enable_cb.setChecked(True)

        self.freq_label = QLabel(f"{harmonic * 440.0:.1f} Hz")
        self.freq_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.amp_slider = QSlider(Qt.Orientation.Horizontal)
        self.amp_slider.setRange(0, 2000)
        self.amp_slider.setValue(1000 if harmonic == 1 else 0)

        self.amp_spin = QDoubleSpinBox()
        self.amp_spin.setRange(0.0, 2.0)
        self.amp_spin.setDecimals(3)
        self.amp_spin.setSingleStep(0.05)
        self.amp_spin.setValue(1.0 if harmonic == 1 else 0.0)
        self.amp_spin.setFixedWidth(74)

        self.phase_spin = QDoubleSpinBox()
        self.phase_spin.setRange(0.0, 2.0 * np.pi)
        self.phase_spin.setDecimals(3)
        self.phase_spin.setSingleStep(0.1)
        self.phase_spin.setSuffix(" rad")
        self.phase_spin.setFixedWidth(100)

        layout.addWidget(self.enable_cb, 0, 0)
        layout.addWidget(self.freq_label, 0, 1, 1, 2)
        layout.addWidget(QLabel("Amp:"), 1, 0)
        layout.addWidget(self.amp_slider, 1, 1)
        layout.addWidget(self.amp_spin, 1, 2)
        layout.addWidget(QLabel("Fase:"), 2, 0)
        layout.addWidget(self.phase_spin, 2, 1, 1, 2)

        self.enable_cb.toggled.connect(self._emit_change)
        self.amp_slider.valueChanged.connect(self._on_slider_changed)
        self.amp_spin.valueChanged.connect(self._on_amp_spin_changed)
        self.phase_spin.valueChanged.connect(self._emit_change)

    def _on_slider_changed(self, value: int) -> None:
        self.amp_spin.blockSignals(True)
        self.amp_spin.setValue(value / 1000.0)
        self.amp_spin.blockSignals(False)
        self._emit_change()

    def _on_amp_spin_changed(self, value: float) -> None:
        self.amp_slider.blockSignals(True)
        self.amp_slider.setValue(int(round(value * 1000.0)))
        self.amp_slider.blockSignals(False)
        self._emit_change()

    def _emit_change(self, *_args) -> None:
        self.changed.emit(
            self.index,
            self.enable_cb.isChecked(),
            self.amp_spin.value(),
            self.phase_spin.value(),
        )

    def sync_from_state(
        self,
        enabled: bool,
        amplitude: float,
        phase: float,
        freq: float,
        over_nyquist: bool,
        nyquist_protection: bool,
    ) -> None:
        for widget in (self.enable_cb, self.amp_slider, self.amp_spin, self.phase_spin):
            widget.blockSignals(True)

        self.enable_cb.setChecked(enabled)
        self.amp_spin.setValue(amplitude)
        self.amp_slider.setValue(int(round(amplitude * 1000.0)))
        self.phase_spin.setValue(phase)

        if over_nyquist and nyquist_protection:
            self.freq_label.setText(f"{freq:.1f} Hz [> Nyquist]")
            self.freq_label.setStyleSheet("color: #c0392b; font-weight: bold;")
        elif over_nyquist:
            self.freq_label.setText(f"{freq:.1f} Hz [Aliasing]")
            self.freq_label.setStyleSheet("color: #d35400; font-weight: bold;")
        else:
            self.freq_label.setText(f"{freq:.1f} Hz")
            self.freq_label.setStyleSheet("")

        for widget in (self.enable_cb, self.amp_slider, self.amp_spin, self.phase_spin):
            widget.blockSignals(False)


class OscillatorBankPanel(QWidget):
    """Panel derecho obligatorio que aloja todos los osciladores configurables."""

    def __init__(
        self, bank: OscillatorBank, on_user_edit_callback, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.bank = bank
        self.on_user_edit_callback = on_user_edit_callback
        self.rows: List[OscillatorRowWidget] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        title = QLabel("Banco de Osciladores")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        self.info_label = QLabel("Armónicos k·f₀ (modificables en vivo)")
        root.addWidget(title)
        root.addWidget(self.info_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(2, 2, 2, 2)
        container_layout.setSpacing(6)

        for idx in range(self.bank.num_oscillators):
            row = OscillatorRowWidget(idx, idx + 1)
            row.changed.connect(self._on_row_changed)
            self.rows.append(row)
            container_layout.addWidget(row)

        container_layout.addStretch()
        scroll.setWidget(container)
        root.addWidget(scroll)
        self.refresh_from_bank()

    def _on_row_changed(
        self, index: int, enabled: bool, amplitude: float, phase: float
    ) -> None:
        self.bank.update_oscillator(
            index=index,
            enabled=enabled,
            amplitude=amplitude,
            phase=phase,
            mark_custom=True,
        )
        self.on_user_edit_callback()

    def refresh_from_bank(self) -> None:
        state = self.bank.get_ui_state()
        for row_widget, osc_data in zip(self.rows, state["oscillators"]):
            row_widget.sync_from_state(
                enabled=osc_data["enabled"],
                amplitude=osc_data["amplitude"],
                phase=osc_data["phase"],
                freq=osc_data["freq"],
                over_nyquist=osc_data["over_nyquist"],
                nyquist_protection=state["nyquist_protection"],
            )


class TimeDomainMonitor(QWidget):
    """Módulo lógico 6: Monitor temporal en tiempo real conectado al búfer de audio."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Ventana temporal:"))
        self.window_ms_combo = QComboBox()
        self.window_ms_combo.addItems(["10 ms", "20 ms", "50 ms"])
        self.window_ms_combo.setCurrentText("10 ms")

        self.trigger_cb = QCheckBox("Estabilizar cruce por cero")
        self.trigger_cb.setChecked(True)

        self.rms_label = QLabel("RMS: 0.000 | Pico: 0.000")
        controls.addWidget(self.window_ms_combo)
        controls.addWidget(self.trigger_cb)
        controls.addStretch()
        controls.addWidget(self.rms_label)
        layout.addLayout(controls)

        self.plot = pg.PlotWidget(title="Dominio del Tiempo (Señal Sintetizada)")
        self.plot.setLabel("bottom", "Tiempo (ms)")
        self.plot.setLabel("left", "Amplitud (norm.)")
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setYRange(-1.1, 1.1)
        self.curve = self.plot.plot(pen=pg.mkPen("#2980b9", width=2))
        layout.addWidget(self.plot)

    def update_plot(self, samples: np.ndarray, sample_rate: int) -> None:
        if samples.size == 0:
            return

        ms_text = self.window_ms_combo.currentText().split()[0]
        window_ms = float(ms_text)
        n_display = max(32, min(samples.size, int(round(sample_rate * window_ms / 1000.0))))

        segment = samples[-n_display:]
        if self.trigger_cb.isChecked() and samples.size >= n_display * 2:
            search_region = samples[-(n_display * 2) : -n_display + 1]
            crossings = np.where((search_region[:-1] < 0.0) & (search_region[1:] >= 0.0))[0]
            if crossings.size > 0:
                start_idx = samples.size - (n_display * 2) + int(crossings[-1])
                if start_idx + n_display <= samples.size:
                    segment = samples[start_idx : start_idx + n_display]

        t_ms = np.arange(segment.size, dtype=np.float64) * (1000.0 / float(sample_rate))
        self.curve.setData(t_ms, segment)

        rms = float(np.sqrt(np.mean(segment ** 2)))
        peak = float(np.max(np.abs(segment)))
        self.rms_label.setText(f"RMS: {rms:.3f} | Pico: {peak:.3f}")


class ReconstructionTab(QWidget):
    """Apartado 10 y Experimento C: Análisis y reconstrucción mediante IDFT desde WAV."""

    def __init__(
        self,
        analyzer: SpectralAnalyzer,
        audio_engine: AudioEngine,
        on_audio_stop_synth_cb,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.analyzer = analyzer
        self.audio_engine = audio_engine
        self.on_audio_stop_synth_cb = on_audio_stop_synth_cb

        self.wav_fs: int = 0
        self.wav_signal: np.ndarray | None = None
        self.reconstructions: Dict[str, Dict] = {}

        layout = QVBoxLayout(self)

        # Barra superior
        top_bar = QHBoxLayout()
        self.load_btn = QPushButton("Cargar archivo WAV...")
        self.load_btn.clicked.connect(self._load_wav_dialog)
        self.file_info_label = QLabel("Sin archivo WAV cargado.")
        top_bar.addWidget(self.load_btn)
        top_bar.addWidget(self.file_info_label, stretch=1)
        layout.addLayout(top_bar)

        # Controles de reproducción auditiva
        audio_bar = QHBoxLayout()
        self.play_orig_btn = QPushButton("Escuchar Original")
        self.play_100_btn = QPushButton("Escuchar 100 %")
        self.play_10_btn = QPushButton("Escuchar 10 %")
        self.play_1_btn = QPushButton("Escuchar 1 %")
        self.stop_wav_btn = QPushButton("Detener WAV")

        for btn in (
            self.play_orig_btn,
            self.play_100_btn,
            self.play_10_btn,
            self.play_1_btn,
            self.stop_wav_btn,
        ):
            btn.setEnabled(False)
            audio_bar.addWidget(btn)

        self.play_orig_btn.clicked.connect(lambda: self._play_variant("original"))
        self.play_100_btn.clicked.connect(lambda: self._play_variant("100%"))
        self.play_10_btn.clicked.connect(lambda: self._play_variant("10%"))
        self.play_1_btn.clicked.connect(lambda: self._play_variant("1%"))
        self.stop_wav_btn.clicked.connect(self.audio_engine.stop_oneshot)
        layout.addLayout(audio_bar)

        # Tabla de métricas
        self.metrics_table = QTableWidget(3, 5)
        self.metrics_table.setHorizontalHeaderLabels(
            ["Caso", "Componentes conservadas", "% Conservado", "MSE", "SER (dB)"]
        )
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.metrics_table.setMaximumHeight(135)
        self.metrics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.metrics_table)

        # Opciones de visibilidad temporal
        vis_bar = QHBoxLayout()
        vis_bar.addWidget(QLabel("Mostrar en gráfica temporal:"))
        self.show_orig_cb = QCheckBox("Original")
        self.show_100_cb = QCheckBox("100 %")
        self.show_10_cb = QCheckBox("10 %")
        self.show_1_cb = QCheckBox("1 %")
        for cb in (self.show_orig_cb, self.show_100_cb, self.show_10_cb, self.show_1_cb):
            cb.setChecked(True)
            cb.toggled.connect(self._update_plots)
            vis_bar.addWidget(cb)
        vis_bar.addStretch()
        layout.addLayout(vis_bar)

        # Gráficas comparativas
        self.time_plot = pg.PlotWidget(title="Comparación Temporal: Original vs Reconstrucciones IDFT")
        self.time_plot.setLabel("bottom", "Tiempo (s)")
        self.time_plot.setLabel("left", "Amplitud")
        self.time_plot.showGrid(x=True, y=True, alpha=0.3)
        self.time_plot.addLegend()

        self.curve_orig = self.time_plot.plot(name="Original", pen=pg.mkPen("#2c3e50", width=2))
        self.curve_100 = self.time_plot.plot(
            name="100 %", pen=pg.mkPen("#27ae60", width=1.5, style=Qt.PenStyle.DashLine)
        )
        self.curve_10 = self.time_plot.plot(name="10 %", pen=pg.mkPen("#e67e22", width=1.5))
        self.curve_1 = self.time_plot.plot(name="1 %", pen=pg.mkPen("#c0392b", width=1.5))
        for c in (self.curve_orig, self.curve_100, self.curve_10, self.curve_1):
            c.setDownsampling(auto=True, method="peak")

        self.spec_plot = pg.PlotWidget(title="Espectro de Magnitud del Audio WAV")
        self.spec_plot.setLabel("bottom", "Frecuencia (Hz)")
        self.spec_plot.setLabel("left", "Magnitud")
        self.spec_plot.showGrid(x=True, y=True, alpha=0.3)
        self.spec_curve = self.spec_plot.plot(pen=pg.mkPen("#8e44ad", width=1.5))
        self.spec_curve.setDownsampling(auto=True, method="peak")

        layout.addWidget(self.time_plot, stretch=2)
        layout.addWidget(self.spec_plot, stretch=2)

    def _load_wav_dialog(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo WAV", "", "Archivos WAV (*.wav)"
        )
        if not filepath:
            return

        try:
            fs, mono_signal, orig_ch = self.analyzer.load_wav_mono(filepath)
        except Exception as exc:
            QMessageBox.warning(self, "Error al cargar WAV", f"No se pudo leer el archivo:\n{exc}")
            return

        self.wav_fs = fs
        self.wav_signal = mono_signal
        dur = mono_signal.size / float(fs)
        ch_msg = "Mono" if orig_ch == 1 else f"{orig_ch} canales -> Mono"
        self.file_info_label.setText(
            f"{os.path.basename(filepath)} | fs = {fs} Hz | {mono_signal.size} muestras "
            f"({dur:.2f} s) | {ch_msg}"
        )

        # Ejecutar reconstrucciones 100%, 10% y 1%
        self.reconstructions = {
            "100%": self.analyzer.reconstruct_wav_idft(mono_signal, 1.0),
            "10%": self.analyzer.reconstruct_wav_idft(mono_signal, 0.10),
            "1%": self.analyzer.reconstruct_wav_idft(mono_signal, 0.01),
        }

        for row_idx, key in enumerate(("100%", "10%", "1%")):
            res = self.reconstructions[key]
            ser_text = "∞" if np.isinf(res["ser_db"]) else f"{res['ser_db']:.2f}"
            items = [
                key,
                f"{res['kept_bins']} / {res['total_bins']}",
                f"{res['kept_percent']:.2f} %",
                f"{res['mse']:.6e}",
                ser_text,
            ]
            for col_idx, val in enumerate(items):
                self.metrics_table.setItem(row_idx, col_idx, QTableWidgetItem(val))

        for btn in (
            self.play_orig_btn,
            self.play_100_btn,
            self.play_10_btn,
            self.play_1_btn,
            self.stop_wav_btn,
        ):
            btn.setEnabled(True)

        self._update_plots()

    def _update_plots(self) -> None:
        if self.wav_signal is None or self.wav_fs <= 0:
            return

        t = np.arange(self.wav_signal.size, dtype=np.float64) / float(self.wav_fs)
        self.curve_orig.setData(t, self.wav_signal) if self.show_orig_cb.isChecked() else self.curve_orig.clear()
        self.curve_100.setData(t, self.reconstructions["100%"]["reconstructed"]) if self.show_100_cb.isChecked() else self.curve_100.clear()
        self.curve_10.setData(t, self.reconstructions["10%"]["reconstructed"]) if self.show_10_cb.isChecked() else self.curve_10.clear()
        self.curve_1.setData(t, self.reconstructions["1%"]["reconstructed"]) if self.show_1_cb.isChecked() else self.curve_1.clear()

        # Espectro de magnitud del WAV
        x_uni = self.reconstructions["100%"]["spectrum_filtered"]
        n_len = self.wav_signal.size
        mag = np.abs(x_uni) / float(n_len)
        if n_len > 2:
            mag[1:-1] *= 2.0
        freqs = np.fft.rfftfreq(n_len, d=1.0 / float(self.wav_fs))
        self.spec_curve.setData(freqs, mag)

    def _play_variant(self, key: str) -> None:
        if self.wav_signal is None:
            return
        self.on_audio_stop_synth_cb()
        try:
            if key == "original":
                self.audio_engine.play_oneshot(self.wav_signal, self.wav_fs)
            else:
                self.audio_engine.play_oneshot(
                    self.reconstructions[key]["reconstructed"], self.wav_fs
                )
        except Exception as exc:
            QMessageBox.warning(self, "Error de reproducción", str(exc))


class ExperimentsTab(QWidget):
    """Apartado 11: Pruebas experimentales obligatorias A, B y C."""

    def __init__(
        self,
        bank: OscillatorBank,
        analyzer: SpectralAnalyzer,
        on_load_exp_a_cb,
        on_load_exp_b_cb,
        on_open_exp_c_cb,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.bank = bank
        self.analyzer = analyzer
        self.on_load_exp_a_cb = on_load_exp_a_cb
        self.on_load_exp_b_cb = on_load_exp_b_cb
        self.on_open_exp_c_cb = on_open_exp_c_cb

        layout = QVBoxLayout(self)
        subtabs = QTabWidget()
        subtabs.addTab(self._build_exp_a(), "Exp. A: Señales Periódicas (440 Hz)")
        subtabs.addTab(self._build_exp_b(), "Exp. B: Influencia de la Fase")
        subtabs.addTab(self._build_exp_c(), "Exp. C: Reconstrucción WAV")
        layout.addWidget(subtabs)

        self._run_exp_a("Sinusoidal")
        self._run_exp_b(0.0)

    def _build_exp_a(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Forma de onda (f₀ = 440 Hz):"))
        self.exp_a_wave_combo = QComboBox()
        self.exp_a_wave_combo.addItems(["Sinusoidal", "Cuadrada", "Triangular", "Diente de sierra"])
        self.exp_a_wave_combo.currentTextChanged.connect(self._run_exp_a)

        self.exp_a_play_btn = QPushButton("Cargar y escuchar en sintetizador")
        self.exp_a_play_btn.clicked.connect(
            lambda: self.on_load_exp_a_cb(self.exp_a_wave_combo.currentText())
        )
        bar.addWidget(self.exp_a_wave_combo)
        bar.addWidget(self.exp_a_play_btn)
        bar.addStretch()
        layout.addLayout(bar)

        plots_layout = QHBoxLayout()
        self.exp_a_time_plot = pg.PlotWidget(title="Representación Temporal (440 Hz)")
        self.exp_a_time_plot.setLabel("bottom", "Tiempo (ms)")
        self.exp_a_time_plot.setLabel("left", "Amplitud")
        self.exp_a_time_plot.showGrid(x=True, y=True, alpha=0.3)
        self.exp_a_time_curve = self.exp_a_time_plot.plot(pen=pg.mkPen("#2980b9", width=2))

        self.exp_a_spec_plot = pg.PlotWidget(title="Espectro de Magnitud y Armónicos")
        self.exp_a_spec_plot.setLabel("bottom", "Frecuencia (Hz)")
        self.exp_a_spec_plot.setLabel("left", "Magnitud")
        self.exp_a_spec_plot.showGrid(x=True, y=True, alpha=0.3)
        self.exp_a_spec_curve = self.exp_a_spec_plot.plot(pen=pg.mkPen("#27ae60", width=2))
        self.exp_a_peaks_scatter = pg.ScatterPlotItem(size=8, brush=pg.mkBrush("#c0392b"))
        self.exp_a_spec_plot.addItem(self.exp_a_peaks_scatter)

        plots_layout.addWidget(self.exp_a_time_plot)
        plots_layout.addWidget(self.exp_a_spec_plot)
        layout.addLayout(plots_layout, stretch=2)

        self.exp_a_table = QTableWidget(0, 5)
        self.exp_a_table.setHorizontalHeaderLabels(
            [
                "Armónico (k)",
                "Frecuencia (Hz)",
                "Amplitud Teórica",
                "Amplitud Experimental",
                "Error Absoluto",
            ]
        )
        self.exp_a_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.exp_a_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.exp_a_table, stretch=2)
        return tab

    def _run_exp_a(self, waveform: str) -> None:
        fs = self.bank.sample_rate
        f0 = 440.0
        num_harmonics = min(self.bank.num_oscillators, max(1, int((fs * 0.5) // f0)))
        # Ventana coherente (delta_f = 10 Hz -> 440 Hz cae en bin exacto)
        n_samples = max(480, int(round(fs / 10.0)))

        freqs = np.array([k * f0 for k in range(1, num_harmonics + 1)], dtype=np.float64)
        amps = np.zeros(num_harmonics, dtype=np.float64)
        phases = np.zeros(num_harmonics, dtype=np.float64)
        for idx, k in enumerate(range(1, num_harmonics + 1)):
            amps[idx], phases[idx] = self.bank.theoretical_fourier_term(waveform, k)

        sig = SynthesisEngine.synthesize_static_signal(freqs, amps, phases, fs, n_samples)

        # Mostrar 3 periodos (~6.82 ms)
        n_show = min(n_samples, int(round(fs * 3.0 / f0)))
        t_ms = np.arange(n_show, dtype=np.float64) * (1000.0 / fs)
        self.exp_a_time_curve.setData(t_ms, sig[:n_show])

        spec = self.analyzer.analyze_spectrum(
            sig, fs, window_type="Rectangular", method="FFT (NumPy)", fundamental_hint=f0
        )
        self.exp_a_spec_curve.setData(spec["freqs"], spec["magnitude"])
        self.exp_a_spec_plot.setXRange(0.0, min(fs * 0.5, f0 * (num_harmonics + 1)))

        measured = self.analyzer.measure_harmonic_amplitudes(
            spec["freqs"], spec["magnitude"], spec["phase"], f0, num_harmonics, tolerance_hz=15.0
        )

        self.exp_a_peaks_scatter.setData(
            [m[1] for m in measured if m[2] > 1e-3],
            [m[2] for m in measured if m[2] > 1e-3],
        )

        self.exp_a_table.setRowCount(num_harmonics)
        for row_idx, (k, f_meas, amp_exp, _ph) in enumerate(measured):
            amp_theo = amps[row_idx]
            err = abs(amp_theo - amp_exp)
            vals = [
                str(k),
                f"{k * f0:.1f} (med: {f_meas:.1f})",
                f"{amp_theo:.5f}",
                f"{amp_exp:.5f}",
                f"{err:.6f}",
            ]
            for col_idx, val in enumerate(vals):
                self.exp_a_table.setItem(row_idx, col_idx, QTableWidgetItem(val))

    def _build_exp_b(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("x(t) = A·sin(ω₀t) + (A/2)·sin(3ω₀t + φ)  |  φ:"))

        self.current_phi = 0.0
        phi_options = [("0", 0.0), ("π/4", np.pi / 4.0), ("π/2", np.pi / 2.0), ("π", np.pi)]
        for label, val in phi_options:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, v=val: self._run_exp_b(v))
            bar.addWidget(btn)

        bar.addWidget(QLabel("A:"))
        self.exp_b_amp_spin = QDoubleSpinBox()
        self.exp_b_amp_spin.setRange(0.1, 1.0)
        self.exp_b_amp_spin.setValue(0.6)
        self.exp_b_amp_spin.setSingleStep(0.1)
        self.exp_b_amp_spin.valueChanged.connect(lambda _v: self._run_exp_b(self.current_phi))
        bar.addWidget(self.exp_b_amp_spin)

        self.exp_b_play_btn = QPushButton("Cargar y escuchar en sintetizador")
        self.exp_b_play_btn.clicked.connect(
            lambda: self.on_load_exp_b_cb(self.exp_b_amp_spin.value(), self.current_phi)
        )
        bar.addWidget(self.exp_b_play_btn)
        bar.addStretch()
        layout.addLayout(bar)

        self.exp_b_metrics = QLabel()
        self.exp_b_metrics.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.exp_b_metrics)

        self.exp_b_time_plot = pg.PlotWidget(title="Señal Temporal x(t) (punteada: referencia φ = 0)")
        self.exp_b_time_plot.setLabel("bottom", "Tiempo (ms)")
        self.exp_b_time_plot.setLabel("left", "Amplitud")
        self.exp_b_time_plot.showGrid(x=True, y=True, alpha=0.3)
        self.exp_b_ref_curve = self.exp_b_time_plot.plot(
            pen=pg.mkPen("#95a5a6", width=1.5, style=Qt.PenStyle.DashLine)
        )
        self.exp_b_time_curve = self.exp_b_time_plot.plot(pen=pg.mkPen("#2980b9", width=2))

        bottom_plots = QHBoxLayout()
        self.exp_b_mag_plot = pg.PlotWidget(title="Espectro de Magnitud (Invariante a φ)")
        self.exp_b_mag_plot.setLabel("bottom", "Frecuencia (Hz)")
        self.exp_b_mag_plot.setLabel("left", "Magnitud")
        self.exp_b_mag_plot.showGrid(x=True, y=True, alpha=0.3)
        self.exp_b_mag_curve = self.exp_b_mag_plot.plot(pen=pg.mkPen("#27ae60", width=2))

        self.exp_b_phase_plot = pg.PlotWidget(title="Espectro de Fase (rad)")
        self.exp_b_phase_plot.setLabel("bottom", "Frecuencia (Hz)")
        self.exp_b_phase_plot.setLabel("left", "Fase (rad)")
        self.exp_b_phase_plot.setYRange(-np.pi - 0.3, np.pi + 0.3)
        self.exp_b_phase_plot.showGrid(x=True, y=True, alpha=0.3)
        self.exp_b_phase_scatter = pg.ScatterPlotItem(size=10, brush=pg.mkBrush("#e74c3c"))
        self.exp_b_phase_curve = self.exp_b_phase_plot.plot(pen=pg.mkPen("#8e44ad", width=1.5))
        self.exp_b_phase_plot.addItem(self.exp_b_phase_scatter)

        bottom_plots.addWidget(self.exp_b_mag_plot)
        bottom_plots.addWidget(self.exp_b_phase_plot)

        layout.addWidget(self.exp_b_time_plot, stretch=2)
        layout.addLayout(bottom_plots, stretch=2)
        return tab

    def _run_exp_b(self, phi: float) -> None:
        self.current_phi = float(phi)
        fs = self.bank.sample_rate
        f0 = 440.0
        amp = self.exp_b_amp_spin.value()
        n_samples = max(480, int(round(fs / 10.0)))

        freqs = np.array([f0, 3.0 * f0], dtype=np.float64)
        amps = np.array([amp, 0.5 * amp], dtype=np.float64)

        sig_ref = SynthesisEngine.synthesize_static_signal(
            freqs, amps, np.array([0.0, 0.0]), fs, n_samples
        )
        sig = SynthesisEngine.synthesize_static_signal(
            freqs, amps, np.array([0.0, phi]), fs, n_samples
        )

        n_show = min(n_samples, int(round(fs * 2.5 / f0)))
        t_ms = np.arange(n_show, dtype=np.float64) * (1000.0 / fs)
        self.exp_b_ref_curve.setData(t_ms, sig_ref[:n_show])
        self.exp_b_time_curve.setData(t_ms, sig[:n_show])

        spec = self.analyzer.analyze_spectrum(
            sig, fs, window_type="Rectangular", method="FFT (NumPy)", fundamental_hint=f0
        )
        self.exp_b_mag_curve.setData(spec["freqs"], spec["magnitude"])
        self.exp_b_mag_plot.setXRange(0.0, 2000.0)

        self.exp_b_phase_curve.setData(spec["freqs"], spec["phase_masked"])
        sig_mask = spec["significant_mask"]
        self.exp_b_phase_scatter.setData(spec["freqs"][sig_mask], spec["phase"][sig_mask])
        self.exp_b_phase_plot.setXRange(0.0, 2000.0)

        meas = self.analyzer.measure_harmonic_amplitudes(
            spec["freqs"], spec["magnitude"], spec["phase"], f0, 3, tolerance_hz=15.0
        )
        mag_1, ph_1 = meas[0][2], meas[0][3]
        mag_3, ph_3 = meas[2][2], meas[2][3]
        delta_phi = (ph_3 - ph_1) % (2.0 * np.pi)

        self.exp_b_metrics.setText(
            f"φ = {phi:.3f} rad | |X(f₀)| = {mag_1:.3f}, |X(3f₀)| = {mag_3:.3f} | "
            f"∠X(f₀) = {ph_1:.3f} rad, ∠X(3f₀) = {ph_3:.3f} rad | Δφ medida = {delta_phi:.3f} rad"
        )

    def _build_exp_c(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        info = QLabel(
            "Experimento C: Análisis y reconstrucción de audio WAV mediante IDFT.\n\n"
            "Procedimiento en la pestaña 'Reconstrucción IDFT (WAV)':\n"
            "1. Cargar un archivo WAV y convertirlo automáticamente a mono.\n"
            "2. Visualizar su frecuencia de muestreo y espectro de magnitud.\n"
            "3. Comparar reconstrucciones conservando 100 %, 10 % y 1 % de componentes.\n"
            "4. Evaluar MSE, SER (dB) y comparar auditivamente cada reconstrucción."
        )
        info.setWordWrap(True)
        btn = QPushButton("Abrir módulo de Reconstrucción IDFT (WAV)")
        btn.clicked.connect(self.on_open_exp_c_cb)
        layout.addWidget(info)
        layout.addWidget(btn)
        layout.addStretch()
        return tab


class MainWindow(QMainWindow):
    """Ventana principal de Fourier Synth Lab con distribución estricta de 3 paneles."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Fourier Synth Lab - Análisis de Señales")
        self.resize(1380, 820)

        # Inicialización de módulos lógicos
        self.bank = OscillatorBank(
            num_oscillators=12,
            fundamental_freq=440.0,
            sample_rate=48000,
            active_count=8,
        )
        self.synthesis_engine = SynthesisEngine(num_oscillators=self.bank.num_oscillators)
        self.sample_buffer = SampleBuffer(capacity=32768)
        self.audio_engine = AudioEngine(
            bank=self.bank,
            synthesis_engine=self.synthesis_engine,
            sample_buffer=self.sample_buffer,
            sample_rate=48000,
            block_size=512,
            initial_volume=0.25,
        )
        self.analyzer = SpectralAnalyzer()
        self._frame_counter = 0

        self._build_ui()

        # Temporizador de actualización en tiempo real (30 Hz)
        self.update_timer = QTimer(self)
        self.update_timer.setInterval(33)
        self.update_timer.timeout.connect(self._on_timer_tick)
        self.update_timer.start()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # 1. PANEL IZQUIERDO: Controles generales, audio, muestreo y análisis
        left_panel = self._build_left_panel()
        splitter.addWidget(left_panel)

        # 2. PANEL CENTRAL: Gráficas en tiempo y frecuencia + Reconstrucción + Experimentos
        center_panel = self._build_center_panel()
        splitter.addWidget(center_panel)

        # 3. PANEL DERECHO: Banco de osciladores (siempre a la derecha)
        self.osc_panel = OscillatorBankPanel(
            bank=self.bank, on_user_edit_callback=self._on_oscillator_manual_edit
        )
        self.osc_panel.setMinimumWidth(340)
        splitter.addWidget(self.osc_panel)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([310, 710, 360])

    def _build_left_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(360)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(8)

        # Grupo Audio y Volumen
        audio_group = QGroupBox("Reproducción y Volumen")
        audio_layout = QGridLayout(audio_group)

        self.play_btn = QPushButton("Reproducir")
        self.pause_btn = QPushButton("Pausar")
        self.pause_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._on_play)
        self.pause_btn.clicked.connect(self._on_pause)

        self.status_label = QLabel("Estado: Pausado")
        self.clip_label = QLabel("")
        self.clip_label.setStyleSheet("color: #c0392b; font-weight: bold;")

        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(25)
        self.vol_value_label = QLabel("0.25")
        self.vol_slider.valueChanged.connect(self._on_volume_changed)

        audio_layout.addWidget(self.play_btn, 0, 0)
        audio_layout.addWidget(self.pause_btn, 0, 1)
        audio_layout.addWidget(self.status_label, 1, 0, 1, 2)
        audio_layout.addWidget(self.clip_label, 2, 0, 1, 2)
        audio_layout.addWidget(QLabel("Volumen general:"), 3, 0)
        audio_layout.addWidget(self.vol_value_label, 3, 1, Qt.AlignmentFlag.AlignRight)
        audio_layout.addWidget(self.vol_slider, 4, 0, 1, 2)
        layout.addWidget(audio_group)

        # Grupo Configuración del Sintetizador
        synth_group = QGroupBox("Configuración General")
        synth_layout = QGridLayout(synth_group)

        self.f0_spin = QDoubleSpinBox()
        self.f0_spin.setRange(20.0, 10000.0)
        self.f0_spin.setValue(440.0)
        self.f0_spin.setSuffix(" Hz")
        self.f0_spin.valueChanged.connect(self._on_f0_changed)

        self.waveform_combo = QComboBox()
        self.waveform_combo.addItems(list(WAVEFORM_TYPES))
        self.waveform_combo.currentTextChanged.connect(self._on_waveform_changed)

        self.active_osc_spin = QSpinBox()
        self.active_osc_spin.setRange(1, self.bank.num_oscillators)
        self.active_osc_spin.setValue(self.bank.active_count)
        self.active_osc_spin.valueChanged.connect(self._on_active_count_changed)

        synth_layout.addWidget(QLabel("Fundamental (f₀):"), 0, 0)
        synth_layout.addWidget(self.f0_spin, 0, 1)
        synth_layout.addWidget(QLabel("Forma de onda:"), 1, 0)
        synth_layout.addWidget(self.waveform_combo, 1, 1)
        synth_layout.addWidget(QLabel("Osciladores activos:"), 2, 0)
        synth_layout.addWidget(self.active_osc_spin, 2, 1)
        layout.addWidget(synth_group)

        # Grupo Muestreo y Aliasing
        sampling_group = QGroupBox("Muestreo y Aliasing")
        sampling_layout = QGridLayout(sampling_group)

        self.fs_combo = QComboBox()
        self.fs_combo.addItems(["48000", "44100", "22050", "16000", "8000"])
        self.fs_combo.setCurrentText("48000")
        self.fs_combo.currentTextChanged.connect(self._on_audio_config_changed)

        self.audio_block_combo = QComboBox()
        self.audio_block_combo.addItems(["256", "512", "1024", "2048"])
        self.audio_block_combo.setCurrentText("512")
        self.audio_block_combo.currentTextChanged.connect(self._on_audio_config_changed)

        self.nyquist_label = QLabel("Límite Nyquist: 24000.0 Hz")
        self.exp_aliasing_cb = QCheckBox("Modo experimental (permitir aliasing)")
        self.exp_aliasing_cb.toggled.connect(self._on_nyquist_toggled)

        sampling_layout.addWidget(QLabel("Muestreo (fs Hz):"), 0, 0)
        sampling_layout.addWidget(self.fs_combo, 0, 1)
        sampling_layout.addWidget(QLabel("Bloque audio:"), 1, 0)
        sampling_layout.addWidget(self.audio_block_combo, 1, 1)
        sampling_layout.addWidget(self.nyquist_label, 2, 0, 1, 2)
        sampling_layout.addWidget(self.exp_aliasing_cb, 3, 0, 1, 2)
        layout.addWidget(sampling_group)

        # Grupo Configuración del Análisis Espectral
        analysis_group = QGroupBox("Configuración del Análisis")
        analysis_layout = QGridLayout(analysis_group)

        self.analysis_n_combo = QComboBox()
        self.analysis_n_combo.addItems(["512", "1024", "2048", "4096", "8192"])
        self.analysis_n_combo.setCurrentText("4096")

        self.window_combo = QComboBox()
        self.window_combo.addItems(["Hann", "Rectangular"])

        self.scale_combo = QComboBox()
        self.scale_combo.addItems(["Lineal", "Logarítmica (dB)"])

        self.method_combo = QComboBox()
        self.method_combo.addItems(
            ["FFT (NumPy)", "DFT (Matemática)", "Comparar DFT vs FFT"]
        )

        analysis_layout.addWidget(QLabel("Bloque análisis (N):"), 0, 0)
        analysis_layout.addWidget(self.analysis_n_combo, 0, 1)
        analysis_layout.addWidget(QLabel("Ventana:"), 1, 0)
        analysis_layout.addWidget(self.window_combo, 1, 1)
        analysis_layout.addWidget(QLabel("Escala magnitud:"), 2, 0)
        analysis_layout.addWidget(self.scale_combo, 2, 1)
        analysis_layout.addWidget(QLabel("Transformada:"), 3, 0)
        analysis_layout.addWidget(self.method_combo, 3, 1)
        layout.addWidget(analysis_group)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    def _build_center_panel(self) -> QWidget:
        self.center_tabs = QTabWidget()

        # Pestaña 1: Monitor en tiempo real y Analizador Espectral
        live_tab = QWidget()
        live_layout = QVBoxLayout(live_tab)

        self.time_monitor = TimeDomainMonitor()
        live_layout.addWidget(self.time_monitor, stretch=2)

        # Analizador espectral (Magnitud + Fase + lectura armónica)
        self.mag_plot = pg.PlotWidget(title="Espectro de Magnitud (Unilateral)")
        self.mag_plot.setLabel("bottom", "Frecuencia (Hz)")
        self.mag_plot.setLabel("left", "Magnitud")
        self.mag_plot.showGrid(x=True, y=True, alpha=0.3)
        self.mag_plot.addLegend()
        self.mag_curve = self.mag_plot.plot(name="Espectro principal", pen=pg.mkPen("#27ae60", width=2))
        self.dft_compare_curve = self.mag_plot.plot(
            name="DFT Matemática",
            pen=pg.mkPen("#e67e22", width=1.5, style=Qt.PenStyle.DashLine),
        )
        self.f0_marker = pg.InfiniteLine(pos=440.0, angle=90, pen=pg.mkPen("#c0392b", width=1, style=Qt.PenStyle.DotLine))
        self.mag_plot.addItem(self.f0_marker)
        self.peaks_scatter = pg.ScatterPlotItem(size=7, brush=pg.mkBrush("#c0392b"))
        self.mag_plot.addItem(self.peaks_scatter)

        self.phase_plot = pg.PlotWidget(title="Espectro de Fase (rad)")
        self.phase_plot.setLabel("bottom", "Frecuencia (Hz)")
        self.phase_plot.setLabel("left", "Fase (rad)")
        self.phase_plot.setYRange(-np.pi - 0.25, np.pi + 0.25)
        self.phase_plot.showGrid(x=True, y=True, alpha=0.3)
        self.phase_curve = self.phase_plot.plot(pen=pg.mkPen("#8e44ad", width=1.5))
        self.phase_scatter = pg.ScatterPlotItem(size=6, brush=pg.mkBrush("#d35400"))
        self.phase_plot.addItem(self.phase_scatter)

        self.spectral_info_label = QLabel("Presiona 'Reproducir' para visualizar el espectro en vivo.")
        self.spectral_info_label.setWordWrap(True)

        live_layout.addWidget(self.mag_plot, stretch=2)
        live_layout.addWidget(self.phase_plot, stretch=1)
        live_layout.addWidget(self.spectral_info_label)

        # Pestaña 2: Reconstrucción IDFT (WAV)
        #self.reconstruction_tab = ReconstructionTab(
        #    analyzer=self.analyzer,
        #    audio_engine=self.audio_engine,
        #    on_audio_stop_synth_cb=self._on_pause,
        #)

        # ----------------------------------------------------------------------------------------------------------------------------------------------

        # Pestaña 3: Pruebas experimentales
        #self.experiments_tab = ExperimentsTab(
        #    bank=self.bank,
        #    analyzer=self.analyzer,
        #    on_load_exp_a_cb=self._load_experiment_a,
        #    on_load_exp_b_cb=self._load_experiment_b,
        #    on_open_exp_c_cb=lambda: self.center_tabs.setCurrentWidget(self.reconstruction_tab),
        #)

        self.center_tabs.addTab(live_tab, "Tiempo y Espectro")
        #self.center_tabs.addTab(self.reconstruction_tab, "Reconstrucción IDFT (WAV)")
        #self.center_tabs.addTab(self.experiments_tab, "Experimentos (A, B, C)")
        return self.center_tabs

    # --- Manejadores de eventos ---

    def _on_play(self) -> None:
        try:
            self.audio_engine.stop_oneshot()
            self.audio_engine.start()
            self.play_btn.setEnabled(False)
            self.pause_btn.setEnabled(True)
            self.status_label.setText(
                f"Estado: Reproduciendo ({self.audio_engine.sample_rate} Hz)"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error de Audio", str(exc))

    def _on_pause(self) -> None:
        self.audio_engine.pause()
        self.play_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.status_label.setText("Estado: Pausado")
        self.clip_label.setText("")

    def _on_volume_changed(self, value: int) -> None:
        vol = value / 100.0
        self.vol_value_label.setText(f"{vol:.2f}")
        self.audio_engine.set_volume(vol)

    def _on_f0_changed(self, freq: float) -> None:
        self.bank.set_fundamental_freq(freq)
        self.osc_panel.refresh_from_bank()

    def _on_waveform_changed(self, waveform: str) -> None:
        if waveform == "Personalizada":
            return
        self.bank.apply_waveform_preset(waveform)
        self.osc_panel.refresh_from_bank()

    def _on_active_count_changed(self, count: int) -> None:
        self.bank.set_active_count(count)
        self.osc_panel.refresh_from_bank()

    def _on_oscillator_manual_edit(self) -> None:
        self.waveform_combo.blockSignals(True)
        self.waveform_combo.setCurrentText("Personalizada")
        self.waveform_combo.blockSignals(False)

    def _on_audio_config_changed(self, _text: str) -> None:
        fs = int(self.fs_combo.currentText())
        block_size = int(self.audio_block_combo.currentText())
        try:
            self.audio_engine.reconfigure(sample_rate=fs, block_size=block_size)
        except Exception as exc:
            QMessageBox.critical(self, "Error al reconfigurar audio", str(exc))
            self._on_pause()

        self.nyquist_label.setText(f"Límite Nyquist: {fs * 0.5:.1f} Hz")
        if self.audio_engine.is_playing:
            self.status_label.setText(f"Estado: Reproduciendo ({fs} Hz)")
        self.osc_panel.refresh_from_bank()

    def _on_nyquist_toggled(self, experimental_aliasing: bool) -> None:
        # Modo experimental activado => desactivar protección de Nyquist
        self.bank.set_nyquist_protection(not experimental_aliasing)
        self.osc_panel.refresh_from_bank()

    def _load_experiment_a(self, waveform: str) -> None:
        self.f0_spin.blockSignals(True)
        self.f0_spin.setValue(440.0)
        self.f0_spin.blockSignals(False)
        self.bank.set_fundamental_freq(440.0)

        self.waveform_combo.setCurrentText(waveform)
        self.center_tabs.setCurrentIndex(0)
        self._on_play()

    def _load_experiment_b(self, amp: float, phi: float) -> None:
        self.f0_spin.blockSignals(True)
        self.f0_spin.setValue(440.0)
        self.f0_spin.blockSignals(False)

        self.active_osc_spin.blockSignals(True)
        self.active_osc_spin.setValue(3)
        self.active_osc_spin.blockSignals(False)

        self.waveform_combo.blockSignals(True)
        self.waveform_combo.setCurrentText("Personalizada")
        self.waveform_combo.blockSignals(False)

        self.bank.set_custom_two_tone(440.0, amp, phi)
        self.osc_panel.refresh_from_bank()
        self.center_tabs.setCurrentIndex(0)
        self._on_play()

    def _on_timer_tick(self) -> None:
        self._frame_counter += 1

        if self.audio_engine.clipping_detected:
            self.clip_label.setText("Advertencia: saturación recortada")
        else:
            self.clip_label.setText("")

        # Si el usuario está viendo otra pestaña, no sobrecargar el renderizado en vivo
        if self.center_tabs.currentIndex() != 0:
            return

        n_analysis = int(self.analysis_n_combo.currentText())
        fs = self.audio_engine.sample_rate
        samples = self.sample_buffer.read_latest(n_analysis)

        self.time_monitor.update_plot(samples, fs)

        if float(np.max(np.abs(samples))) < 1e-7:
            return

        method = self.method_combo.currentText()
        # Para DFT matemática pesada (O(N^2)), limitar tasa de cálculo a ~4 Hz para mantener fluidez de GUI
        if method in ("DFT (Matemática)", "Comparar DFT vs FFT") and (self._frame_counter % 8 != 0):
            return

        window_type = self.window_combo.currentText()
        scale_mode = self.scale_combo.currentText()
        f0_hint = self.bank.fundamental_freq

        spec = self.analyzer.analyze_spectrum(
            signal=samples,
            sample_rate=fs,
            window_type=window_type,
            method=method,
            fundamental_hint=f0_hint,
        )

        freqs = spec["freqs"]
        if scale_mode == "Logarítmica (dB)":
            y_mag = spec["magnitude_db"]
            self.mag_plot.setLabel("left", "Magnitud (dB)")
        else:
            y_mag = spec["magnitude"]
            self.mag_plot.setLabel("left", "Magnitud")

        self.mag_curve.setData(freqs, y_mag)

        if spec["dft_magnitude"] is not None:
            y_dft = (
                20.0 * np.log10(np.maximum(spec["dft_magnitude"], 1e-12))
                if scale_mode == "Logarítmica (dB)"
                else spec["dft_magnitude"]
            )
            self.dft_compare_curve.setData(freqs, y_dft)
        else:
            self.dft_compare_curve.clear()

        if spec["detected_f0"] > 0.0:
            self.f0_marker.setPos(spec["detected_f0"])

        peaks = spec["detected_peaks"]
        if peaks:
            px = [p[0] for p in peaks]
            py = [
                20.0 * np.log10(max(p[1], 1e-12)) if scale_mode == "Logarítmica (dB)" else p[1]
                for p in peaks
            ]
            self.peaks_scatter.setData(px, py)
        else:
            self.peaks_scatter.clear()

        self.phase_curve.setData(freqs, spec["phase_masked"])
        sig_mask = spec["significant_mask"]
        self.phase_scatter.setData(freqs[sig_mask], spec["phase"][sig_mask])

        # Texto resumen de componentes detectadas y comparación DFT vs FFT
        top_peaks = sorted(peaks, key=lambda p: p[0])[:6]
        peaks_str = ", ".join(f"{f:.1f} Hz ({m:.3f})" for f, m in top_peaks) if top_peaks else "Ninguna"
        info_parts = [
            f"f₀ detectada: {spec['detected_f0']:.1f} Hz",
            f"Δf = {fs / n_analysis:.2f} Hz",
            f"Componentes: {peaks_str}",
        ]
        if spec["dft_fft_max_error"] is not None:
            info_parts.append(
                f"DFT={spec['dft_time_ms']:.1f} ms vs FFT={spec['fft_time_ms']:.2f} ms | "
                f"Error máx={spec['dft_fft_max_error']:.2e}"
            )
        elif spec["dft_time_ms"] is not None:
            info_parts.append(f"Tiempo DFT={spec['dft_time_ms']:.1f} ms")
        elif spec["fft_time_ms"] is not None:
            info_parts.append(f"Tiempo FFT={spec['fft_time_ms']:.2f} ms")

        self.spectral_info_label.setText(" | ".join(info_parts))

    def closeEvent(self, event) -> None:
        self.update_timer.stop()
        self.audio_engine.pause()
        self.audio_engine.stop_oneshot()
        super().closeEvent(event)


def main() -> None:
    pg.setConfigOptions(antialias=True)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()