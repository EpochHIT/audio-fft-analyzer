"""
主 GUI 应用 —— 基于 PyQt6 + PyQtGraph 的音频频谱分析仪
支持: 时域波形 / 频域频谱 / 频谱瀑布图 / 节拍检测 / 噪声抑制 /
       音频文件导入 / 同步外放 / 鼠标悬停提示
"""
import sys
import os
import json
import numpy as np
from collections import deque
from datetime import datetime

from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import sounddevice as sd

try:
    from .fft import custom_fft, fft_freq, amplitude_spectrum, next_pow2
    from .audio import AudioProcessor, AudioFileLoader
except ImportError:
    from fft import custom_fft, fft_freq, amplitude_spectrum, next_pow2
    from audio import AudioProcessor, AudioFileLoader

# ── 配色方案 ──────────────────────────────────────────────────
COLORS = {
    "bg": "#0c1012",
    "panel_bg": "#151b1e",
    "panel_alt": "#101619",
    "border": "#2a3539",
    "text": "#edf4f2",
    "muted": "#91a09d",
    "accent": "#40e0d0",
    "accent2": "#ffd166",
    "accent3": "#f78c6b",
    "green": "#7ee787",
    "red": "#ff6b6b",
    "orange": "#ffb454",
    "waveform": "#40e0d0",
    "spectrum": "#ffd166",
    "peak": "#ff6b6b",
    "plot_bg": "#080c0e",
}

STYLESHEET = f"""
QMainWindow {{
    background-color: {COLORS["bg"]};
}}
QWidget {{
    background-color: {COLORS["bg"]};
    color: {COLORS["text"]};
    font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 13px;
}}
QLabel {{
    background: transparent;
    color: {COLORS["text"]};
}}
QPushButton {{
    background-color: {COLORS["panel_bg"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 5px;
    padding: 8px 12px;
    min-height: 20px;
}}
QPushButton:hover {{
    border-color: {COLORS["accent"]};
    background-color: #192326;
}}
QPushButton:pressed {{
    background-color: #203034;
}}
QPushButton:checked {{
    background-color: {COLORS["accent"]};
    color: #07100f;
    border-color: {COLORS["accent"]};
    font-weight: 700;
}}
QPushButton:disabled {{
    color: #65716f;
    border-color: #222b2e;
}}
QComboBox {{
    background-color: {COLORS["panel_alt"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 5px;
    padding: 7px 10px;
    min-height: 20px;
}}
QComboBox:hover {{
    border-color: {COLORS["accent"]};
}}
QComboBox QAbstractItemView {{
    background-color: {COLORS["panel_bg"]};
    color: {COLORS["text"]};
    selection-background-color: {COLORS["accent"]};
    selection-color: #07100f;
}}
QCheckBox {{
    background: transparent;
    spacing: 8px;
    padding: 4px 0;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid #52615e;
    background: {COLORS["panel_alt"]};
}}
QCheckBox::indicator:checked {{
    background: {COLORS["accent"]};
    border-color: {COLORS["accent"]};
}}
QSpinBox {{
    background: {COLORS["panel_alt"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 5px;
    padding: 7px;
}}
QProgressBar {{
    background: {COLORS["panel_alt"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 3px;
    height: 7px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background: {COLORS["accent"]};
    border-radius: 2px;
}}
QGroupBox {{
    background: {COLORS["panel_bg"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 6px;
    margin-top: 12px;
    padding: 14px 10px 10px 10px;
    font-weight: 700;
    color: {COLORS["muted"]};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}}
QSplitter::handle {{
    background: {COLORS["border"]};
    width: 1px;
    height: 1px;
}}
QToolTip {{
    background-color: {COLORS["panel_bg"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["accent"]};
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 12px;
}}
"""

pg.setConfigOption("background", COLORS["plot_bg"])
pg.setConfigOption("foreground", COLORS["text"])
pg.setConfigOptions(antialias=True)


class FrequencyAxis:
    """管理频率轴刻度切换（线性/对数）。"""
    def __init__(self, plot_widget: pg.PlotWidget):
        self.plot = plot_widget
        self._log_scale = False

    def set_log_scale(self, enabled: bool):
        self._log_scale = enabled
        if enabled:
            self.plot.setLogMode(x=True, y=False)
        else:
            self.plot.setLogMode(x=False, y=False)

    @property
    def is_log(self):
        return self._log_scale


class BeatDetector:
    """基于频谱通量的简易节拍检测。"""
    def __init__(self, history_sec: float = 2.0, fs: int = 44100):
        self.fs = fs
        self.energy_history = deque(maxlen=100)
        self.avg_energy = 0.0
        self.threshold_factor = 1.5

    def detect(self, spectrum_amp, fft_size: int) -> bool:
        N = len(spectrum_amp)
        freq_res = self.fs / (2 * (N - 1))
        low_bin_end = min(int(150 / freq_res) + 1, len(spectrum_amp))
        low_bin_start = max(1, int(20 / freq_res))
        energy = float(np.sum(spectrum_amp[low_bin_start:low_bin_end]))
        self.energy_history.append(energy)
        if len(self.energy_history) > 1:
            self.avg_energy = float(np.mean(self.energy_history))
            if self.avg_energy > 1e-8 and energy > self.avg_energy * self.threshold_factor:
                return True
        return False


class SpectrumAnalyzer(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("音频频谱分析仪 — FFT Spectrum Analyzer")
        self.setMinimumSize(1000, 650)
        self.resize(1280, 820)

        # ── 核心参数 ──
        self.fs = 44100
        self.window_size = 4096
        self.update_interval = 30  # ms

        # ── 音频处理器 ──
        self.audio_processor = AudioProcessor(fs=self.fs)
        self._playing = False

        # ── 文件模式 ──
        self._file_loader: AudioFileLoader | None = None
        self._file_mode = False

        # ── 节拍检测 ──
        self.beat_detector = BeatDetector(fs=self.fs)

        # ── 噪声抑制 ──
        self._noise_profile: np.ndarray | None = None
        self._noise_reduction_enabled = False
        self._noise_subtract_ratio = 0.85
        self._noise_display_floor_ratio = 0.08

        # ── 频谱瀑布图 ──
        self.spectrogram_history: np.ndarray | None = None
        self._spectrogram_enabled = False
        self.spec_rows = 150

        # ── 节拍防抖 ──
        self._last_beat_time = 0
        self._beat_cooldown = 150

        # ── 同步外放 ──
        self._audio_output_enabled = True
        self._out_stream: sd.OutputStream | None = None
        self._out_pos = 0
        self._last_metrics = {
            "peak_hz": 0.0,
            "rms": 0.0,
            "centroid_hz": 0.0,
            "dominant_band": "待测",
        }

        self._init_ui()
        self._init_plots()
        self._init_timer()

    # ════════════════ UI 布局 ══════════════════════════════════
    def _init_ui_legacy(self):
        self.setStyleSheet(STYLESHEET)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(4)

        # ── 标题行 ──
        title = QtWidgets.QLabel("🎵 音频频谱分析仪  |  FFT Spectrum Analyzer")
        title.setStyleSheet(f"font-size: 16px; font-weight: bold; color: {COLORS['accent']}; background: transparent; padding: 2px 0;")
        title.setToolTip("基于自定义迭代基-2 DIT Cooley-Tukey FFT 算法的实时频谱分析工具")
        layout.addWidget(title)

        # ── 控制栏 1: 播放 + 文件 ──
        bar1 = QtWidgets.QHBoxLayout()

        self.btn_play = QtWidgets.QPushButton("▶ 开始监听")
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setToolTip(
            "麦克风模式: 开始/停止实时音频采集与频谱分析\n"
            "文件模式: 开始/停止加载音频文件的逐帧频谱分析"
        )
        bar1.addWidget(self.btn_play)

        self.btn_open_file = QtWidgets.QPushButton("📂 打开音频文件")
        self.btn_open_file.clicked.connect(self._open_audio_file)
        self.btn_open_file.setToolTip(
            "打开 WAV/FLAC/OGG 音频文件进行分析\n"
            "也可以直接将文件拖放到程序窗口\n"
            "加载后麦克风自动关闭，模式自动切换"
        )
        bar1.addWidget(self.btn_open_file)

        self.chk_audio_out = QtWidgets.QCheckBox("🔊 同步外放")
        self.chk_audio_out.setChecked(True)
        self.chk_audio_out.setToolTip(
            "文件模式下将音频同步输出到扬声器/耳机\n"
            "勾选后使用 OBS 录制时可同步录入声音\n"
            "取消勾选仅做静默频谱分析"
        )
        self.chk_audio_out.clicked.connect(self._toggle_audio_out)
        bar1.addWidget(self.chk_audio_out)

        self.label_mode = QtWidgets.QLabel("🎤 麦克风模式")
        self.label_mode.setStyleSheet(
            f"font-size: 13px; font-weight: bold; color: {COLORS['green']}; "
            "background: transparent; padding: 2px 10px; "
            f"border: 1px solid {COLORS['green']}; border-radius: 8px;"
        )
        self.label_mode.setToolTip(
            "当前工作模式。\n"
            "🎤 麦克风模式: 实时采集环境音频\n"
            "📁 文件模式: 分析已加载的音频文件\n"
            "文件模式下双击此处可切回麦克风"
        )
        bar1.addWidget(self.label_mode)

        # 文件播放进度
        self.label_progress = QtWidgets.QLabel("")
        self.label_progress.setStyleSheet(f"color: {COLORS['text']}; font-size: 11px; background: transparent;")
        self.label_progress.setToolTip("文件播放进度")
        bar1.addWidget(self.label_progress)

        bar1.addStretch()

        self.label_peak = QtWidgets.QLabel("主频: -- Hz")
        self.label_peak.setStyleSheet(
            f"font-size: 16px; font-weight: bold; color: {COLORS['peak']}; background: transparent;"
        )
        self.label_peak.setToolTip(
            "当前识别到的主频率（Hz）\n"
            "算法: 在 20Hz~Nyquist 范围内搜索幅度最大的频率成分\n"
            "跳过直流分量(DC)和极低频(< 20Hz)"
        )
        bar1.addWidget(self.label_peak)

        self.label_beat = QtWidgets.QLabel("")
        self.label_beat.setStyleSheet(f"font-size: 15px; color: {COLORS['orange']}; background: transparent;")
        self.label_beat.setToolTip(
            "节拍检测状态\n"
            "检测原理: 截取 20-150Hz 低频段，计算频谱通量(当前帧 vs 历史均值)\n"
            "当低频能量突然超过历史均值的 1.5 倍时触发\n"
            "触发后峰值线短暂变金，150ms 冷却防抖"
        )
        bar1.addWidget(self.label_beat)

        layout.addLayout(bar1)

        # ── 控制栏 2: 窗函数 + 刻度 + 扩展 ──
        bar2 = QtWidgets.QHBoxLayout()

        lbl_win = QtWidgets.QLabel("窗函数:")
        lbl_win.setToolTip("FFT 前的时域加窗函数，用于抑制频谱泄漏")
        bar2.addWidget(lbl_win)
        self.combo_window = QtWidgets.QComboBox()
        self.combo_window.addItems(["汉明窗 (Hamming)", "矩形窗 (Rectangular)"])
        self.combo_window.currentIndexChanged.connect(self._on_window_changed)
        self.combo_window.setToolTip(
            "汉明窗: 旁瓣衰减 > 40dB，频率识别更精准 (推荐)\n"
            "矩形窗: 主瓣最窄，频率分辨率最高，但频谱泄漏严重"
        )
        bar2.addWidget(self.combo_window)

        lbl_scale = QtWidgets.QLabel("频率刻度:")
        lbl_scale.setToolTip("频域图横轴刻度模式")
        bar2.addWidget(lbl_scale)
        self.combo_scale = QtWidgets.QComboBox()
        self.combo_scale.addItems(["线性 (Linear)", "对数 (Logarithmic)"])
        self.combo_scale.currentIndexChanged.connect(self._on_scale_changed)
        self.combo_scale.setToolTip(
            "线性: 频率均匀分布，观察全频段\n"
            "对数: 低频段展宽，方便观察低音细节 (如 20-500Hz)"
        )
        bar2.addWidget(self.combo_scale)

        # ── FFT 分辨率选择 ──
        lbl_n = QtWidgets.QLabel("FFT点数(N):")
        lbl_n.setToolTip(
            "FFT 变换点数 N = 2^n，决定频率分辨率 Δf = fs/N\n"
            "n 越大 → 频率分辨率越高，但时间分辨率越低"
        )
        bar2.addWidget(lbl_n)
        self.combo_n = QtWidgets.QComboBox()
        self.combo_n.addItems([
            "n=9  (N=512,   Δf≈86Hz)",
            "n=10 (N=1024,  Δf≈43Hz)",
            "n=11 (N=2048,  Δf≈22Hz)",
            "n=12 (N=4096,  Δf≈11Hz) ← 默认",
            "n=13 (N=8192,  Δf≈5.4Hz)",
            "n=14 (N=16384, Δf≈2.7Hz)",
            "自定义 n",
        ])
        self.combo_n.setCurrentIndex(3)  # 默认 n=12, N=4096
        self.combo_n.currentIndexChanged.connect(self._on_n_changed)
        self.combo_n.setToolTip(
            "推荐选择:\n"
            "n=9~10 (512~1024): 语音分析，低延迟实时处理\n"
            "n=11~12 (2048~4096): 音乐分析，平衡分辨率与实时性 ← 推荐\n"
            "n=13 (8192): 精密乐器调音，低频细节丰富\n"
            "n=14 (16384): 高精度频谱研究，需要较长时间窗口\n\n"
            "选择「自定义 n」可手动输入 n 值 (N = 2^n)"
        )
        bar2.addWidget(self.combo_n)

        self.spin_n = QtWidgets.QSpinBox()
        self.spin_n.setRange(8, 16)
        self.spin_n.setValue(12)
        self.spin_n.setPrefix("n=")
        self.spin_n.setToolTip("手动输入 n，N = 2^n\n范围: 8~16 (256~65536)")
        self.spin_n.setVisible(False)
        self.spin_n.valueChanged.connect(self._on_spin_n_changed)
        bar2.addWidget(self.spin_n)

        self.label_df = QtWidgets.QLabel("Δf≈11Hz")
        self.label_df.setStyleSheet(f"color: {COLORS['accent2']}; font-size: 11px; background: transparent;")
        self.label_df.setToolTip("当前频率分辨率 Δf = fs/N")
        bar2.addWidget(self.label_df)

        self.chk_noise = QtWidgets.QCheckBox("环境降噪")
        self.chk_noise.clicked.connect(self._toggle_noise_reduction)
        self.chk_noise.setToolTip(
            "基于谱减法的实时降噪\n"
            "先采集环境噪声指纹(2秒)，然后在实时频谱中减去噪声\n"
            "需先启动监听，再点击「采集噪声指纹」"
        )
        bar2.addWidget(self.chk_noise)

        self.btn_capture_noise = QtWidgets.QPushButton("采集噪声指纹")
        self.btn_capture_noise.clicked.connect(self._capture_noise_profile)
        self.btn_capture_noise.setToolTip(
            "录制 2 秒环境音作为噪声基准\n"
            "录制期间请保持安静，不要发出声音\n"
            "采集后自动启用降噪"
        )
        bar2.addWidget(self.btn_capture_noise)

        self.chk_spectrogram = QtWidgets.QCheckBox("频谱瀑布图")
        self.chk_spectrogram.clicked.connect(self._toggle_spectrogram)
        self.chk_spectrogram.setToolTip(
            "显示时-频-幅三维热力图 (STFT Spectrogram)\n"
            "横轴: 时间(帧序号)  纵轴: 频率  颜色: 幅度能量\n"
            "inferno 色彩映射: 黄/橙=高能量, 紫/黑=低能量\n"
            "保留最近 150 帧历史"
        )
        bar2.addWidget(self.chk_spectrogram)

        bar2.addStretch()
        layout.addLayout(bar2)

        # ── 图表区域 (可伸缩) ──
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        self.plot_time = pg.PlotWidget(title="时域波形 (Time Domain)")
        self.plot_time.setLabel("left", "振幅")
        self.plot_time.setLabel("bottom", "时间 (s)")
        self.plot_time.setYRange(-1.1, 1.1)
        self.plot_time.setToolTip(
            "音频时域波形\n"
            "横轴: 时间(秒)  纵轴: 振幅(-1~1)\n"
            "麦克风模式: 实时滚动显示最新音频帧\n"
            "文件模式: 随播放指针推进"
        )

        self.plot_freq = pg.PlotWidget(title="频域频谱 (Frequency Domain)")
        self.plot_freq.setLabel("left", "幅度")
        self.plot_freq.setLabel("bottom", "频率 (Hz)")
        self.plot_freq.setToolTip(
            "频域幅度谱\n"
            "横轴: 频率(Hz)  纵轴: 归一化幅度\n"
            "红色虚线标注当前主频峰值\n"
            "Δf = fs/N ≈ 10.77 Hz (4096点@44100Hz)\n"
            "可用频率刻度切换线性/对数显示"
        )

        self.plot_spec = pg.PlotWidget(title="频谱瀑布图 (Spectrogram)")
        self.plot_spec.setLabel("left", "频率 (Hz)")
        self.plot_spec.setLabel("bottom", "帧序号 (时间)")
        self.plot_spec.setVisible(False)
        self.plot_spec.setToolTip(
            "时-频-幅三维热力图\n"
            "横轴: 帧序号(时间流向)  纵轴: 频率(Hz)\n"
            "颜色: 暖色=高能量, 冷色=低能量\n"
            "每帧向下滚动，形成瀑布效果"
        )

        splitter.addWidget(self.plot_time)
        splitter.addWidget(self.plot_freq)
        splitter.addWidget(self.plot_spec)
        splitter.setSizes([250, 350, 150])
        layout.addWidget(splitter)

    def _init_ui(self):
        """构建按实验思维组织的主界面。"""
        self.setStyleSheet(STYLESHEET)
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 10)
        root.setSpacing(10)

        header = QtWidgets.QHBoxLayout()
        header.setSpacing(10)
        mark = QtWidgets.QLabel("FFT")
        mark.setFixedSize(48, 48)
        mark.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        mark.setStyleSheet(
            f"background:{COLORS['accent']};color:#07100f;border-radius:5px;"
            "font-size:17px;font-weight:900;"
        )
        header.addWidget(mark)
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(0)
        title = QtWidgets.QLabel("频谱实验台")
        title.setStyleSheet("font-size:22px;font-weight:800;")
        subtitle = QtWidgets.QLabel("从时域现象到频域证据 · 自定义 Radix-2 FFT")
        subtitle.setStyleSheet(f"font-size:12px;color:{COLORS['muted']};")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()

        self.label_mode = QtWidgets.QLabel("麦克风 · 待机")
        self.label_mode.setStyleSheet(
            f"color:{COLORS['green']};background:{COLORS['panel_bg']};"
            f"border:1px solid {COLORS['green']};border-radius:5px;padding:7px 12px;font-weight:700;"
        )
        self.label_mode.setToolTip("双击文件模式标签可切回麦克风模式")
        header.addWidget(self.label_mode)
        self.btn_mic_mode = QtWidgets.QPushButton("切回麦克风")
        self.btn_mic_mode.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_ComputerIcon))
        self.btn_mic_mode.setEnabled(False)
        self.btn_mic_mode.setToolTip("退出文件分析模式，回到实时麦克风采集")
        self.btn_mic_mode.clicked.connect(self._switch_to_mic_mode)
        header.addWidget(self.btn_mic_mode)
        self.btn_open_file = QtWidgets.QPushButton("打开音频")
        self.btn_open_file.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogOpenButton))
        self.btn_open_file.clicked.connect(self._open_audio_file)
        header.addWidget(self.btn_open_file)
        self.btn_play = QtWidgets.QPushButton("开始实验")
        self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_play.setStyleSheet(
            f"QPushButton{{background:{COLORS['accent']};color:#07100f;border:0;font-weight:800;min-width:100px;}}"
            f"QPushButton:hover{{background:#70eadf;}}QPushButton:checked{{background:{COLORS['accent3']};}}"
        )
        header.addWidget(self.btn_play)
        root.addLayout(header)

        body = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        body.setChildrenCollapsible(False)
        sidebar_scroll = QtWidgets.QScrollArea()
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        sidebar_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sidebar_scroll.setFixedWidth(310)
        sidebar = QtWidgets.QWidget()
        side = QtWidgets.QVBoxLayout(sidebar)
        side.setContentsMargins(0, 0, 8, 0)
        side.setSpacing(8)

        question_box = QtWidgets.QGroupBox("01  定义观察任务")
        question_layout = QtWidgets.QVBoxLayout(question_box)
        self.combo_experiment = QtWidgets.QComboBox()
        self.combo_experiment.addItems([
            "识别信号中的主频",
            "比较窗函数与频谱泄漏",
            "比较 FFT 点数与分辨率",
            "观察节拍与低频能量",
        ])
        self.combo_experiment.currentIndexChanged.connect(self._on_experiment_changed)
        self.label_question = QtWidgets.QLabel("观察红色峰值线，判断最强周期成分。")
        self.label_question.setWordWrap(True)
        self.label_question.setStyleSheet(f"color:{COLORS['muted']};font-size:12px;padding-top:4px;")
        question_layout.addWidget(self.combo_experiment)
        question_layout.addWidget(self.label_question)
        side.addWidget(question_box)

        source_box = QtWidgets.QGroupBox("02  选择信号源")
        source_layout = QtWidgets.QVBoxLayout(source_box)
        demo_row = QtWidgets.QHBoxLayout()
        for text, filename in [
            ("和弦", "piano_chords.wav"),
            ("人声", "vocal_like.wav"),
            ("节奏", "rhythm_beat.wav"),
        ]:
            button = QtWidgets.QPushButton(text)
            button.setToolTip(f"载入内置实验样本：{filename}")
            button.clicked.connect(lambda checked=False, f=filename: self._load_demo(f))
            demo_row.addWidget(button)
        source_layout.addLayout(demo_row)
        suite_button = QtWidgets.QPushButton("载入 30 秒综合实验样本")
        suite_button.clicked.connect(lambda: self._load_demo("experiment_suite.wav"))
        source_layout.addWidget(suite_button)
        self.chk_audio_out = QtWidgets.QCheckBox("文件分析时同步外放")
        self.chk_audio_out.setChecked(True)
        self.chk_audio_out.clicked.connect(self._toggle_audio_out)
        source_layout.addWidget(self.chk_audio_out)
        side.addWidget(source_box)

        parameter_box = QtWidgets.QGroupBox("03  设置实验变量")
        parameter_layout = QtWidgets.QFormLayout(parameter_box)
        parameter_layout.setSpacing(8)
        self.combo_window = QtWidgets.QComboBox()
        self.combo_window.addItems(["汉明窗 (Hamming)", "矩形窗 (Rectangular)"])
        self.combo_window.currentIndexChanged.connect(self._on_window_changed)
        parameter_layout.addRow("窗函数", self.combo_window)
        self.combo_scale = QtWidgets.QComboBox()
        self.combo_scale.addItems(["线性 (Linear)", "对数 (Logarithmic)"])
        self.combo_scale.currentIndexChanged.connect(self._on_scale_changed)
        parameter_layout.addRow("频率刻度", self.combo_scale)
        self.combo_n = QtWidgets.QComboBox()
        self.combo_n.addItems([
            "512 · 86.1 Hz", "1024 · 43.1 Hz", "2048 · 21.5 Hz",
            "4096 · 10.8 Hz", "8192 · 5.4 Hz", "16384 · 2.7 Hz", "自定义 n",
        ])
        self.combo_n.setCurrentIndex(3)
        self.combo_n.currentIndexChanged.connect(self._on_n_changed)
        parameter_layout.addRow("FFT 点数 · Δf", self.combo_n)
        self.spin_n = QtWidgets.QSpinBox()
        self.spin_n.setRange(8, 16)
        self.spin_n.setValue(12)
        self.spin_n.setPrefix("n=")
        self.spin_n.setVisible(False)
        self.spin_n.valueChanged.connect(self._on_spin_n_changed)
        parameter_layout.addRow("", self.spin_n)
        self.label_df = QtWidgets.QLabel("Δf≈10.8Hz")
        self.label_df.setStyleSheet(f"color:{COLORS['accent2']};font-weight:700;")
        parameter_layout.addRow("当前分辨率", self.label_df)
        self.chk_noise = QtWidgets.QCheckBox("启用环境降噪")
        self.chk_noise.clicked.connect(self._toggle_noise_reduction)
        parameter_layout.addRow(self.chk_noise)
        self.btn_capture_noise = QtWidgets.QPushButton("采集 2 秒噪声基线")
        self.btn_capture_noise.clicked.connect(self._capture_noise_profile)
        parameter_layout.addRow(self.btn_capture_noise)
        side.addWidget(parameter_box)

        view_box = QtWidgets.QGroupBox("04  选择证据视图")
        view_layout = QtWidgets.QVBoxLayout(view_box)
        self.chk_spectrogram = QtWidgets.QCheckBox("显示时频瀑布图")
        self.chk_spectrogram.clicked.connect(self._toggle_spectrogram)
        view_layout.addWidget(self.chk_spectrogram)
        self.btn_snapshot = QtWidgets.QPushButton("导出实验快照")
        self.btn_snapshot.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_DialogSaveButton))
        self.btn_snapshot.clicked.connect(self._export_snapshot)
        view_layout.addWidget(self.btn_snapshot)
        side.addWidget(view_box)
        side.addStretch()
        sidebar_scroll.setWidget(sidebar)
        body.addWidget(sidebar_scroll)

        workspace = QtWidgets.QWidget()
        work = QtWidgets.QVBoxLayout(workspace)
        work.setContentsMargins(8, 0, 0, 0)
        work.setSpacing(8)
        metrics = QtWidgets.QHBoxLayout()
        metrics.setSpacing(8)
        self.label_peak = self._metric_card(metrics, "主频", "-- Hz", COLORS["red"])
        self.label_rms = self._metric_card(metrics, "RMS 强度", "--", COLORS["accent"])
        self.label_centroid = self._metric_card(metrics, "谱质心", "-- Hz", COLORS["accent2"])
        self.label_band = self._metric_card(metrics, "优势频段", "--", COLORS["green"])
        self.label_beat = self._metric_card(metrics, "节拍状态", "等待信号", COLORS["orange"])
        work.addLayout(metrics)

        plot_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        plot_splitter.setChildrenCollapsible(False)
        self.plot_time = pg.PlotWidget(title="A · 时域观察 / 波形随时间变化")
        self.plot_time.setLabel("left", "振幅")
        self.plot_time.setLabel("bottom", "时间 (s)")
        self.plot_time.setYRange(-1.1, 1.1)
        self.plot_freq = pg.PlotWidget(title="B · 频域证据 / 主频与谐波结构")
        self.plot_freq.setLabel("left", "幅度")
        self.plot_freq.setLabel("bottom", "频率 (Hz)")
        self.plot_spec = pg.PlotWidget(title="C · 时频演化 / 最近 150 帧")
        self.plot_spec.setLabel("left", "频率 (Hz)")
        self.plot_spec.setLabel("bottom", "历史帧")
        self.plot_spec.setVisible(False)
        for plot in (self.plot_time, self.plot_freq, self.plot_spec):
            plot.showGrid(x=True, y=True, alpha=0.12)
            plot_splitter.addWidget(plot)
        plot_splitter.setSizes([260, 390, 180])
        work.addWidget(plot_splitter)

        footer = QtWidgets.QHBoxLayout()
        self.label_progress = QtWidgets.QLabel("实验待机 · 可打开音频或选择内置样本")
        self.label_progress.setStyleSheet(f"color:{COLORS['muted']};font-size:12px;")
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(180)
        footer.addWidget(self.label_progress)
        footer.addStretch()
        footer.addWidget(self.progress_bar)
        work.addLayout(footer)
        body.addWidget(workspace)
        body.setStretchFactor(1, 1)
        root.addWidget(body)

    def _metric_card(self, layout, caption, value, color):
        card = QtWidgets.QFrame()
        card.setStyleSheet(
            f"QFrame{{background:{COLORS['panel_bg']};border:1px solid {COLORS['border']};border-radius:6px;}}"
            "QLabel{border:0;background:transparent;}"
        )
        box = QtWidgets.QVBoxLayout(card)
        box.setContentsMargins(12, 8, 12, 8)
        box.setSpacing(1)
        cap = QtWidgets.QLabel(caption.upper())
        cap.setStyleSheet(f"color:{COLORS['muted']};font-size:10px;font-weight:700;")
        val = QtWidgets.QLabel(value)
        val.setStyleSheet(f"color:{color};font-size:17px;font-weight:800;")
        box.addWidget(cap)
        box.addWidget(val)
        layout.addWidget(card, 1)
        return val

    # ════════════════ 图表曲线 ════════════════════════════════
    def _init_plots(self):
        self._curve_time = self.plot_time.plot(
            pen=pg.mkPen(color=COLORS["waveform"], width=1.2)
        )
        self._curve_freq = self.plot_freq.plot(
            pen=pg.mkPen(color=COLORS["spectrum"], width=1.5)
        )
        self._fill_freq = self.plot_freq.plot(
            pen=None,
            fillBrush=pg.mkBrush(COLORS["spectrum"] + "40"),
            fillLevel=0,
        )
        self._peak_line = pg.InfiniteLine(
            pos=0, angle=90,
            pen=pg.mkPen(color=COLORS["peak"], width=1.5,
                         style=QtCore.Qt.PenStyle.DashLine)
        )
        self.plot_freq.addItem(self._peak_line)

        self._img_spec = pg.ImageItem()
        self.plot_spec.addItem(self._img_spec)
        cmap = pg.colormap.get("inferno")
        self._img_spec.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        self._img_spec.setLevels([0, 0.1])

    # ════════════════ 定时器 ══════════════════════════════════
    def _init_timer(self):
        self._timer = QtCore.QTimer()
        self._timer.timeout.connect(self._update)
        self._timer.start(self.update_interval)

    # ════════════════ 拖放 ════════════════════════════════════
    def dragEnterEvent(self, a0):
        if a0.mimeData().hasUrls():
            a0.acceptProposedAction()

    def dropEvent(self, a0):
        urls = a0.mimeData().urls()
        if urls:
            self._load_file(urls[0].toLocalFile())

    # ════════════════ 文件加载 ════════════════════════════════
    def _open_audio_file(self):
        filepath, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择音频文件", "",
            "音频文件 (*.wav *.flac *.ogg *.mp3);;所有文件 (*.*)"
        )
        if filepath:
            self._load_file(filepath)

    def _load_demo(self, filename: str):
        demo_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "demo_music", filename)
        self._load_file(demo_path, show_message=False)
        if self._file_loader is not None:
            self.label_progress.setText(f"已载入内置样本 · {filename} · 点击“开始实验”")

    def _load_file(self, filepath: str, show_message: bool = True):
        try:
            if self._playing:
                self.audio_processor.stop()
                self._playing = False
                self.btn_play.setChecked(False)
                self.btn_play.setText("开始实验")
                self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
                self._stop_audio_output()

            self._file_loader = AudioFileLoader.load(filepath)
            self._file_mode = True

            self.btn_play.setText("开始实验")
            self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
            self.btn_play.setEnabled(True)
            self.btn_mic_mode.setEnabled(True)
            self.label_mode.setText(f"文件 · {self._file_loader.filename}")
            self.label_mode.setStyleSheet(
                f"color:{COLORS['accent2']};background:{COLORS['panel_bg']};"
                f"border:1px solid {COLORS['accent2']};border-radius:5px;padding:7px 12px;font-weight:700;"
            )

            self.label_progress.setText(
                f"已载入 · {self._file_loader.filename} · "
                f"{self._file_loader.fs} Hz · {self._file_loader.duration:.1f} s"
            )
            self.progress_bar.setValue(0)
            if show_message:
                QtWidgets.QMessageBox.information(
                    self, "加载成功",
                    f"文件: {self._file_loader.filename}\n"
                    f"采样率: {self._file_loader.fs} Hz\n"
                    f"时长: {self._file_loader.duration:.1f} 秒\n"
                    f"采样点: {len(self._file_loader.data):,}\n\n"
                    "点击“开始实验”观察时域、频域与实时指标。"
                )
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "⚠ 加载失败",
                                          f"无法读取音频文件:\n{str(e)}\n\n"
                                          "支持格式: WAV / FLAC / OGG / MP3\n"
                                          "MP3 需要安装 ffmpeg: https://ffmpeg.org/download.html")

    def _switch_to_mic_mode(self):
        self._file_mode = False
        self._file_loader = None
        if self._playing:
            self._playing = False
            self.btn_play.setChecked(False)
            self._stop_audio_output()
        self.btn_play.setText("开始实验")
        self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
        self.btn_open_file.setEnabled(True)
        self.btn_mic_mode.setEnabled(False)
        self.label_mode.setText("麦克风 · 待机")
        self.label_mode.setStyleSheet(
            f"color:{COLORS['green']};background:{COLORS['panel_bg']};"
            f"border:1px solid {COLORS['green']};border-radius:5px;padding:7px 12px;font-weight:700;"
        )
        self.label_progress.setText("已切换至麦克风 · 点击“开始实验”")
        self.progress_bar.setValue(0)
        self.spectrogram_history = None

    # ════════════════ 槽函数 ══════════════════════════════════
    def _toggle_play(self):
        if self.btn_play.isChecked():
            if self._file_mode:
                self._playing = True
                self._file_loader.playhead = 0
                self.btn_play.setText("停止实验")
                self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause))
                self.btn_open_file.setEnabled(False)
                if self._audio_output_enabled:
                    self._start_audio_output()
            else:
                try:
                    self.audio_processor.start()
                    self._playing = True
                    self.btn_play.setText("停止实验")
                    self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPause))
                    self.btn_open_file.setEnabled(False)
                except Exception as e:
                    QtWidgets.QMessageBox.warning(self, "⚠ 启动失败", str(e))
                    self.btn_play.setChecked(False)
        else:
            if self._file_mode:
                self._playing = False
                self.btn_play.setText("开始实验")
                self._stop_audio_output()
            else:
                self.audio_processor.stop()
                self._playing = False
                self.btn_play.setText("开始实验")
            self.btn_play.setIcon(self.style().standardIcon(QtWidgets.QStyle.StandardPixmap.SP_MediaPlay))
            self.btn_open_file.setEnabled(True)

    def _start_audio_output(self):
        """文件模式：通过 OutputStream 同步外放。"""
        if self._file_loader is None:
            return
        try:
            self._stop_audio_output()
            self._out_pos = 0
            loader = self._file_loader

            def _out_callback(outdata, frames, time_info, status):
                if status:
                    print(f"[AudioOut] {status}")
                if loader is None or not self._playing:
                    outdata.fill(0)
                    return
                data = loader.data
                L = len(data)
                if L == 0:
                    outdata.fill(0)
                    return
                start = self._out_pos % L
                end = start + frames
                if end <= L:
                    outdata[:, 0] = data[start:end]
                else:
                    n1 = L - start
                    outdata[:n1, 0] = data[start:]
                    outdata[n1:, 0] = data[:frames - n1]
                self._out_pos = (self._out_pos + frames) % L

            self._out_stream = sd.OutputStream(
                samplerate=loader.fs, channels=1,
                callback=_out_callback, dtype=np.float32,
            )
            self._out_stream.start()
        except Exception as e:
            print(f"[AudioOut] 外放失败: {e}")

    def _stop_audio_output(self):
        if self._out_stream is not None:
            try:
                self._out_stream.stop()
                self._out_stream.close()
            except Exception:
                pass
            self._out_stream = None

    def _toggle_audio_out(self):
        self._audio_output_enabled = self.chk_audio_out.isChecked()
        if not self._audio_output_enabled:
            self._stop_audio_output()

    def _list_devices(self):
        return sd.query_hostapis()

    def _on_experiment_changed(self, idx):
        prompts = [
            "观察红色峰值线，判断最强周期成分；再检查其整数倍位置是否存在谐波。",
            "在同一帧信号上切换汉明窗与矩形窗，比较主瓣宽度和旁瓣泄漏。",
            "逐级提高 FFT 点数，观察 Δf 变小后相邻频率是否更容易分离。",
            "载入节奏样本并开启瀑布图，观察低频能量突增与节拍触发的对应关系。",
        ]
        self.label_question.setText(prompts[idx])
        if idx == 3:
            self.chk_spectrogram.setChecked(True)
            self._toggle_spectrogram()

    def _export_snapshot(self, checked=False):
        """导出当前界面截图和同名 JSON 实验摘要。"""
        root = os.path.dirname(os.path.dirname(__file__))
        export_dir = os.path.join(root, "exports")
        os.makedirs(export_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = os.path.join(export_dir, f"fft-experiment-{stamp}")
        image_path = base + ".png"
        data_path = base + ".json"
        self.grab().save(image_path)
        summary = {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "experiment": self.combo_experiment.currentText(),
            "source": self._file_loader.filename if self._file_loader else "microphone",
            "sample_rate_hz": self._file_loader.fs if self._file_loader else self.fs,
            "fft_points": self.window_size,
            "frequency_resolution_hz": round(
                (self._file_loader.fs if self._file_loader else self.fs) / self.window_size, 4
            ),
            "window": self.combo_window.currentText(),
            **self._last_metrics,
        }
        with open(data_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        self.label_progress.setText(f"实验快照已导出 · {os.path.basename(image_path)}")
        return image_path, data_path

    def _on_window_changed(self, idx):
        self.audio_processor.window_type = "hamming" if idx == 0 else "rectangular"

    def _on_n_changed(self, idx):
        if idx < 6:  # 预设值: N = 2^(idx+9)
            n = idx + 9
            self.window_size = 1 << n
            self.spin_n.setVisible(False)
            self.spin_n.setValue(n)
        else:  # 自定义
            self.spin_n.setVisible(True)
            self.window_size = 1 << self.spin_n.value()
        self._update_df_label()

    def _on_spin_n_changed(self, n):
        self.window_size = 1 << n
        self._update_df_label()

    def _update_df_label(self):
        current_fs = self._file_loader.fs if self._file_loader is not None else self.fs
        df = current_fs / self.window_size
        self.label_df.setText(f"Δf≈{df:.1f}Hz")

    def _on_scale_changed(self, idx):
        self.plot_freq.setLogMode(x=(idx == 1), y=False)

    def _toggle_noise_reduction(self):
        self._noise_reduction_enabled = self.chk_noise.isChecked()
        if self._noise_reduction_enabled and self._noise_profile is None:
            self.label_progress.setText("环境降噪已开启 · 建议先采集 2 秒噪声基线")

    def _capture_noise_profile(self):
        if self._file_mode:
            QtWidgets.QMessageBox.information(self, "提示", "环境噪声基线需要在麦克风模式下采集。请先切回麦克风。")
            return
        if not self._playing:
            QtWidgets.QMessageBox.information(self, "提示", "请先启动音频监听再采集噪声指纹。")
            return
        QtWidgets.QMessageBox.information(
            self, "采集噪声指纹",
            "即将录制 2 秒环境音作为噪声指纹。\n录制期间请保持安静，不要发出声音。"
        )
        frames_needed = int(self.fs * 2 / self.audio_processor.blocksize)
        collected = []
        win = self.audio_processor.get_window(self.window_size)
        for _ in range(frames_needed):
            self.audio_processor.drain_queue()
            raw = self.audio_processor.buffer.read_latest(self.window_size)
            windowed = raw * win
            X = custom_fft(windowed.tolist())
            collected.append(np.array(amplitude_spectrum(X)))
            QtCore.QThread.msleep(20)
        if collected:
            self._noise_profile = np.mean(collected, axis=0)
            self.chk_noise.setChecked(True)
            self._noise_reduction_enabled = True
            QtWidgets.QMessageBox.information(self, "✓", "噪声指纹采集完成！降噪已启用。")

    def _apply_noise_reduction(self, amp: np.ndarray) -> np.ndarray:
        """Apply conservative spectral subtraction without erasing the display."""
        if not self._noise_reduction_enabled or self._noise_profile is None:
            return amp
        cleaned = amp.copy()
        min_len = min(len(cleaned), len(self._noise_profile))
        if min_len == 0:
            return cleaned
        original = cleaned[:min_len]
        profile = self._noise_profile[:min_len]
        reduced = original - profile * self._noise_subtract_ratio
        display_floor = original * self._noise_display_floor_ratio
        cleaned[:min_len] = np.maximum(np.maximum(reduced, display_floor), 1e-10)
        return cleaned

    def _toggle_spectrogram(self):
        self._spectrogram_enabled = self.chk_spectrogram.isChecked()
        self.plot_spec.setVisible(self._spectrogram_enabled)

    # ════════════════ 主更新循环 ══════════════════════════════
    def _update(self):
        if not self._playing:
            return

        if self._file_mode and self._file_loader is not None:
            loader = self._file_loader
            win = self.audio_processor.get_window(self.window_size)
            raw, windowed = loader.get_windowed_frame(
                loader.playhead, self.window_size, win
            )
            loader.advance(self.window_size // 2)
            effective_fs = loader.fs
            # 更新进度
            pct = loader.progress_ratio() * 100
            self.label_progress.setText(
                f"分析中 · {loader.filename} · {pct:.0f}% · N={self.window_size}"
            )
            self.progress_bar.setValue(int(pct))
        else:
            self.audio_processor.drain_queue()
            raw, windowed = self.audio_processor.get_windowed_frame(self.window_size)
            effective_fs = self.fs
            self.label_progress.setText(f"实时采集中 · 麦克风 · N={self.window_size}")
            self.progress_bar.setValue(0)

        # ── 时域波形 ──
        t = np.arange(self.window_size) / effective_fs
        self._curve_time.setData(t, raw)

        # ── 自定义 FFT ──
        X = custom_fft(windowed.tolist())
        amp = np.array(amplitude_spectrum(X))
        freqs = np.array(fft_freq(len(X), effective_fs))

        # ── 降噪 ──
        amp = self._apply_noise_reduction(amp)

        # ── 频域曲线 ──
        self._curve_freq.setData(freqs, amp)
        self._fill_freq.setData(freqs, amp)

        # ── 主频识别 ──
        dc_idx = max(1, int(20 * self.window_size / effective_fs))
        nyq_idx = len(amp) - 1
        if dc_idx < nyq_idx:
            peak_idx = int(np.argmax(amp[dc_idx:nyq_idx])) + dc_idx
            self._peak_line.setPos(freqs[peak_idx])
            peak_hz = float(freqs[peak_idx])
            self.label_peak.setText(f"{peak_hz:.1f} Hz")

            rms = float(np.sqrt(np.mean(np.square(raw))))
            spectral_sum = float(np.sum(amp))
            centroid = float(np.sum(freqs * amp) / spectral_sum) if spectral_sum > 1e-12 else 0.0
            bands = {
                "低频 20–250 Hz": float(np.sum(amp[(freqs >= 20) & (freqs < 250)])),
                "中频 250–2k Hz": float(np.sum(amp[(freqs >= 250) & (freqs < 2000)])),
                "高频 2k–20k Hz": float(np.sum(amp[(freqs >= 2000) & (freqs <= 20000)])),
            }
            dominant_band = max(bands, key=bands.get)
            self.label_rms.setText(f"{rms:.4f}")
            self.label_centroid.setText(f"{centroid:.0f} Hz")
            self.label_band.setText(dominant_band.split(" ")[0] + "频")
            self._last_metrics.update({
                "peak_hz": round(peak_hz, 3),
                "rms": round(rms, 6),
                "centroid_hz": round(centroid, 3),
                "dominant_band": dominant_band,
            })

        # ── 节拍检测 ──
        now = QtCore.QTime.currentTime().msecsSinceStartOfDay()
        if (now - self._last_beat_time) > self._beat_cooldown:
            if self.beat_detector.detect(amp, len(X)):
                self._last_beat_time = now
                self.label_beat.setText("检测到节拍")
                self._peak_line.setPen(pg.mkPen(color=COLORS["orange"], width=3))
                QtCore.QTimer.singleShot(200, lambda: self._peak_line.setPen(
                    pg.mkPen(color=COLORS["peak"], width=1.5,
                             style=QtCore.Qt.PenStyle.DashLine)
                ))
        else:
            if (now - self._last_beat_time) > 400:
                self.label_beat.setText("持续观察")

        # ── 频谱瀑布图 ──
        if self._spectrogram_enabled:
            if self.spectrogram_history is None:
                self.spectrogram_history = np.zeros((self.spec_rows, len(amp)), dtype=np.float32)
            self.spectrogram_history[1:] = self.spectrogram_history[:-1]
            self.spectrogram_history[0] = amp
            self._img_spec.setImage(self.spectrogram_history.T, autoLevels=False)
            self._img_spec.setRect(QtCore.QRectF(0, 0, self.spec_rows, freqs[-1]))

    # ════════════════ 模式切换 ══════════════════════════════════
    def mouseDoubleClickEvent(self, a0):
        label_pos = self.label_mode.mapFromGlobal(a0.globalPosition().toPoint())
        if self.label_mode.rect().contains(label_pos) and self._file_mode:
            self._switch_to_mic_mode()

    # ════════════════ 关闭 ════════════════════════════════════
    def closeEvent(self, a0):
        if self._playing:
            self.audio_processor.stop()
            self._stop_audio_output()
        a0.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    window = SpectrumAnalyzer()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
