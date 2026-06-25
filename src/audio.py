"""
音频流处理模块 —— 线程安全的环形缓冲区 + 分帧加窗 + 音频文件加载
"""
import threading
import queue
import os
import numpy as np
from typing import Optional, Tuple
import sounddevice as sd
import soundfile as sf

# MP3 支持：需要 pydub + ffmpeg
try:
    from pydub import AudioSegment
    _HAS_PYDUB = True
except ImportError:
    _HAS_PYDUB = False


class RingBuffer:
    """线程安全的环形缓冲区，用于存储音频采样数据。"""

    def __init__(self, capacity: int = 8192):
        self._capacity = capacity
        self._buffer = np.zeros(capacity, dtype=np.float32)
        self._write_pos = 0
        self._lock = threading.Lock()

    def write(self, data: np.ndarray):
        """写入数据到缓冲区。"""
        n = len(data)
        with self._lock:
            for i in range(n):
                self._buffer[self._write_pos] = data[i]
                self._write_pos = (self._write_pos + 1) % self._capacity

    def read_latest(self, n: int) -> np.ndarray:
        """读取最新的 n 个采样点（按时间顺序排列）。"""
        with self._lock:
            if self._write_pos >= n:
                return self._buffer[self._write_pos - n:self._write_pos].copy()
            else:
                return np.concatenate([
                    self._buffer[self._write_pos - n:],
                    self._buffer[:self._write_pos]
                ]).copy()


class AudioProcessor:
    """
    音频信号处理器 —— 管理音频流采集、分帧、加窗。

    参数
    ----
    fs : int, 采样率 (Hz)，默认 44100
    blocksize : int, 每帧数据块大小，默认 1024
    """

    def __init__(self, fs: int = 44100, blocksize: int = 1024):
        self.fs = fs
        self.blocksize = blocksize
        self.buffer = RingBuffer(capacity=8192)
        self._queue: queue.Queue = queue.Queue()
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._window_type = "hamming"  # "hamming" | "rectangular"

    @property
    def window_type(self):
        return self._window_type

    @window_type.setter
    def window_type(self, value: str):
        if value not in ("hamming", "rectangular"):
            raise ValueError("窗函数类型必须为 'hamming' 或 'rectangular'")
        self._window_type = value

    def _audio_callback(self, indata, frames, time_info, status):
        """音频输入回调 —— 仅将数据压入队列，不做任何计算。"""
        if status:
            print(f"[Audio] 警告: {status}")
        self._queue.put(indata[:, 0].copy())

    def start(self):
        """启动音频流采集。"""
        if self._running:
            return
        self._running = True
        self._stream = sd.InputStream(
            samplerate=self.fs,
            channels=1,
            blocksize=self.blocksize,
            callback=self._audio_callback,
            dtype=np.float32,
        )
        self._stream.start()
        print(f"[Audio] 音频流启动: fs={self.fs}Hz, blocksize={self.blocksize}")

    def stop(self):
        """停止音频流采集。"""
        self._running = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        print("[Audio] 音频流已停止")

    def drain_queue(self):
        """将队列中的音频数据写入环形缓冲区。"""
        count = 0
        while not self._queue.empty():
            try:
                data = self._queue.get_nowait()
                self.buffer.write(data)
                count += 1
            except queue.Empty:
                break

    def get_window(self, n: int, window_type: Optional[str] = None) -> np.ndarray:
        """
        生成窗函数。

        参数
        ----
        n : 窗长度
        window_type : "hamming" | "rectangular"，默认使用实例设置
        """
        wtype = window_type or self._window_type
        if wtype == "hamming":
            # 汉明窗: w[k] = 0.54 - 0.46 * cos(2*pi*k / (n-1))
            return 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
        else:
            return np.ones(n, dtype=np.float32)

    def get_windowed_frame(self, window_size: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
        """
        从缓冲区提取最新的 window_size 个采样点，并施加窗函数。

        返回
        ----
        (raw, windowed) : 原始帧与加窗后帧
        """
        raw = self.buffer.read_latest(window_size)
        win = self.get_window(window_size)
        windowed = raw * win
        return raw, windowed


class AudioFileLoader:
    """
    音频文件加载器 —— 支持 WAV/FLAC/OGG 等格式。

    用法::

        loader = AudioFileLoader.load("path/to/file.wav")
        print(loader)  # 显示文件信息
        chunk = loader.get_frame(start=0, n=4096)  # 获取采样点
    """

    def __init__(self, data: np.ndarray, fs: int, filepath: str = ""):
        self.data = data.astype(np.float32)
        # 若为多声道，取第一声道
        if self.data.ndim > 1:
            self.data = self.data[:, 0]
        # 归一化到 [-1, 1]
        peak = np.max(np.abs(self.data))
        if peak > 1.0:
            self.data = self.data / peak
        self.fs = fs
        self.filepath = filepath
        self.filename = os.path.basename(filepath) if filepath else ""
        self.duration = len(self.data) / fs
        self._playhead = 0

    @classmethod
    def load(cls, filepath: str) -> "AudioFileLoader":
        """从文件路径加载音频。支持 WAV/FLAC/OGG/MP3 等格式。"""
        ext = os.path.splitext(filepath)[1].lower()
        # MP3 / M4A / AAC 等格式走 pydub (需要 ffmpeg)
        if ext in (".mp3", ".m4a", ".aac", ".wma") and _HAS_PYDUB:
            seg = AudioSegment.from_file(filepath)
            data = np.array(seg.get_array_of_samples(), dtype=np.float32)
            if seg.channels > 1:
                data = data.reshape((-1, seg.channels))
            fs = seg.frame_rate
        else:
            data, fs = sf.read(filepath)
        return cls(data, int(fs), filepath)

    def get_frame(self, start: int, n: int) -> np.ndarray:
        """
        从指定采样点位置获取 n 个采样点。
        若超出文件末尾，补零。
        """
        if start >= len(self.data):
            return np.zeros(n, dtype=np.float32)
        end = start + n
        if end > len(self.data):
            chunk = np.zeros(n, dtype=np.float32)
            chunk[:len(self.data) - start] = self.data[start:]
            return chunk
        return self.data[start:end].copy()

    def get_windowed_frame(self, start: int, n: int,
                           window: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """获取加窗帧，返回 (raw, windowed)。"""
        raw = self.get_frame(start, n)
        return raw, raw * window

    @property
    def playhead(self) -> int:
        return self._playhead

    @playhead.setter
    def playhead(self, pos: int):
        self._playhead = max(0, min(pos, len(self.data) - 1))

    def advance(self, step: int) -> int:
        """推进播放指针，返回新的指针位置。到达末尾时循环。"""
        self._playhead += step
        if self._playhead >= len(self.data):
            self._playhead = 0  # 循环播放
        return self._playhead

    def progress_ratio(self) -> float:
        """返回当前播放进度 (0.0 ~ 1.0)。"""
        if len(self.data) == 0:
            return 0.0
        return self._playhead / len(self.data)

    def __repr__(self) -> str:
        return (f"AudioFileLoader(file={self.filename!r}, "
                f"fs={self.fs}Hz, duration={self.duration:.1f}s, "
                f"samples={len(self.data)})")
