"""
集成测试 —— 验证 FFT + Audio 的完整数据链路（无需 GUI）
"""
import sys
sys.path.insert(0, "d:/Desktop/控院大二/大作业/信号/src")

import numpy as np
from fft import custom_fft, fft_freq, amplitude_spectrum, next_pow2
from audio import RingBuffer, AudioProcessor


def test_full_pipeline():
    """模拟完整数据流: 生成合成音频 → 分帧加窗 → FFT → 幅度谱 → 主频检测"""
    fs = 44100
    duration = 1.0
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)

    # 合成信号: A4 (440Hz) + C5 (523Hz) + 少量噪声
    signal = (
        0.6 * np.sin(2 * np.pi * 440 * t) +
        0.4 * np.sin(2 * np.pi * 523 * t) +
        0.02 * np.random.randn(len(t))
    ).astype(np.float32)

    # 模拟分帧写入环形缓冲区
    block_size = 1024
    buf = RingBuffer(capacity=8192)
    proc = AudioProcessor(fs=fs)

    # 写入几帧
    for i in range(0, len(signal) - block_size, block_size):
        buf.write(signal[i:i + block_size])

    # 拉取最新窗口并加窗
    raw = buf.read_latest(4096)
    win = proc.get_window(4096, "hamming")
    windowed = raw * win

    # 自定义 FFT
    X = custom_fft(windowed.tolist())
    amp = np.array(amplitude_spectrum(X))
    freqs = np.array(fft_freq(len(X), fs))

    # 找出主频（跳过 DC）
    peak_idx = np.argmax(amp[5:len(amp)//2]) + 5
    peak_freq = freqs[peak_idx]

    # 验证
    assert 400 < peak_freq < 550, f"主频异常: {peak_freq:.1f} Hz，期望 ~440Hz"
    print(f"[集成测试] 主频: {peak_freq:.1f} Hz ✓")
    print(f"[集成测试] 频率分辨率: {fs / len(X):.2f} Hz")

    # 对比 numpy.fft
    np_X = np.fft.fft(windowed)
    diff = np.max(np.abs(np.array(X) - np_X))
    assert diff < 1e-10, f"与 numpy.fft 误差过大: {diff:.2e}"
    print(f"[集成测试] 与 numpy.fft 最大误差: {diff:.2e} ✓")

    return peak_freq


def test_window_comparison():
    """对比矩形窗与汉明窗的频谱泄漏。"""
    fs = 44100
    t = np.linspace(0, 0.1, 4410, endpoint=False)
    # 非整周期信号（会导致频谱泄漏）
    signal = np.sin(2 * np.pi * 437 * t)

    proc = AudioProcessor(fs=fs)

    for wtype in ["rectangular", "hamming"]:
        win = proc.get_window(len(signal), wtype)
        windowed = signal * win
        X = custom_fft(windowed.tolist())
        amp = np.array(amplitude_spectrum(X))

        # 计算主瓣附近的旁瓣能量占比
        peak_idx = np.argmax(amp[:len(amp)//2])
        # 旁瓣: 距离主峰 5 个 bin 以外
        main_lobe = amp[max(0, peak_idx - 3):peak_idx + 4]
        side_lobe_ratio = np.sum(np.abs(amp[5:len(amp)//2])) / np.sum(np.abs(amp[5:]))

        print(f"[窗函数对比] {wtype:14s} 旁瓣比: {side_lobe_ratio:.3f}")


if __name__ == "__main__":
    test_full_pipeline()
    test_window_comparison()
    print("\n所有集成测试通过 ✓")
