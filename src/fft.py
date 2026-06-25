"""
自定义 FFT 实现 —— 迭代式基-2 时间抽取 (Radix-2 DIT) Cooley-Tukey 算法
禁止在核心逻辑中调用 numpy.fft / scipy.fft，仅用 cmath + list 完成计算。
"""
import cmath
import math
from typing import List, Union

# 类型别名：复数可以用 complex 表示
ComplexList = List[complex]


def next_pow2(n: int) -> int:
    """返回不小于 n 的最小 2 的整数次幂。"""
    return 1 << (n - 1).bit_length()


def bit_reverse(n: int, width: int) -> int:
    """对整数 n 按 width 位进行位反转。"""
    result = 0
    for _ in range(width):
        result = (result << 1) | (n & 1)
        n >>= 1
    return result


def bit_reverse_copy(x: ComplexList, N: int) -> ComplexList:
    """将长度为 N 的序列按位反转顺序重排。"""
    width = N.bit_length() - 1
    result = [0j] * N
    for i in range(N):
        rev_i = bit_reverse(i, width)
        result[rev_i] = x[i]
    return result


def custom_fft(x: List[Union[float, complex]]) -> ComplexList:
    """
    迭代式基-2 DIT Cooley-Tukey FFT。

    参数
    ----
    x : 输入序列，支持 float / complex，长度任意。

    返回
    ----
    X : 频域复数序列，长度为不小于 len(x) 的最小 2 的幂次。
    """
    # 步骤 1：零填充至 2 的幂次
    N_orig = len(x)
    N = next_pow2(N_orig)
    padded = [complex(v) for v in x] + [0j] * (N - N_orig)

    # 步骤 2：位反转排列
    a = bit_reverse_copy(padded, N)

    # 步骤 3：迭代蝶形运算
    step = 1
    while step < N:
        half = step          # 当前子变换长度的一半
        full = step * 2      # 当前子变换的完整长度
        # 旋转因子递推步长
        angle = -math.pi / half
        w_step = complex(math.cos(angle), math.sin(angle))

        for start in range(0, N, full):
            w = 1 + 0j
            for k in range(start, start + half):
                even = a[k]
                odd = a[k + half] * w
                a[k] = even + odd
                a[k + half] = even - odd
                w *= w_step
        step = full

    return a


def fft_freq(N: int, fs: float) -> List[float]:
    """返回 FFT 输出对应的频率轴（仅正频率，含 Nyquist）。"""
    return [i * fs / N for i in range(N // 2 + 1)]


def amplitude_spectrum(X: ComplexList) -> List[float]:
    """
    计算单边幅度谱（归一化，直流分量 /N，其余 ×2/N）。
    仅返回正频率部分。
    """
    N = len(X)
    half = N // 2 + 1
    amp = [0.0] * half
    amp[0] = abs(X[0]) / N               # DC
    for i in range(1, half - 1):
        amp[i] = 2.0 * abs(X[i]) / N
    if N % 2 == 0:
        amp[half - 1] = abs(X[half - 1]) / N  # Nyquist
    return amp


def verify_fft():
    """
    使用合成信号验证 custom_fft 与 numpy.fft.fft 的一致性。
    若 MSE > 1e-10 则抛出 AssertionError。
    """
    import numpy as np

    fs = 44100
    t = np.linspace(0, 1, fs, endpoint=False)
    # 120 Hz + 440 Hz 合成信号
    signal = np.sin(2 * np.pi * 120 * t) + np.sin(2 * np.pi * 440 * t)

    # 取 4096 点测试
    chunk = signal[:4096].tolist()

    my_result = np.array(custom_fft(chunk))
    np_result = np.fft.fft(chunk)

    mse = float(np.mean(np.abs(my_result - np_result) ** 2))
    print(f"[FFT 验证] MSE = {mse:.4e}")
    if mse > 1e-10:
        raise AssertionError(f"FFT 误差过大: MSE = {mse:.4e} > 1e-10")
    print("[FFT 验证] 通过 ✓")

    # 验证频率分辨率
    freqs = fft_freq(4096, fs)
    amp = amplitude_spectrum(my_result)
    peak_idx = int(np.argmax(amp[10:])) + 10  # 跳过 DC
    print(f"[FFT 验证] 检测到主频 ≈ {freqs[peak_idx]:.1f} Hz")


if __name__ == "__main__":
    verify_fft()
