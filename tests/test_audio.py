"""测试音频处理模块的环形缓冲区和窗函数。"""
import numpy as np
import sys
sys.path.insert(0, "d:/Desktop/控院大二/大作业/信号/src")
from audio import RingBuffer, AudioProcessor


def test_ring_buffer():
    """测试环形缓冲区读写。"""
    buf = RingBuffer(capacity=8)

    # 写入数据
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    buf.write(data)

    # 读取最新 3 个点
    latest = buf.read_latest(3)
    assert len(latest) == 3
    assert np.allclose(latest, [3.0, 4.0, 5.0])
    print("[RingBuffer] 基本读写 ✓")

    # 写入超过容量以测试环绕
    data2 = np.array([6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float32)
    buf.write(data2)
    latest2 = buf.read_latest(8)
    assert len(latest2) == 8
    assert np.allclose(latest2, [3, 4, 5, 6, 7, 8, 9, 10])
    print("[RingBuffer] 环绕写入 ✓")


def test_windows():
    """测试窗函数生成。"""
    proc = AudioProcessor(fs=44100)

    # 矩形窗
    rect = proc.get_window(1024, "rectangular")
    assert np.allclose(rect, 1.0)
    print("[Window] 矩形窗 ✓")

    # 汉明窗
    hamm = proc.get_window(1024, "hamming")
    assert len(hamm) == 1024
    assert hamm[0] < 0.1  # 汉明窗两端接近 0
    assert hamm[512] > 0.5  # 中间接近 1
    print("[Window] 汉明窗 ✓")


if __name__ == "__main__":
    test_ring_buffer()
    test_windows()
    print("\n所有音频模块测试通过 ✓")
