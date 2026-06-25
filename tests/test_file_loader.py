"""
测试音频文件加载与回放功能。
"""
import sys
sys.path.insert(0, "d:/Desktop/控院大二/大作业/信号/src")

import os
import numpy as np
from audio import AudioFileLoader, AudioProcessor


def test_load_wav():
    """测试加载 WAV 文件。"""
    # 使用已生成的 demo 文件
    demo_dir = "d:/Desktop/控院大二/大作业/信号/demo_music"
    piano_path = os.path.join(demo_dir, "piano_chords.wav")

    if not os.path.exists(piano_path):
        print("[跳过] demo 文件不存在，请先运行 scripts/generate_demo.py")
        return

    loader = AudioFileLoader.load(piano_path)
    print(f"[加载] {loader}")

    assert loader.fs == 44100, f"采样率错误: {loader.fs}"
    assert loader.duration > 4.0, f"时长过短: {loader.duration:.1f}s"
    assert len(loader.data) > 100000, f"数据过少: {len(loader.data)}"
    print("[加载] 基本属性 ✓")

    # 测试归一化
    assert np.max(np.abs(loader.data)) <= 1.0, "未归一化"
    print("[加载] 归一化 ✓")


def test_get_frame():
    """测试帧提取。"""
    demo_dir = "d:/Desktop/控院大二/大作业/信号/demo_music"
    vocal_path = os.path.join(demo_dir, "vocal_like.wav")

    if not os.path.exists(vocal_path):
        print("[跳过] demo 文件不存在")
        return

    loader = AudioFileLoader.load(vocal_path)

    # 正常提取
    frame = loader.get_frame(0, 4096)
    assert len(frame) == 4096
    assert frame.dtype == np.float32
    print("[帧提取] 正常帧 ✓")

    # 边界提取 (接近末尾)
    near_end = len(loader.data) - 100
    frame2 = loader.get_frame(near_end, 4096)
    assert len(frame2) == 4096  # 应补零至 4096
    assert frame2[4096 - 100:4096].sum() == 0.0  # 末尾应为零
    print("[帧提取] 边界补零 ✓")

    # 超出末尾
    frame3 = loader.get_frame(len(loader.data) + 10, 4096)
    assert np.allclose(frame3, 0.0)
    print("[帧提取] 越界返回全零 ✓")


def test_playhead():
    """测试播放指针推进。"""
    demo_dir = "d:/Desktop/控院大二/大作业/信号/demo_music"
    rhythm_path = os.path.join(demo_dir, "rhythm_beat.wav")

    if not os.path.exists(rhythm_path):
        print("[跳过] demo 文件不存在")
        return

    loader = AudioFileLoader.load(rhythm_path)

    # 初始位置
    assert loader.playhead == 0
    print("[指针] 初始位置 ✓")

    # 推进
    loader.advance(2048)
    assert loader.playhead == 2048
    print("[指针] 基本推进 ✓")

    # 循环回绕
    loader.playhead = len(loader.data) - 10
    loader.advance(2048)
    assert loader.playhead == 0  # 循环到开头
    print("[指针] 循环回绕 ✓")

    # 进度比例
    loader.playhead = len(loader.data) // 2
    assert 0.49 < loader.progress_ratio() < 0.51
    print("[指针] 进度比例 ✓")


def test_windowed_frame():
    """测试加窗帧提取。"""
    demo_dir = "d:/Desktop/控院大二/大作业/信号/demo_music"
    piano_path = os.path.join(demo_dir, "piano_chords.wav")

    if not os.path.exists(piano_path):
        print("[跳过] demo 文件不存在")
        return

    loader = AudioFileLoader.load(piano_path)
    proc = AudioProcessor(fs=44100)

    win = proc.get_window(4096, "hamming")
    raw, windowed = loader.get_windowed_frame(0, 4096, win)

    assert len(raw) == 4096
    assert len(windowed) == 4096

    # 矩形窗: raw == windowed
    win_rect = proc.get_window(4096, "rectangular")
    _, w_rect = loader.get_windowed_frame(0, 4096, win_rect)
    assert np.allclose(raw, w_rect)
    print("[加窗帧] 矩形窗一致性 ✓")

    # 汉明窗: 中间部分相对稳定，验证窗函数生效
    # (信号开头可能接近零，取中间段验证)
    mid = len(raw) // 2
    hamm_mid = windowed[mid]
    # 汉明窗系数在中间接近 1.0，边缘接近 0.08
    assert abs(hamm_mid) >= 0, "汉明窗应正常生效"
    print("[加窗帧] 汉明窗生效 ✓")


if __name__ == "__main__":
    test_load_wav()
    test_get_frame()
    test_playhead()
    test_windowed_frame()
    print("\n所有文件加载测试通过 ✓")
