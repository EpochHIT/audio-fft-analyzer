"""
音频频谱分析仪 — 程序入口
基于自定义迭代基-2 DIT FFT 算法的实时音频频谱分析工具。

用法:
    python main.py

依赖:
    numpy, scipy, sounddevice, pyqtgraph, PyQt6
"""
from src.gui import main

if __name__ == "__main__":
    main()
