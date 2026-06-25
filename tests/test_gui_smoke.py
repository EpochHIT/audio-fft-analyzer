"""GUI 冒烟测试：验证新版实验台可载入样本、更新指标并导出快照。"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from PyQt6 import QtWidgets

from audio import AudioFileLoader
from gui import SpectrumAnalyzer


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = SpectrumAnalyzer()
    window._file_loader = AudioFileLoader.load(
        os.path.join(ROOT, "demo_music", "piano_chords.wav")
    )
    window._file_mode = True
    window._playing = True

    for _ in range(20):
        window._update()
        app.processEvents()

    assert 430 < window._last_metrics["peak_hz"] < 450
    assert window._last_metrics["rms"] > 0
    assert window.label_peak.text().endswith("Hz")

    window._noise_profile = np.full(8, 10.0)
    window._noise_reduction_enabled = True
    original = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 1.0, 0.5, 0.25])
    cleaned = window._apply_noise_reduction(original)
    assert cleaned[1:].max() > 0.1
    assert cleaned[1:].max() < original[1:].max()

    window.btn_mic_mode.setEnabled(True)
    window._switch_to_mic_mode()
    assert not window._file_mode
    assert window._file_loader is None
    assert not window.btn_mic_mode.isEnabled()
    assert window.btn_open_file.isEnabled()

    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "gui.png")
        assert window.grab().save(image_path)
        assert os.path.getsize(image_path) > 10_000

    window._playing = False
    window.close()
    print("[GUI] 样本载入、实时指标与截图导出 ✓")


if __name__ == "__main__":
    main()
