"""
生成演示用音频文件 (WAV 格式)

产出:
  demo_music/piano_chords.wav   — 钢琴和弦行进 (C-F-G-C, 带泛音)
  demo_music/vocal_like.wav     — 类人声合成 (A4 440Hz + 谐波)
  demo_music/rhythm_beat.wav    — 节奏打击 (低频拍点序列)
  demo_music/experiment_suite.wav — 30 秒综合实验长样本
"""
import numpy as np
import os

FS = 44100
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "demo_music")
os.makedirs(OUT_DIR, exist_ok=True)


def make_piano_chords():
    """
    模拟钢琴和弦行进: C 大三 (C4-E4-G4) → F 大三 → G 大三 → C 大三
    每个和弦含基频 + 2~5 次谐波，指数衰减包络模拟钢琴音色。
    """
    # 和弦频率 (Hz)
    chords = [
        [261.6, 329.6, 392.0],   # C major: C4, E4, G4
        [349.2, 440.0, 523.3],   # F major: F4, A4, C5
        [392.0, 493.9, 587.3],   # G major: G4, B4, D5
        [261.6, 329.6, 392.0],   # C major again
    ]
    chord_dur = 1.2  # 每个和弦持续秒数
    gap = 0.05       # 和弦间静音
    total_samples = int(FS * (chord_dur + gap) * len(chords))
    signal = np.zeros(total_samples, dtype=np.float32)

    t_chord = np.linspace(0, chord_dur, int(FS * chord_dur), endpoint=False)

    for i, freqs in enumerate(chords):
        start = i * int(FS * (chord_dur + gap))
        end = start + len(t_chord)

        for f in freqs:
            # 基频 + 谐波, 钢琴式指数衰减
            for k in range(1, 6):
                amp = (0.5 / k) * np.exp(-2.5 * t_chord / chord_dur)
                signal[start:end] += amp * np.sin(2 * np.pi * f * k * t_chord)

    # 归一化
    signal /= np.max(np.abs(signal)) * 1.05
    _save("piano_chords.wav", signal)


def make_vocal_like():
    """
    类人声合成: A4 (440Hz) → G#4 → E4 → A4 滑音 sequence。
    含谐波列，模拟声带振动频谱。
    """
    notes = [440.0, 415.3, 329.6, 440.0]  # A4, G#4, E4, A4
    note_dur = 1.0
    total_samples = int(FS * note_dur * len(notes))
    signal = np.zeros(total_samples, dtype=np.float32)

    for i, f0 in enumerate(notes):
        start = i * int(FS * note_dur)
        end = start + int(FS * note_dur)
        t = np.linspace(0, note_dur, end - start, endpoint=False)

        # 基频 + 谐波, 人声式渐强渐弱
        env = np.exp(-0.3 * (t - 0.2)**2 / 0.05)  # 快速 attack
        env += 0.6 * np.exp(-1.5 * t)              # decay
        env = np.clip(env, 0, 1)

        for k in range(1, 9):
            amp = (0.8 / k**1.3) * env
            signal[start:end] += amp * np.sin(2 * np.pi * f0 * k * t)

        # 加少量颤音 (vibrato)
        vibrato = 0.003 * np.sin(2 * np.pi * 5.5 * t)
        signal[start:end] *= (1.0 + vibrato)

    signal /= np.max(np.abs(signal)) * 1.1
    _save("vocal_like.wav", signal)


def make_rhythm_beat():
    """
    节奏打击: 模拟底鼓 (低频) + 军鼓 (中频噪声), 120 BPM。
    用于测试节拍检测功能。
    """
    bpm = 120
    beat_interval = 60.0 / bpm  # 秒
    duration = 8.0  # 8 秒, 16 拍
    total_samples = int(FS * duration)
    signal = np.zeros(total_samples, dtype=np.float32)

    t_kick = np.linspace(0, 0.15, int(FS * 0.15), endpoint=False)  # 底鼓衰减
    t_snare = np.linspace(0, 0.08, int(FS * 0.08), endpoint=False)

    for beat in range(16):
        start = int(beat * beat_interval * FS)

        if beat % 4 in (0, 2):  # 强拍: 底鼓 60Hz
            env = np.exp(-10 * t_kick)
            freq = 60 * np.exp(-8 * t_kick) + 40
            phase = 2 * np.pi * np.cumsum(freq) / FS
            kick = 0.8 * env * np.sin(phase)
            kick /= np.max(np.abs(kick))
            end = min(start + len(kick), total_samples)
            signal[start:end] += kick[:end - start]

        if beat % 4 == 2:  # 第 2/4 拍: 军鼓 (带通噪声)
            env = np.exp(-15 * t_snare)
            noise = np.random.randn(len(t_snare))
            # 简易带通 500-2000Hz
            bp = np.sin(2 * np.pi * 1200 * t_snare) * noise * env
            bp /= np.max(np.abs(bp)) * 2.5
            end = min(start + len(bp), total_samples)
            signal[start:end] += bp[:end - start]

    signal /= np.max(np.abs(signal)) * 1.1
    _save("rhythm_beat.wav", signal)


def make_experiment_suite():
    """生成适合课堂讲解的 30 秒分段实验样本。"""
    rng = np.random.default_rng(2026)

    def tone(freqs, duration, amplitudes=None):
        t = np.arange(int(FS * duration)) / FS
        amplitudes = amplitudes or [1.0] * len(freqs)
        data = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amplitudes))
        fade = min(int(0.04 * FS), len(data) // 4)
        env = np.ones_like(data)
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = np.linspace(1, 0, fade)
        return data * env

    silence = np.zeros(int(0.35 * FS))
    sections = [
        tone([440], 4.0),                                  # 单一主频
        silence,
        tone([440, 470], 4.0, [1.0, 0.8]),                 # 相邻双音
        silence,
    ]

    t = np.arange(int(5.0 * FS)) / FS
    sweep_phase = 2 * np.pi * (100 * t + ((4000 - 100) / (2 * 5.0)) * t**2)
    sections.extend([0.8 * np.sin(sweep_phase), silence])   # 线性扫频

    chord = tone([261.6, 329.6, 392.0, 523.3], 5.0, [1.0, 0.8, 0.7, 0.45])
    sections.extend([chord, silence])                       # 和弦与谐波

    beat_len = int(6.0 * FS)
    beat = 0.015 * rng.standard_normal(beat_len)
    kick_t = np.arange(int(0.18 * FS)) / FS
    kick = np.sin(2 * np.pi * (70 - 25 * kick_t) * kick_t) * np.exp(-18 * kick_t)
    for start in np.arange(0, 6.0, 0.5):
        idx = int(start * FS)
        end = min(idx + len(kick), beat_len)
        beat[idx:end] += kick[:end - idx]
    sections.extend([beat, silence])                        # 节拍与低频能量

    noise = 0.12 * rng.standard_normal(int(4.0 * FS))
    sections.append(noise)                                  # 环境噪声基线示意

    signal = np.concatenate(sections).astype(np.float32)
    signal /= np.max(np.abs(signal)) * 1.05
    _save("experiment_suite.wav", signal)


def _save(name: str, data: np.ndarray):
    import soundfile as sf
    path = os.path.join(OUT_DIR, name)
    sf.write(path, data, FS)
    dur = len(data) / FS
    print(f"  ✓ {name}  ({dur:.1f}s, {len(data)} samples, {FS}Hz)")


if __name__ == "__main__":
    print("生成演示音频文件 ...")
    make_piano_chords()
    make_vocal_like()
    make_rhythm_beat()
    make_experiment_suite()
    print(f"\n完成! 文件位于: {OUT_DIR}")
