# 基于快速傅里叶变换（FFT）的音频信号频谱分析仪

> 信号与系统课程设计 —— 完全从零实现的迭代基-2 DIT Cooley-Tukey FFT 算法 + 实时音频频谱可视化

> 公开仓库仅保留应用源码、测试、演示音频与界面说明；课程报告、讲稿、打包产物等可能包含个人信息或体积较大的文件不纳入版本控制。

## 功能特性

- **核心算法**：完全自主实现的迭代式基-2 时间抽取（Radix-2 DIT）FFT，支持自动零填充至 2 的整数次幂
- **双模式分析**：
  - 🎤 **麦克风实时采集** — 基于 `sounddevice` 的 44100Hz 单声道音频流，线程安全环形缓冲区
  - 📁 **音频文件导入** — 支持 WAV/FLAC/OGG 格式，拖放或对话框打开，双击状态标签切回麦克风
- **分帧加窗**：支持矩形窗与汉明窗，FFT 点数 N 可调 (预设 512~16384 或自定义 n, N=2ⁿ)，50% 滑动窗口重叠
- 🔊 **同步外放**：文件模式下音频同步输出到扬声器/耳机，适配 OBS 录制
- **可视化**：
  - 时域波形图（动态更新）
  - 频域幅度谱（含主频峰值标注）
  - 线性/对数频率刻度切换
- **扩展功能**：
  - 🎨 频谱瀑布图（Spectrogram）：时-频-幅三维热力图
  - 🥁 节拍检测（Beat Detection）：基于频谱通量的自适应阈值检测
  - 🔇 环境降噪（Noise Reduction）：基于谱减法的实时噪声抑制
  - 🧪 实验任务引导：按“问题—信号源—变量—证据”组织操作
  - 📊 实时实验指标：主频、RMS、谱质心、优势频段、节拍状态
  - 💾 实验快照导出：同步生成界面 PNG 与指标 JSON

## 环境要求

- Python 3.11+
- 麦克风输入设备（可选；无麦克风时可加载音频文件分析）

## 快速开始

```bash
# 1. 安装 uv（如未安装）
pip install uv          # 或: scoop install uv / brew install uv

# 2. 进入项目目录
cd 信号

# 3. 创建虚拟环境并安装依赖
uv sync

# 4. 安装 PyQt6（Windows 下需要单独安装）
uv pip install pyqt6 --python .venv/Scripts/python.exe

# 5. 运行测试，验证 FFT 算法正确性
.venv/Scripts/python.exe src/fft.py
.venv/Scripts/python.exe tests/test_audio.py
.venv/Scripts/python.exe tests/test_integration.py

# 6. 启动应用程序
.venv/Scripts/python.exe main.py
```

新版界面使用方法与实验设计见 [`docs/UI设计与实验指南.md`](docs/UI设计与实验指南.md)，UI 优化依据与验证结果见 [`docs/UI优化报告.md`](docs/UI优化报告.md)。双击 `UI实验展示.html` 可打开离线展示页。

## 项目结构

```
信号/
├── main.py              # 程序入口
├── src/
│   ├── fft.py           # 自定义 FFT 核心算法
│   ├── audio.py         # 音频流处理（环形缓冲、分帧加窗、文件加载）
│   └── gui.py           # PyQt6 + PyQtGraph 图形界面（双模式）
├── tests/
│   ├── test_audio.py    # 音频模块单元测试
│   ├── test_integration.py  # 集成测试（FFT+音频完整链路）
│   └── test_file_loader.py  # 文件加载与回放测试
├── scripts/
│   └── generate_demo.py # 生成演示用音频文件
├── demo_music/          # 演示音频文件，含约 30 秒综合实验长样本
├── docs/                # UI 指南、优化报告与真实界面截图
├── UI实验展示.html      # 可离线打开的 UI 优化展示页
├── pyproject.toml       # uv 项目配置
└── README.md
```

## 模块说明

### `src/fft.py` — FFT 核心算法

- **`custom_fft(x)`**：迭代式基-2 DIT Cooley-Tukey FFT
  - 步骤 1：零填充至 2 的整数次幂
  - 步骤 2：位反转排列（Bit-reversal Permutation）
  - 步骤 3：层级蝶形运算（Butterfly Operation），时间复杂度 O(N logN)
- **`fft_freq(N, fs)`**：计算正频率轴，Δf = fs/N
- **`amplitude_spectrum(X)`**：计算单边归一化幅度谱
- **`verify_fft()`**：与 `numpy.fft.fft` 对比验证，MSE < 1e-10

### `src/audio.py` — 音频流处理 + 文件加载

- **`RingBuffer`**：线程安全的环形缓冲区（8192 点容量）
- **`AudioProcessor`**：
  - `start()/stop()`：控制 `sounddevice.InputStream` 非阻塞采集
  - `get_windowed_frame(n)`：提取最新 n 点 + 加窗
  - 支持矩形窗与汉明窗
- **`AudioFileLoader`**：
  - `load(filepath)`：加载 WAV/FLAC/OGG 文件，自动归一化
  - `get_windowed_frame(start, n, window)`：提取加窗帧
  - `advance(step)`：推进播放指针，末尾自动循环
  - `progress_ratio()`：获取播放进度

### `src/gui.py` — 图形用户界面

- 现代化暗色主题，双模式切换
- 上：时域波形，下：频域频谱，可选瀑布图
- 控制：播放/暂停、打开文件、窗函数、频率刻度、降噪开关、瀑布图开关
- 拖放音频文件到窗口直接加载
- 双击状态标签切回麦克风模式
- 33 FPS 定时器驱动刷新，使用 `setData()` 就地更新避免重绘

## 技术要求对照

| 要求 | 实现 |
|------|------|
| FFT 自主实现 | ✓ 迭代基-2 DIT Cooley-Tukey，零填充，位反转 |
| 对比验证 | ✓ 与 numpy.fft 对比，MSE < 1e-10 |
| 分帧加窗 | ✓ 矩形窗 + 汉明窗 |
| 采样率 ≥ 8kHz | ✓ 44100Hz |
| FFT 点数 ≥ 1024 | ✓ 默认 4096，可配置 |
| 实时可视化 | ✓ 33 FPS 双图更新 |
| 频率刻度切换 | ✓ 线性/对数 |
| 窗函数选择 | ✓ 下拉菜单切换 |
| 音频文件分析 | ✓ 支持 WAV/FLAC/OGG，拖放+对话框 |
| 演示音频文件 | ✓ 钢琴和弦 / 类人声 / 节奏打击 |


## 演示音频文件

项目附带 3 个合成演示音频 (`demo_music/`)：

| 文件 | 内容 | 时长 | 用途 |
|------|------|------|------|
| `piano_chords.wav` | C-F-G-C 钢琴和弦行进（含谐波） | 5s | 音乐频谱分析 |
| `vocal_like.wav` | A4-G#4-E4-A4 类人声滑音（含颤音） | 4s | 谐波结构观察 |
| `rhythm_beat.wav` | 120 BPM 底鼓+军鼓节奏 | 8s | 节拍检测测试 |

> 生成命令: `python scripts/generate_demo.py`
>
> 也可从 [pixabay.com/music](https://pixabay.com/music)、[mixkit.co](https://mixkit.co/free-stock-music/)、[freesound.org](https://freesound.org) 下载更多免费音乐文件。

## 许可证

本项目为课程设计作业，仅供学习参考。
