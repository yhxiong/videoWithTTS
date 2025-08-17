# videoWithTTS — 硬/软字幕视频合成（IndexTTS/gTTS/pyttsx3）

一个“既快又稳”的命令行工具：把 Markdown/纯文本 + 背景图，自动合成带**语音**与**字幕**的视频。
- 支持 **IndexTTS / gTTS / pyttsx3** 三种 TTS 引擎
- 支持 **硬字幕（烧录）与软字幕（内封）**
- 支持 **GPU 编码**（NVENC/QSV/VAAPI/VTB），失败自动回退 **libx264（CPU）**
- **字幕与语音一致性增强**：分段 TTS + “合成时长对齐（synth）”、可选 Whisper/VAD 对齐、智能分行避免“单字/单标点”独占一行
- 中文特化：对 **20% → “百分之 20”** 的语义化处理，IndexTTS 可选择**保留/拼读/去除**非常用符号
- 进度条可视化、平台分辨率预设（抖音/快手/小红书/B 站/YouTube）

> 主脚本：`make_video_hardsubs_progress.py`

---

## 目录
- [1. 环境准备](#1-环境准备)
- [2. 安装步骤](#2-安装步骤)
- [3. 快速开始](#3-快速开始)
- [4. 常用命令示例](#4-常用命令示例)
- [5. 参数一览](#5-参数一览)
- [6. 同步一致性建议](#6-同步一致性建议)
- [7. 故障排查](#7-故障排查)

---

## 1. 环境准备

### 必备
- **Python 3.10+（建议 3.12）**
- **ffmpeg**（建议带 `libass` 以支持硬字幕）
- （可选）**NVIDIA/Intel/AMD GPU 驱动**与相应编码支持（NVENC/QSV/VAAPI/VideoToolbox）

### 推荐安装（conda）
```bash
# 新建环境
conda create -n videowithtts python=3.12 -y
conda activate videowithtts

# 建议用 conda-forge 提供带 libass 的 ffmpeg
conda install -c conda-forge ffmpeg libass -y
```

> 也可用系统包管理器安装 ffmpeg（需包含 libass）。不带 libass 也能跑，但硬字幕会自动回落为软字幕。

---

## 2. 安装步骤

在项目根目录执行：

```bash
# 1) 安装 Python 依赖
pip install -r requirements.txt

# 2) 安装 IndexTTS（从本项目相邻目录 index-tts，或你自己的路径）
pip install ninja
pip install -e ./index-tts --no-deps --no-build-isolation
```

> **模型文件**：请将 IndexTTS 所需的权重与配置放到 `./index-tts/checkpoints/`（例如：`gpt.pth`、`bigvgan_generator.pth`、`bpe.model`、`config.yaml` 等，名称以你的模型为准）。

---

## 3. 快速开始

准备：
- `script.md`：你的 Markdown 文本（标题、段落、列表等均可；脚本会自动清洗多余格式标记）
- `bg.jpg`：背景图片
- `ref.m4a/ref.wav`：IndexTTS 的参考音色音频（若不是 WAV，脚本会自动转 WAV）

示例（小红书竖屏、硬字幕、IndexTTS）：
```bash
python make_video_hardsubs_progress.py \
  --platform xiaohongshu \
  --md "script.md" \
  --image "bg.jpg" \
  --out "out.mp4" \
  --backend indextts \
  --indextts_model_dir "./index-tts/checkpoints" \
  --indextts_cfg "./index-tts/checkpoints/config.yaml" \
  --indextts_ref "ref.m4a" \
  --sub_mode hard \
  --font "Noto Sans CJK SC" --font_size 36 \
  --font_color "#FFE600" --outline_color black \
  --font_alpha 0 --outline_alpha 0 \
  --sub_pos bottom --sub_align center --margin_v 72 \
  --align synth --chunk_tts \
  --chars_per_line 18 --min_line_chars 3 \
  --lead_in_ms 60 --lead_out_ms 80 \
  --indextts_rate 1.0 \
  --nonlang_mode drop
```

---

## 4. 常用命令示例

### 4.1 软字幕（mov_text 内封）
```bash
python make_video_hardsubs_progress.py \
  --platform douyin \
  --md "script.md" \
  --image "bg.jpg" \
  --out "out_soft.mp4" \
  --backend gtts --tts_lang zh-CN \
  --sub_mode soft \
  --align synth --chunk_tts \
  --chars_per_line 20 --min_line_chars 3
```

### 4.2 GPU 编码（自动探测）
默认会优先选择可用的 GPU 编码（NVENC/QSV/VAAPI/VTB），失败自动回退 `libx264`。无需额外参数。也可强制设置：
```bash
# 强制使用系统 ffmpeg
--ffmpeg_bin /usr/bin/ffmpeg --ffprobe_bin /usr/bin/ffprobe
```

### 4.3 Whisper/VAD 对齐
```bash
# 尝试 ASR 引导（当前占位实现，失败自动回退 synth/均分）
--align whisper_map --asr_backend faster_whisper --asr_model medium
```

---

## 5. 参数一览

> 只列出常用/关键参数；完整参数请运行 `-h`。

### 输入/输出
- `--text`：直接传入文本（与 `--md` 互斥，`--md` 优先）
- `--md`：Markdown 文件路径，会自动清洗 `# ## ### * ** *** ---` 等格式符号
- `--image`：背景图（必需）
- `--out`：输出 MP4（必需）
- `--srt_out`：同时导出 SRT 文件到指定路径

### TTS 选择
- `--backend {indextts,gtts,pyttsx3}`（默认 gtts）
- `--tts_lang`：`auto`（自动检测）或指定，如 `zh-CN`/`en`
- `--tts_rate`：pyttsx3 语速（整数）
- `--voice_name_contains` / `--voice_id`：pyttsx3 选音色

### IndexTTS 专属
- `--indextts_model_dir`、`--indextts_cfg`、`--indextts_ref`
- `--indextts_rate`：整体语速倍率（支持分段合成后逐段 atempo）
- `--nonlang_mode {auto,drop,spell,keep}`：对非常用口语符号的处理策略  
  - `drop`：去除；`spell`/`auto`：按语言拼读符号/字母/数字；`keep`：原样

### 平台/画面
- `--platform {douyin,kuaishou,xiaohongshu,bilibili,youtube}`（含分辨率+FPS 预设）
- `--width --height --fps`：可覆盖预设

### 字幕样式
- `--sub_mode {auto,hard,soft}`：优先硬字幕，失败回落软字幕；也可强制
- `--font --font_size --font_color --font_alpha`
- `--outline_color --outline_alpha --outline --shadow`
- `--sub_pos {top,middle,bottom} --sub_align {left,center,right} --margin_v`

### 对齐与分段
- `--chunk_tts`：启用分段 TTS（配合 `--align synth` **强烈推荐**）
- `--chunk_threshold`：文本长度超过该阈值自动分段（默认 1500）
- `--align {auto,synth,whisper_map,whisper,vad,none}`
- `--lead_in_ms --lead_out_ms`：每段字幕的前后延展
- `--min_seg --max_seg`：单段时长上下限
- `--chars_per_line --min_line_chars`：字幕分行与“单字符独行”抑制
- `--snap_t`：ASR 对齐时的时间吸附阈值（秒）

### 音频
- `--gain_db`：整体增益（dB）
- `--ar --ac`：输出采样率/声道

### 工具路径
- `--ffmpeg_bin --ffprobe_bin`：手动指定 ffmpeg/ffprobe 可执行文件路径

---

## 6. 同步一致性建议

1. **首选 `--align synth --chunk_tts`**  
   将字幕文本切成与 TTS 同步的分段，字幕时长直接来自每段音频时长（精确到毫秒），一致性最佳。
2. **合理的分段粒度**  
   `--chars_per_line` 控制每行字数，`--min_line_chars` 避免“单字符独行”；语句更完整也更稳定。
3. **前后延展**  
   `--lead_in_ms 60 --lead_out_ms 80` 常见场景表现良好；如仍有偏差，可适当增加。
4. **百分号语义化**  
   自动将 `20%` 读作“百分之 20”，字幕也使用同一文本，避免错位。
5. **自动/手动偏移**  
   需要时可加 `--auto_shift`（检测开头静音）或 `--shift_ms` 微调。

---

## 7. 故障排查

- **报错：ffmpeg 不支持 subtitles/ass**  
  说明你的 ffmpeg 没带 `libass`。安装带 `libass` 的版本，或让脚本回落软字幕：`--sub_mode soft`。
- **NVENC/QSV/VAAPI 初始化失败 / 内存不足**  
  脚本会自动回退到 `libx264`。也可手动指定 `--ffmpeg_bin /usr/bin/ffmpeg` 使用系统版本。
- **CUDA OOM（IndexTTS）**  
  - 使用 `--chunk_tts` 降低单次推理文本长度  
  - 设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（脚本已默认）  
  - 或在 CPU 上推理（速度会慢）
- **语音与字幕轻微错位**  
  首选 `--align synth`；必要时再用 `--auto_shift` 或 `--shift_ms` 微调。

---

## 使用许可
该脚本本身可自由使用与二次开发；请确保你对所用的模型权重、语音合成引擎与素材拥有相应的使用权限与授权。
