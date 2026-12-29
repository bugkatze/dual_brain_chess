# Dual Brain Chess（双脑国际象棋教学引擎）

一个本地运行、100% 离线前端的国际象棋盲测训练与复盘工具。结合 **Maia-2**（模拟真实人类段位走棋）与 **Stockfish**（战术验证与防崩盘护栏），在对局中隐藏所有提示进行盲测，赛后自动调用 **Lichess 官方 `cook.py` 打标器** 生成战术链复盘报告。

---

## 核心特性

- **双脑协作**：Maia-2 负责自然的人类着法与常见失误模拟，Stockfish 负责评估波动幅度、唯一性与非教学回合护栏（Top-20 过滤）。
- **盲测模式**：对局过程完全不提示战术窗口，避免提前进入“做题模式”。
- **动态 2–5 步战术链**：准入保护（子力差距 `< 3` 或少子方占优特例），玩家抓住第一步后 AI 会走出最顽强防守，持续验证后续唯一解。
- **官方 Lichess 复盘打标**：赛后一键展示触发过的战术链、官方标签（如 `fork`、`trappedPiece`、`hangingPiece`、`veryLong` 等）、AI 失误概率及通关进度，点击卡片可直接定位到对应局面。
- **纯离线前端**：基于 FastAPI + `chessboard.js`，内嵌经典矢量 SVG 棋子，无任何外网 CDN 依赖。

---

## 目录结构

```text
dual_brain_chess/
├── server.py                 # FastAPI 后端与双脑核心逻辑
├── Elo2400.bin               # 开局谱文件（前 10 个半步使用）
├── static/                   # 离线前端（HTML/JS/CSS + 内嵌 SVG 棋子）
│   ├── index.html
│   ├── jquery.min.js
│   ├── chess.min.js
│   ├── chessboard.min.js
│   └── chessboard.min.css
├── tagger/                   # Lichess 官方战术打标器 (cook.py 等)
└── stockfish/                # Stockfish 引擎目录（需自行下载放入）
    └── stockfish-windows-x86-64-universal.exe
```

---

## 快速开始

### 1. 安装 Python 依赖

推荐使用 Python 3.9+（建议使用虚拟环境 / Conda）：

```bash
pip install fastapi uvicorn python-chess maia2
```

> **提示**：首次启动时，`maia2` 会自动下载 `rapid` 模型权重到默认缓存目录，无需手动放置模型文件。

### 2. 下载并放置 Stockfish 引擎

由于引擎体积较大且遵循 GPL 协议，本仓库不包含 Stockfish 可执行文件：

1. 前往 [Stockfish 官网](https://stockfishchess.org/download/) 下载对应系统的版本。
2. 解压后将可执行文件放入 `stockfish/` 文件夹。
3. 确认文件名与 `server.py` 中的 `STOCKFISH_PATH` 一致（Windows 默认为 `stockfish/stockfish-windows-x86-64-universal.exe`；若使用其他版本或 macOS / Linux，请修改 `server.py` 顶部的 `STOCKFISH_PATH`）。

### 3. 没有独立显卡（CPU 运行）

`server.py` 默认使用 CUDA（NVIDIA GPU）运行 Maia-2。如果你没有独立显卡，请将 `server.py` 中下面这一行：

```python
maia_model = model.from_pretrained(type="rapid", device="cuda")
```

改为：

```python
maia_model = model.from_pretrained(type="rapid", device="cpu")
```

### 4. 启动服务

在项目根目录运行：

```bash
python server.py
```

看到 `Uvicorn running on [http://127.0.0.1:8000](http://127.0.0.1:8000)` 后，用浏览器打开：

```text
http://127.0.0.1:8000
```

---

## 使用说明

1. 选择目标段位（**1200 / 1500 / 1800**）和执子颜色（**白方 / 黑方**），点击 **新对局** 开始盲测。
2. 对局中可拖拽走棋，支持 **悔棋**。
3. 对局结束或随时点击 **结束并复盘**，右侧会列出本局触发的所有 2–5 步战术链、Lichess 官方标签与参考解法，点击任意卡片即可在左侧棋盘预览触发前的局面。

---

## 许可与致谢

- 本项目代码采用 MIT License。
- [Maia-2](https://github.com/CSSLab/maia2) — 人类风格国际象棋神经网络模型。
- [Stockfish](https://stockfishchess.org/) — 开源国际象棋引擎（GPLv3）。
- [lichess-puzzler](https://github.com/ornicar/lichess-puzzler) — 官方战术标签分类规则（`tagger/cook.py`）。
