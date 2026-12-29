# Stockfish 引擎放置说明

由于引擎文件较大且遵循 GPL 协议，本仓库不包含 Stockfish 可执行文件。

## 使用步骤
1. 前往 Stockfish 官网下载对应系统的版本：https://stockfishchess.org/download/
2. 解压后，将可执行文件放入当前 `stockfish/` 文件夹。
3. 确保文件名与 `server.py` 中的 `STOCKFISH_PATH` 一致：
   - Windows 默认路径：`stockfish/stockfish-windows-x86-64-universal.exe`
   - 如使用其他版本或 macOS / Linux，请修改 `server.py` 顶部的 `STOCKFISH_PATH` 为你的实际文件名。