# 貢獻指南

1. 從 `main` 開分支：`feat/…`、`fix/…`、`docs/…`、`exp/…`（實驗）。
2. 提交前執行 `uv run ruff check .` 與 `uv run pytest`，兩者都要通過。
3. 提交訊息採用 Conventional Commits，例如 `fix(evt): handle constant tails`。
4. 論文沒寫清楚而需要自行決定的地方，做成設定項、標上 `[ours]`，並記錄到 `docs/REPRODUCTION_NOTES.md`。
5. 會影響數值的修改，要重跑受影響的實驗，並在 `CHANGELOG.md` 說明。
6. 資料集與 `results/` 的輸出不進版本控制。
