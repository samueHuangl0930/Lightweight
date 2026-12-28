# openset-ids

以 PyTorch 重現論文：X. Yang, F. Tong, F. Jiang, G. Cheng,
"A Lightweight and Dynamic Open-Set Intrusion Detection for Industrial Internet of Things,"
*IEEE TIFS*, vol. 20, pp. 2930–2943, 2025（DOI: 10.1109/TIFS.2025.3546849）。
非官方實作，論文作者未公開程式碼的部分由本專案補上，全部列在
[重現筆記](docs/REPRODUCTION_NOTES.md)。

## 方法

| 階段 | 做什麼 | 程式 |
|---|---|---|
| 1. 已知攻擊分類 | VAE 與分類器聯合訓練，式 (1)–(10) | `models/`、`training/` |
| 2. 未知攻擊辨識 | 以重建誤差配合 EVT（MEF 選門檻、GPD 擬合尾部），式 (11)–(13) | `openset/` |
| 3. 動態更新 | 凍結編碼器，以知識蒸餾訓練輕量學生分類器，式 (14)–(16) | `update/` |

## 快速開始

需要 [uv](https://docs.astral.sh/uv/) 與 Python 3.11–3.13。預設安裝 CUDA 12.8 版 PyTorch；
只有 CPU 時，先把 `pyproject.toml` 的 index 網址改成 `https://download.pytorch.org/whl/cpu`。

```powershell
uv sync                          # 建立 .venv 並安裝套件
uv run openset-ids download      # 下載四個資料集並核對 SHA-256
uv run pytest                    # 測試（使用合成資料，不需要資料集）

# 一分鐘內試跑
uv run openset-ids run open-set --dataset nsl_kdd --set seeds=[0] train.epochs=10 --output results/try

uv run openset-ids run all       # 全部實驗
uv run openset-ids report        # 產生 results/REPORT.md，與論文數值並列
```

## 實驗

| 指令 | 對應論文 |
|---|---|
| `run open-set` | 表 III、IV，圖 4–7 |
| `run openness` | 圖 8（Gas Pipeline） |
| `run update` | 表 II、V |
| `run ablation` | 表 VI、VII |
| `run incremental` | 圖 1(d)：未知攻擊逐一出現、逐次更新 |
| `run calibrate` | 論文沒有；只用訓練資料選擇 EVT 門檻規則 |

計時的實驗（`update`、`ablation`）執行時請勿同時跑其他 GPU 工作。

設定由 `configs/default.yaml` 與 `configs/datasets/*.yaml` 合併而成。檔案中標明了哪些值來自論文
（`[paper]`）、哪些是我們選的（`[ours]`）。任何值都可以用 `--set 區段.名稱=值` 覆寫。

## 文件

- [架構](docs/ARCHITECTURE.md)：模組職責、相依方向、如何擴充
- [重現筆記](docs/REPRODUCTION_NOTES.md)：與論文的差異、論文中的疑點、結果解讀
- [專案計畫](docs/PROJECT_PLAN.md)：範圍、里程碑、工作分解、風險
- [貢獻指南](CONTRIBUTING.md)、[變更紀錄](CHANGELOG.md)
