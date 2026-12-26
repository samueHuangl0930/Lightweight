# 架構

```
configs/                 default.yaml + datasets/*.yaml
src/openset_ids/
├── config.py            型別化設定；拼錯的鍵會直接報錯
├── cli.py               download / run / report
├── data/                download → loaders → preprocessing → splits
├── models/              networks（VAE、教師、學生）、losses
├── training/            所有網路共用的一個訓練迴圈
├── openset/             evt（MEF、GPD）、detector（階段 2）、weibull
├── update/              memory（歷史資料抽樣）、updater（蒸餾、重訓、偵測器刷新）
├── baselines/           CVAE-EVT、OpenMax、EVM
├── evaluation/          metrics、profiling、plots、report、paper_reference.yaml
└── experiments/         每個實驗一個模組，只負責組合上面的元件
tests/                   單元測試與合成資料的端到端測試
```

相依方向是單向的：

```
config → models → training → openset → update / baselines → evaluation → experiments → cli
         data ─────────────────────────────────────────────────────────↗
```

## 關鍵介面

- `prepare_data(cfg, seed) -> OpenSetData`：已知類別編號 `0..n-1`，所有未知攻擊編號 `n`。
  `X_stream` 是未知攻擊的 70%，階段 1、2 從未看過，在階段 3 扮演線上流量，因此更新用的資料不會來自測試集。
- `fit(X, y)`、`predict(X) -> Prediction(closed, labels, scores)`：所有方法的共同介面。
  `closed` 是最可能的已知類別，`labels` 是套用拒絕規則後的結果，`scores` 越高越可能是未知。
- `update_head(old, X, y, cfg, variant)`：回傳換上新分類頭的模型，不會改動舊模型。

## 如何擴充

- **資料集**：在 `data/loaders.py` 寫一個回傳 `(DataFrame, 標籤 Series)` 的函式並登記到 `DATASETS`，
  再新增 `configs/datasets/<名稱>.yaml`。
- **比較方法**：在 `baselines/` 實作上述介面，登記到 `experiments/common.py` 的 `BASELINES`，
  並在 `evaluation/plots.py` 的 `METHOD_STYLE` 指定顏色。
- **實驗**：新增模組並提供 `run(cfg, seed, out) -> list[dict]`，登記到 `experiments/__init__.py` 與 CLI。
