# 评测数据与报告

| 数据 | 路径 | 范围 |
| --- | --- | --- |
| 主回归集 | 根目录的车辆场景、服务场景、服务覆盖、服务综合和多轮对话 JSON | 207 个场景、318 轮 |
| 标注场景 | `calibration/scenarios.json` | 48 个场景、61 轮 |
| 授权执行 | `authorization/` | 16 个场景、20 轮，另有 31 条派发与执行检查 |
| 授权回归 | `scenarios_authorization.json` | 12 个场景、17 轮 |
| DAG 对照 | `dag_funnel/scenarios.json` | 20 个场景、27 轮 |
| 单句意图 | `calibration/`、`authorization/`、`embedding/`、`intent/`、`retrieval/` 下的 TSV | 308 条测试、160 条校准 |
| 复合意图 | `intent/compounds.json` | 17 条 |

开发期间新增的回归和挑战场景保留原场景 ID。不同场景可以共享同一句话，车况、线程或期望动作可能不同。可见样本用于回归和版本对照，独立审核数据可以通过冻结清单加载。

## 分项入口

```powershell
python -m scripts.run_eval_coverage validate
python -m scripts.evaluate_authorization --offline-only
python -m scripts.evaluate_dag --repeat 2
python -m scripts.evaluate_intents --baseline-only
python -m scripts.evaluate_lexical --bge-report ".\bge_report.zip"
python -m scripts.evaluate_reranking --bge-report ".\bge_report.zip"
```

DAG 默认使用脚本化响应和固定服务数据。`--live` 使用本机配置的模型。对比基线、漏斗、漏斗加 DAG 时，三组共享依赖检查和执行授权。节点状态可在 `trials.jsonl` 的 `turns[].task_dag` 中核对。

召回对照复用检索报告保存的 BGE 分数，可指定 ZIP 或含 `summary.json`、`predictions.csv` 的目录。固定三个候选时，Top-3 衡量候选覆盖，Top-1 衡量排序后的第一候选。保存的旧报告仍可回放，文件完整性和样本对应关系照常校验。

## 独立数据

按 `calibration/semantic.tsv` 和 `calibration/scenarios.json` 的字段创建新数据，先由独立人员审核。使用 `python -m scripts.run_eval_calibration freeze --help` 查看冻结参数。冻结后可使用对应脚本的 `--frozen-manifest` 参数运行。
