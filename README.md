# DDA4220

本项目在 CL-core-v2 合成 Hawkes 事件流上比较三种 Transformer Hawkes Process 持续学习方法。

| 模型 | 更新方式 | 默认隐藏维度 | 投影秩 |
| --- | --- | ---: | ---: |
| [THP](Transformer-Hawkes-Process/README.md) | 顺序微调主干和强度头 | 128 | 无 |
| [WS-THP-RES](WS-THP-RES/README.md) | 低秩残差、检索与记忆整合 | 128 | 命令行指定 |
| [THP-HWS-FFN](THP-HWS-FFN/README.md) | 分层记忆与 Wake/Sleep 控制器 | 128 | 命令行指定 |

## 运行实验

建议使用 Python 3.12。在仓库根目录安装三个模型的共同依赖，然后选择一条训练命令运行。

```bash
python3 -m pip install -r WS-THP-RES/requirements.txt

bash Transformer-Hawkes-Process/run.sh --cl --device cpu
bash WS-THP-RES/run.sh --cl --device cpu --rank 8
bash THP-HWS-FFN/run.sh --cl --device cpu --ranks 4 8
```

Task 00 默认预训练 THP 主干 30 轮，两个记忆模型还会执行各自的初始化。Task 01–09 各训练 50 轮，按验证集 NLL 选择最优检查点，依次传给下一任务。结果写入各模型目录下的 `runs/`。

三个模型正式 CL 训练默认使用 `d_model=128`、`d_inner=512`。FFN 的 `run.sh --cl` 正式训练对所有 rank 固定使用这一配置。两个记忆模型需要在命令中指定 rank。用 `--rank 8` 跑单个 rank，或用 `--ranks 4 8` 依次跑指定的 rank。RES 默认写入 `runs/rank_<r>/`，FFN 默认写入 `runs/dmodel_128/rank_<r>/`。重复实验请使用新的 `--out` 目录。

## RES 和 FFN 的持续学习评测

在仓库根目录运行 `Evaluation.evaluate_project_cl`，将 `--run` 指向已有实验目录。

```bash
python3 -m Evaluation.evaluate_project_cl --model res --run WS-THP-RES/runs/rank_8
python3 -m Evaluation.evaluate_project_cl --model ffn --run THP-HWS-FFN/runs/dmodel_128/rank_2 --intensity
```

评测依次读取 `checkpoint/task_XX_best.pt`，冻结模型，在已见任务的测试集和固定 anchors 上打分。结果默认保存到实验目录的 `evaluation/`，可用 `--out` 指定新目录，或用 `--until` 指定最后一个任务。自定义训练数据用 `--data` 指定原始 benchmark 目录。

- `continual_summary.csv` 包含 HM_Eva 口径的 CL-NLL、平均遗忘和 BWT。明细见 `sequence_metrics.csv`、`frozen_anchor_matrix.csv` 和 `task_boundaries.csv`。
- `--intensity` 使用 benchmark 的 ground truth 计算原生条件强度 NISE，结果见 `intensity_summary.csv`。没有 scratch 或 K-shot 记录时，相关 FWT 和 adaptation AUC 留空。

## 数据和来源

仓库包含 [CL-core-v2 的任务和评估数据](WS-THP-RES/data/hm_continual_v2/README.md)。THP 默认读取 WS-THP-RES 的数据目录，THP-HWS-FFN 使用内容相同的本地副本。训练无需下载额外数据。

原始 THP 代码来自 [Simiao Zuo 等人的 Transformer Hawkes Process](https://github.com/SimiaoZuo/Transformer-Hawkes-Process/tree/9f2e563909c538302733f048131ae8c535ce02ec)。各模型目录保留了原始许可证。
