# DDA4220

本项目在 CL-core-v2 合成 Hawkes 事件流上比较三种 Transformer Hawkes Process 持续学习方法。

| 模型 | 更新方式 | 默认隐藏维度 | 投影秩 |
| --- | --- | ---: | ---: |
| [THP](Transformer-Hawkes-Process/README.md) | 顺序微调主干和强度头 | 256 | 无 |
| [WS-THP-RES](WS-THP-RES/README.md) | 低秩残差、检索与记忆整合 | 256 | 命令行指定 |
| [THP-HWS-FFN](THP-HWS-FFN/README.md) | 分层记忆与 Wake/Sleep 控制器 | 64 | 命令行指定 |

## 运行实验

建议使用 Python 3.12。在仓库根目录安装三个模型的共同依赖，然后选择一条训练命令运行。

```bash
python3 -m pip install -r WS-THP-RES/requirements.txt

bash Transformer-Hawkes-Process/run.sh --cl --device cpu
bash WS-THP-RES/run.sh --cl --device cpu --rank 8
bash THP-HWS-FFN/run.sh --cl --device cpu --ranks 4 8
```

Task 00 默认预训练 THP 主干 30 轮，两个记忆模型还会执行各自的初始化。Task 01–09 各训练 50 轮，按验证集 NLL 选择最优检查点，依次传给下一任务。结果写入各模型目录下的 `runs/`。

三个模型都支持 `--width` 和 `--passes`。两个记忆模型需要在命令中指定 rank。用 `--rank 8` 跑单个 rank，或用 `--ranks 4 8` 依次跑指定的 rank。结果默认分别保存在各模型的 `runs/rank_<r>/` 下。比较相同主干宽度时，可给三个模型都传入 `--width 256`。重复实验请使用新的 `--out` 目录。

## 数据和来源

仓库包含 [CL-core-v2 的任务和评估数据](WS-THP-RES/data/hm_continual_v2/README.md)。THP 默认读取 WS-THP-RES 的数据目录，THP-HWS-FFN 使用内容相同的本地副本。训练无需下载额外数据。

原始 THP 代码来自 [Simiao Zuo 等人的 Transformer Hawkes Process](https://github.com/SimiaoZuo/Transformer-Hawkes-Process/tree/9f2e563909c538302733f048131ae8c535ce02ec)。各模型目录保留了原始许可证。
