# Transformer Hawkes Process

Source code for [Transformer Hawkes Process (ICML 2020)](https://arxiv.org/abs/2002.09291).

## 持续学习基线 THP-CL

在本目录执行。CL 入口使用 Python 3.10+、PyTorch 2.6+ 和 NumPy，默认读取相邻目录
`../WS-THP-RES/data/hm_continual_v2`。可用 `--data` 指向包含
`benchmark_manifest.json` 的 CL-core-v2 数据目录。THP 独立运行，不导入 WS 模型。
下面的原作者说明适用于旧的单任务入口。

```bash
# CPU 完整实验
bash run.sh --cl --device cpu --out runs/thp-cl

# 只做短流程检查
bash run.sh --cl --device cpu --epochs 1 --passes 1 --until 1 --width 32 --heads 2 --layers 1 --out runs/quick

# 分段运行、续训和只读评估
bash run.sh --cl --device cpu --until 4 --out runs/part
bash run.sh --cl --device cpu --resume runs/part/checkpoint/task_04_best.pt --out runs/part
bash run.sh --cl --device cpu --resume runs/part/checkpoint/task_09_best.pt --eval-only

python3 -m unittest discover -s tests -v
```

- 默认使用 4 层、4 头、宽度 256、FFN 1024 的原版 THP，关闭可选 LSTM，与 WS-THP-RES 的 THP 主干一致。种子为 42。CUDA 可用时可指定 `--device cuda`，可选 `--bf16` 仅用于离线前向。
- Task 00 训练 30 轮，batch size 16，Adam 学习率 1e-4，每 10 轮减半。目标为因果 NLL、类型交叉熵（标签平滑 0.1）与时间间隔平方误差除以 100 三者之和。CL 入口沿用 WS-THP-RES 的 32 点中点积分，对全部类型求和，只统计非填充的下一事件转移。原版单任务损失保留在 `Utils.py`。
- Task 01–09 从上一任务验证 NLL 最低的权重开始。默认每个任务训练 50 轮（`--passes 50`），每轮按文件顺序逐流遍历一次，每条流独立重置历史。每轮结束后验证，跑满 50 轮后恢复验证 NLL 最低的权重再进入下一任务。每次只输入已观测前缀，记录下一事件的更新前 NLL，再用该次 NLL 对主干和强度头做一步无动量 SGD。默认 `--online-lr 1e-4`，梯度范数上限 1，关闭 dropout。类型和时间预测头不直接接收在线梯度。无经验回放、WSRB 或 Wake/Sleep。更改 `--passes` 会改变数据曝光次数。逐事件重算前缀和反向传播可能较慢。
- 仅使用 train 更新，val 选择权重。任务结束后只读评估所有已见 test 和全部 8 组 anchors。每个任务的 `checkpoint/task_XX_best.pt` 和 `task_XX_last.pt` 保存权重、配置和历史。跨任务续训使用 best 文件及其中的配置，数据须保持不变。新实验使用不同的输出目录。
- `metrics.json` 每行记录一个任务阶段的结果。在线训练的 `train.online_nll` 与只读测试分开。令 R[t,i] 为阶段 t 的 tests[i].ll，BWT 为对 i < t 平均 R[t,i] − R[i,i]，有符号遗忘为平均 max(R[j,i], i ≤ j < t) − R[t,i]。持久 anchor 均值只覆盖已见的持久规律。

# Run the code

### Dependencies
* Python 3.7.
* [Anaconda](https://www.anaconda.com/) contains all the required packages.
* [PyTorch](https://pytorch.org/) version 1.4.0.

### Instructions
1. Put the data folder inside the root folder, modify the **data** entry in **run.sh** accordingly. The datasets are available [here](https://drive.google.com/drive/folders/0BwqmV0EcoUc8UklIR1BKV25YR1U?resourcekey=0-OrlU87jyc1m-dVMmY5aC4w&usp=sharing).
2. **bash run.sh** to run the code.

### Note
* Right now the code only supports single GPU training, but an extension to support multiple GPUs should be easy.
* The reported event time prediction RMSE and the time stamps provided in the datasets are not of the same unit, i.e., the provided time stamps can be in minutes, but the reported results are in hours.
* There are several factors that can be changed, beside the ones in **run.sh**:
  * In **Main.py**, function **train\_epoch**, the event time prediction squared error needs to be properly scaled to stabilize training. In the meantime, also scale the **diff** variable in function **time\_loss** in **Utils.py**.
  * In **Utils.py**, function **log_likelihood**, users can select whether to use numerical integration or Monte Carlo integration.
  * In **transformer/Models.py**, class **Transformer**, there is an optional recurrent layer. This  is inspired by the fact that additional recurrent layers can better capture the sequential context, as suggested in [this paper](https://arxiv.org/pdf/1904.09408.pdf). In reality, this may or may not help, depending on the dataset.

# Reference

Please cite the following paper if you use this code.

```
@article{zuo2020transformer,
  title={Transformer Hawkes Process},
  author={Zuo, Simiao and Jiang, Haoming and Li, Zichong and Zhao, Tuo and Zha, Hongyuan},
  journal={arXiv preprint arXiv:2002.09291},
  year={2020}
}
```
