# Transformer Hawkes Process

Source code for [Transformer Hawkes Process (ICML 2020)](https://arxiv.org/abs/2002.09291).

## THP-HWS-FFN 连续学习

在 `THP-HWS-FFN` 目录运行。项目自带 `data/hm_continual_v2`，无需下载其他数据或转换成 PKL。
`bash run.sh --cl` 优先使用 `PYTHON` 指定的解释器，其次使用项目的 `.venv/bin/python`，最后使用 `python3`。新机器可用 `python3 -m pip install -r requirements.txt` 安装依赖。建议 Python 3.12。

```bash
# 快速检查全部 10 个任务
bash run.sh --cl --smoke --rank 4 --passes 1

# 完整训练 rank 8，自动选择 CUDA 或 CPU
bash run.sh --cl --rank 8

# 查看参数
bash run.sh --cl --help
```

`--smoke` 用每个任务的前 4 条训练流，每份验证、测试和 anchor 文件各取第 1 条，预训练 2 轮，宽度 32、1 层、2 头、4 个槽。结果仅用于调试，按秩写入 `runs/smoke/rank_<r>/`。正式运行默认预训练 30 轮，宽度 128、FFN 隐藏维度 512、4 层、4 头、16 个槽，不启用 LSTM。用 `--device cpu` 或 `--device cuda` 指定设备。

### 选择投影秩

新训练需要显式指定 rank。单个 rank 用 `--rank`，多个 rank 用 `--ranks` 或重复传入 `--rank`。脚本按命令中的顺序运行。

```bash
bash run.sh --cl --rank 8
bash run.sh --cl --ranks 8 2 16
bash run.sh --cl --rank 4 --rank 6 --out runs/exp2
```

正式训练时，`run.sh --cl` 对所有 rank 固定使用 `d_model=128` 和 `d_inner=512`，每个 rank 默认写入 `runs/dmodel_128/rank_<r>/`。指定 `--out` 时，多个 rank 或以 `dmodel_128` 结尾的目录会创建 `rank_<r>/` 子目录，其他单 rank 实验直接使用给出的目录。

`--projector-rank` 和 `--rank` 等价。秩 r 为 1 到 `--width` 之间的整数。直接运行 `Continual.py` 时正式配置默认 8，`--smoke` 默认 4。U、V 各有 r 列，工作记忆核心为 r × r。正式续训时会校验检查点宽度，拒绝误用其他维度的权重。只读评估仍可使用原宽度加载旧实验。更换秩时请新开实验并指定新输出目录。

### 数据与更新

- 根据 `benchmark_manifest.json` 依次读取任务。每行 CSV 是一条独立流，原始类型 0–7 进入模型时映射为 1–8。可用 `--data` 指向另一个 CL-core-v2 数据目录。
- Task 00 用 train 预训练因果 THP，按 val NLL 选择主干并冻结。按文件顺序将 train 对半分，前半校准末层 FFN 的低秩基、预热记忆，后半训练控制器一遍。之后固定控制器。
- Task 01–09 沿用上个任务的最佳状态，按 train 的文件顺序分批执行 Wake，默认每批 16 条流。默认每个任务训练 50 轮（`--passes 50`），每轮按原顺序完整遍历一次训练集。每轮结束后验证，跑满 50 轮后恢复验证 NLL 最低的状态再进入下一任务。
- val 仅用于选取检查点。每个任务完成后只读评估已见任务的 test 和全部固定 anchors。预测使用历史窗口、层级路由和持久记忆，工作记忆与梯度 EMA 置零。默认窗口为 16，写入验证长度为 4。此入口运行主任务序列，不额外运行 K-shot 和对照实验。

### 批量训练

```bash
# 单个秩，16 条流并行
bash run.sh --cl --rank 8 --batch-size 16 --out runs/batch16/rank_8

# 依次运行 rank 4 和 8，每批 32 条流
bash run.sh --cl --ranks 4 8 --batch-size 32 --out runs/batch32
```

同一批次的流在时间轴上因果更新，共享批次开始时的持久记忆。每个任务 128 条流时，批大小 16 对应每轮 8 次整合。批大小改变共享记忆写入与整合的频率，因此不同批大小的训练轨迹可能不同。使用 `--batch-size 1` 可保留原逐流训练方式。

1. `encode_before_projection` 按滑动窗口编码每个前缀，默认最多 16 个已观测事件。`apply_memory` 让查询和自适应预测复用最后一层注意力、W1 和 GELU 的计算结果。只缓存与记忆无关的特征。
2. `BatchWakeState` 在每批开始时建立形状为 `[B,r,r]` 的工作记忆与梯度 EMA。每条流独立维护统计量、有效步数、检索权重和候选记录。每个时间步用有效损失之和计算一次梯度，在每行内归一化。填充行不更新状态。检查点仍保留原来的二维 `C_wm`。
3. 每次层级分裂同时路由匹配的行。检索按各行的叶节点过滤槽位，始终保留空槽。语义记忆、情节记忆、树结构与槽位统计由所有流共享。
4. 并行拟合窗口候选，使用其后的验证事件比较候选、语义与检索结果。批末按文件顺序和窗口顺序检查当前槽位、处理延迟验证、创建或合并，再执行一次 Light Sleep 和 Deep Sleep。同批预测看不到其他流刚产生的写入。

同一任务的各轮复用冻结主干的因果窗口特征，重新计算检索结果和损失。验证、测试和 anchors 使用批量窗口评估，忽略填充位置。有效转移数和训练批数分别见 `train.transitions` 和 `train.batches`。续跑时可以显式指定 `--batch-size`。旧版检查点里的批大小原本只控制离线训练，新版也用于 Task 01–09。

### 输出与续跑

`metrics.json` 按任务记录 `tests`、`anchors`、LL、NLL、准确率、MAE、RMSE、反向迁移 `bwt_ll` 和遗忘 `signed_forgetting_ll`。后续任务的 `train.online_nll` 取每次更新前的预测。
`checkpoint/task_XX_best.pt` 和 `task_XX_last.pt` 包含主干、校准基、记忆槽、层级结构、控制器、配置和先前任务的评估记录。只在任务边界恢复，继续训练使用 best。下列三条命令可依次执行。

```bash
bash run.sh --cl --rank 8 --until 1 --out runs/part
bash run.sh --cl --resume runs/part/checkpoint/task_01_best.pt
bash run.sh --cl --resume runs/part/checkpoint/task_09_best.pt --eval-only
```

续跑继承检查点配置，默认写回原实验目录。若已有后续检查点，或要重跑实验，请用 `--out` 指定新的目录。相对路径均从脚本所在目录解析。使用 `python3 -m unittest test_continual -v` 检查读入、续跑和只读评估。

## Single-task training with PKL data

### Dependencies
* The WS-FFN path was tested with Python 3.12 and PyTorch 2.7 on CPU.
* [Anaconda](https://www.anaconda.com/) contains all the required packages.
* Use a modern [PyTorch](https://pytorch.org/) release with `torch.linalg.eigh`.

### Instructions
1. Put the data folder inside the root folder, modify the **data** entry in **run.sh** accordingly. The datasets are available [here](https://drive.google.com/drive/folders/0BwqmV0EcoUc8UklIR1BKV25YR1U?resourcekey=0-OrlU87jyc1m-dVMmY5aC4w&usp=sharing).
2. **bash run.sh --single** to run the code.

### WS-FFN calibration

Pretrain with `python3 Main.py -data data/data_so/fold1/ -causal -d_rnn 0 -save thp.pt`.
This uses next-event NLL, evaluates on dev, and sends the last FFN directly
to the prediction heads. For a recurrent checkpoint, match its original
`d_rnn` (the CLI default is 256). Each sequence in
`calibration_data` is one window in the original training data format.
Use a calibration split that excludes future evaluation events.

```python
import torch
import Utils
from preprocess.Dataset import get_dataloader
from transformer.Models import Transformer

model = Transformer(num_types, d_model=64, d_rnn=0, d_inner=128, d_k=16, d_v=16)
model.load_state_dict(torch.load("thp.pt", map_location="cpu", weights_only=True))
windows = get_dataloader(calibration_data, batch_size=1, shuffle=False)
memory = Utils.calibrate_memory(model, windows, rank=8, slots=16, causal=True)
```

### Offline controller learning

Use earlier training streams to populate the bank and later training streams
to teach the controllers. Keep the splits chronological and disjoint.
`warmup_pairs` and `train_pairs` contain unpadded (times, marks) pairs with
1-based marks. Reserve `streams` for online evaluation.

```python
from transformer.Wake import WakeController
from transformer.Sleep import LightSleep, DeepSleep
from transformer.Learning import train_controllers

torch.manual_seed(42)
wake = WakeController(model, window=16, validation=4)
sleep = LightSleep()
for times, marks in warmup_pairs:
    for time, mark in zip(times, marks):
        wake.step(time, mark)
    wake.reset_stream()
history = train_controllers(wake, sleep, train_pairs, horizon=8)
```

One call runs one offline pass, then freezes the controllers. The first-order
unroll stops higher derivatives through event gradients and truncates working
memory every `horizon` updates. The training bank stays fixed. Retrieval and
sleep need occupied slots. Write targets need at least
`window + 3 * validation + 1` events per sequence (29 with these settings).
Isolated action trials score the same subsequent events. Only available losses
appear in each history entry. Check for `future`, `write` and `sleep`.

### Online Wake, Light Sleep and optional Deep Sleep

```python
deep = DeepSleep()
for sequence in streams:
    for event in sequence:
        result = wake.step(event["time_since_start"], event["type_event"] + 1)
        if result is not None:
            print(result["nll"].item(), result["weights"][0].item(), result["action"])
    wake.reset_stream()  # End of an independent stream. Drop unverified candidates.
    report = sleep(wake)
    split = deep(wake)  # Omit this call to keep the flat architecture.
    print(report["status"], split["status"])
```

Use the original dataset's zero-based marks with the +1 above. Already encoded
marks are 1-based. Skip padding. The first event seeds history. Each later call
returns the pre-update logits, gap, NLL and retrieval weights (null first).
`wake.predict()` can also be called before the next event arrives. Leave the
model in calibration mode and let `step` update working memory directly.

The causal path integrates all event types with 32 fixed midpoints. Each
prediction recomputes the observed window, so no cached attention or recurrent
state survives a weight change. The next observation is scored before any
memory update. Use the same causal NLL for a frozen baseline. Omitting
`-causal` preserves the original pretraining likelihood and test reporting.

Every free window boundary starts a four-step residual fit. The next validation
events determine utility. A deferred candidate gets one more validation block.
Each occupied slot retains one short replay window. Optional semantic anchors
can be passed as `semantic_anchors`. Reset between independent streams to clear
pending work, history and working memory while preserving the episodic bank.
Save both `wake.state_dict()` and `sleep.state_dict()` at stream boundaries.
The Wake state includes the backbone, bases, slots, branch routing and policy
weights. Recreate the same architecture before loading and keep the policies
frozen for evaluation. The context MLP starts randomly initialized.

Call `sleep(wake)` at a stream boundary or after a completed write. It returns
`empty` for an empty bank and `pending` while a Wake candidate awaits validation.
Each pass clusters occupied slots by key and residual similarity. It tests
one gated shift per group, halving failed steps up to three times. It commits
at most one shift and subtracts it from every occupied slot. With fixed routing
the effective core changes by the null weight times that shift.

For independent verification, pass `semantic_anchors=[(times, marks), ...]`
to `WakeController`. Use held-out, already observed, unpadded 1-D windows with
1-based marks. Supply these windows again when restoring a checkpoint.
Without them, semantic gain is measured on the episodic replay windows only.
Inspect `report["trials"]` after a committed or rejected pass. Acceptance requires
positive semantic-only NLL gain (`G_sem`), mean retrieval NLL increase (`D_ret`)
at most `eps_ret`, and worst per-window semantic NLL increase (`D_max`) at most
`eps_forget`. Both tolerances default to 0.001 per event. Rejected trials leave
the live memories unchanged.

Deep Sleep tests candidate leaves and accepts at most one binary split per
pass. A low-coherence leaf needs two more coherent groups with positive
utility and at least two slots each. Residuals seed the partition. Context
keys determine the actual routes. Both children must improve semantic replay,
the mean gain must exceed the parameter cost, and retrieval degradation must
stay within tolerance. Accepted children subtract their semantic increment
from their own slots. Prediction sums the shared root, all increments on the
selected path, leaf-local retrieval and working memory. Tree changes are discrete.

### Note
* Training runs on a single CUDA device when available and otherwise on CPU.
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
