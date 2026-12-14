# WS-THP-RES · Wake、Light Sleep 与 Deep Sleep

基于 [Transformer Hawkes Process](https://github.com/SimiaoZuo/Transformer-Hawkes-Process) 的 `9f2e563`。本版只改最后一层 Encoder 的 post-LN FFN。保留逐层时间编码、因果多头注意力、原 FFN 的两个线性层和 LayerNorm，以及强度、类型、时间预测头。默认关闭 LSTM，可通过 `-d_rnn` 指定隐藏维度。

## CL-core-v2 连续学习

在项目根目录使用 Python 3.10 或以上版本，以及与服务器匹配的 CUDA 版 PyTorch。已在 Python 3.12 和 PyTorch 2.7.1 的 CPU 环境做端到端验证。以下命令在 GPU 服务器上运行。显式传入 `--device cuda` 时，CUDA 不可用会报错，不会退回 CPU。

```bash
python3 -m pip install -r requirements.txt
python3 -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'
python3 -m unittest discover -s tests -v
bash run.sh --cl --device cuda --bf16 --rank 8
```

不使用混合精度时去掉 `--bf16`。默认在第一张可见 GPU 上运行。BF16 仅用于 Task 00 离线训练的前向计算。强度头似然、损失、模型权重、在线更新和等价性检查保留 FP32，部分统计量用 FP64 归约。Wake 合并门控、梯度、预测和有限性检查的标量回传，Light Sleep 合并效用和等价性检查的回传。逐事件因果更新仍保留路由决策和必要的同步。

### 选择投影秩

CL 默认使用 `d_model=128`、`d_inner=512`、4 层、4 头。新训练需要显式指定 rank。单个 rank 用 `--rank`，多个 rank 用 `--ranks` 或重复传入 `--rank`。脚本按命令中的顺序运行。

```bash
bash run.sh --cl --rank 8
bash run.sh --cl --ranks 8 2 16
bash run.sh --cl --rank 4 --rank 6 --out runs/exp2
```

默认每个 rank 写入 `runs/rank_<r>/`，其中包含 `metrics.json`、`checkpoint/` 和 `train.log`。指定 `--out` 时，单个 rank 使用给出的目录，多个 rank 各自在该目录下创建 `rank_<r>/`。

`--projector-rank` 和 `--rank` 等价。秩 r 为 1 到 `--width` 之间的整数。直接运行 `Continual.py` 时默认 16。共享投影 A 输出 r 维特征，S 和每个槽的 E、P 矩阵形状为 d_model × r。续训和只读评估会自动使用检查点中的秩。更换秩时请新开实验并指定新输出目录。

### 训练与划分

默认读取 `data/hm_continual_v2/benchmark_manifest.json`，也可用 `--data` 指定包含该文件的目录。任务顺序、文件路径和类型数取自清单。每行 CSV 为一条独立流，时间保留原始起点，类型由 0–7 映射到 1–8，0 留给 padding。`Main.py` 和 `Online.py` 也支持把 `-data` 指向单个任务目录，例如 `data/hm_continual_v2/task_00`。其中 dev 对应 val.csv，原 PKL 入口仍可用。

1. Task 00 是离线初始化阶段。仅用本任务的 train.csv 训练 THP，恢复验证 NLL 最低的主干并冻结，用同一训练集初始化键并训练 WSRB。默认两阶段各 30 轮，使用 `--epochs` 修改。
2. Task 01–09 从上一任务的最佳持久状态开始。按文件顺序分批读取 train.csv，冻结主干，通过 Wake、Light Sleep 和 Deep Sleep 更新记忆。默认每个任务训练 50 轮（`--passes 50`），每轮按原顺序完整遍历一次训练集。每轮结束后验证，跑满 50 轮后恢复验证 NLL 最低的状态再进入下一任务。
3. 每轮或每遍仅用 val.csv 选择最低 NLL。任务完成后，恢复最佳状态，再只读评估所有已见任务的 test.csv 和全部 8 组固定 anchors。测试、验证与固定 anchors 都不更新参数或写入回放。训练回放和 benchmark 中的 anchors 分开管理。默认流程不训练对照组，不计算额外的 K-shot 曲线。

### Task 01–09 的批量 Wake

默认 `--batch-size 16`。例如在项目根目录执行 `bash run.sh --cl --rank 8 --batch-size 32`，每批最多并行处理 32 条序列。传入 `--batch-size 1` 可用原来的单流 KV Cache 路径做对照。续训时默认沿用检查点的批大小，显式传参可以覆盖它。

- 按任务缓存冻结主干的完整因果前缀、FFN 特征和软路由，供多轮训练和 Deep Sleep 回放复用。缓存只覆盖当前任务的训练集，显存占用随该任务的总填充长度增加。S、E 和临时 P 始终读取当前值。
- 同一序列按事件顺序更新。每个时间步对有效行的损失求和，一次求导得到每行激活槽的梯度。所有槽都参与软检索。每行有独立的 P、均值、方差、门控和梯度裁剪。最后一个事件没有预测目标，结束的行不再更新或计数。
- 切槽、周期到达或序列结束时触发 Light Sleep。同一步先完成全部有效行的预测和更新，再按行序验证并写入共享 E。成功写入只扣减提交行的 P，下一步所有行都能读到新的 E。每批结束执行一次 Deep Sleep。批大小会改变共享记忆的写入时机，比较实验时请保持一致。

### 检查点与恢复

`--until` 指定最后执行的任务编号（含）。以下例子分两次跑完整流程，最后一条命令只读评估。

```bash
bash run.sh --cl --device cuda --bf16 --rank 16 --out runs/part --until 4
bash run.sh --cl --device cuda --out runs/part --resume runs/part/checkpoint/task_04_best.pt
bash run.sh --cl --device cuda --resume runs/part/checkpoint/task_09_best.pt --eval-only
```

每个任务保存 `checkpoint/task_XX_best.pt` 与 `checkpoint/task_XX_last.pt`。恢复以任务边界为单位，使用已完成任务的 best 文件，继承其配置、模型、累计槽计数、训练回放和先前评估历史。临时 P、KV 和未结束的流不跨任务保存。last 可用于只读评估。若中途停止且输出目录已有后续任务文件，从上一个完整任务的 best 恢复到新 `--out` 目录。恢复时比较清单摘要。请保持对应 CSV 不变。

每个任务更新 `metrics.json`。第 t 行的 `tests[i]` 为完成 t 后在任务 i 上的只读结果，含按有效转移汇总的 LL、NLL、MAE、RMSE 和类型准确率。`anchors` 保留各组明细，`seen_persistent_anchor_ll` 仅平均已见持久规律，排除 X_transient。在线训练的 `train.online_nll` 按更新前的预测计算，与测试 NLL 分列。

记 R[t,i] 为对应的测试 LL。下列指标按此前任务等权平均，Task 00 两项均为 null。

- `bwt_ll` 为 R[t,i] − R[i,i] 的平均值，正值表示旧任务改善。
- `signed_forgetting_ll` 为 max(R[j,i], i ≤ j < t) − R[t,i] 的平均值，允许负值。

在 CPU 上快速检查全部任务可使用小模型。该命令用于验证流程，不能作为正式实验结果。

```bash
bash run.sh --cl --device cpu --epochs 2 --passes 1 --width 32 --heads 2 --layers 1 --rank 4 --slots 3 --batch-size 32 --out runs/smoke
```

## 残差与检索

`transformer/WSRB.py` 中，x 是最后一层注意力残差经过 LayerNorm 后的表示。省略 dropout 时，各项为

```text
u_i = GELU(W1 x_i + b1)
v_i = A u_i
z_i = (1 - rho) x_i + rho z_(i-1)
q_i = normalize(z_i)
pi_i = softmax([fallback_logit, cosine(q_i, c_1) / temperature, ..., cosine(q_i, c_M) / temperature])
a_i = argmax(pi_i)
F_sem = W2 u_i + b2 + S v_i
F_epi = sum_m pi_im E_m v_i                 (m = 0 ... M)
F_work = sum_m pi_im P_(stream,m) v_i       (m = 0 ... M)
h_i = LayerNorm(x_i + F_sem + F_epi + F_work)
```

所有分支共享低秩投影 A。S、E 和 P 均从零开始，初始有效位置输出与原 THP 一致。原 FFN 的两次 dropout 分别作用于共享隐藏特征和合并后的残差。EMA 从零开始，跳过 padding。打分使用归一化向量，递推使用未归一化的 z。槽 0 通过可学习的标量 logit 参与竞争，拥有自己的 E₀。E 和 P 使用完全相同的检索概率读取全部槽，包括 fallback。获胜槽 a_i 只决定本次梯度更新、写回归属和使用计数。

| 选项 | 默认值 | 作用 |
| --- | ---: | --- |
| `-d_model` / `-d_inner_hid` | 256 / 1024 | 主干与 FFN 维度 |
| `-rank` | 16 | 共享投影维度 |
| `-slots` | 8 | 上下文槽数量，另加一个 fallback |
| `-rho` | 0.9 | 上一步 EMA 的权重 |
| `-temperature` | 0.1 | 余弦检索温度 |
| `-fallback_logit` | 0 | fallback 初始分数 |
| `-key_samples` | 8192 | 初始化键的有效训练事件上限，设为 0 使用随机单位向量 |

## 单任务训练与复现

使用 Python 3.12、PyTorch 2.7.1、NumPy 和 tqdm 在 CPU 验证。可用 CUDA 时自动使用 CUDA。单任务示例使用原 THP 的可信 pickle 数据，目录中需要 `train.pkl` 和 `dev.pkl`。每个文件含 `dim_process` 及同名 split。每条流由包含 `time_since_start`、`time_since_last_event`、从 0 开始的 `type_event` 的事件组成。加载后类型从 1 开始，0 为 padding。

在项目目录下执行完整流程。脚本依次运行原版 THP 预训练、WSRB 离线训练和在线三阶段评估。每个训练阶段默认 30 轮，在线阶段按文件顺序处理 dev。正式测试用 `SPLIT=test` 并提供 `test.pkl`。

```bash
bash run.sh data/data_so/fold1
```

已经有第二版离线权重时，用 `CHECKPOINT=ws-thp.pt bash run.sh data/data_so/fold1` 跳过训练。脚本会在项目目录中写入同名日志和输出权重。也可单独运行两个离线阶段

```bash
python3 Main.py -data data/data_so/fold1 -causal -baseline -save thp.pt -log thp.log
python3 Main.py -data data/data_so/fold1 -causal -pretrained thp.pt -rank 16 -slots 8 -save ws-thp.pt -log ws-thp.log
```

第一步训练原 THP。第二步严格加载同结构原版权重，冻结主干、原 FFN、LayerNorm 和预测头，仅训练 A、S、E 和 fallback logit。默认新增 57,345 个可训练参数。只用训练集有效事件的 EMA 查询做球面 K-means，无需 regime 标签。键和计数随权重保存，计数从聚类分配数开始，训练时按有效事件的获胜槽累加。验证时只读。上下文不足时减小槽数或增加训练样本。

两个阶段均使用 dev 验证并保存最后一轮权重。基线、WSRB 和在线评估统一按历史预测下一事件，对全部类型强度做中点积分，忽略无效转移。`-causal` 作为兼容选项保留。旧实验中使用同位置似然的结果不能与本版直接比较。省略 `-baseline` 和 `-pretrained` 会从头联合训练主干与 WSRB。联合训练期间编码器可能漂移，固定的 K-means 键可能失配。建议使用上面的两阶段流程，先冻结预训练主干再初始化键。当前使用固定数量的槽，不动态增删键。已有原版权重时，保持主干维度、层数和 LSTM 配置与检查点一致。

## 检索和 Working Memory 接口

```python
import torch
from transformer.Models import Transformer
from transformer.WSRB import WorkingMemory

# num_types 和主干维度与训练配置一致
model = Transformer(num_types=num_types, d_rnn=0, rank=16, slots=8)
model.load_state_dict(torch.load("ws-thp.pt", map_location="cpu", weights_only=True))
model.eval()
block = model.encoder.layer_stack[-1].pos_ffn
working = WorkingMemory(block, batch_size=marks.size(0))
with torch.no_grad():
    hidden, (types, gaps), read = model(marks, times, working=working, return_memory=True)
    rows = torch.arange(len(marks), device=marks.device)
    last = marks.ne(0).sum(1) - 1
    active = read.active[rows, last]
    probabilities = read.weights[rows, last]
```

`marks` 和 `times` 是右侧补零、每行至少一个事件的完整历史前缀。默认前向仍返回两项。打开 `return_memory` 可读取查询、概率、获胜槽、低秩特征和三个分支的输出。padding 的槽号为 -1，概率为零。

每个流独立保存各槽的 P。切换时旧槽保留，新槽首次读取为零。得到反馈和新的矩阵后，用 `working.write(active, new_P)` 写入，形状为 `[B,d,r]`，-1 跳过。新流应新建缓存。缓存不会自动保存到模型权重。在线重算前缀时只取最后有效位置的预测，保留此前已经给出的预测。模型不会在 forward 中根据目标自动写入 P。

## 在线运行与消融

已有离线模型时直接运行以下命令。权重维度自动推断，注意力头数需与训练时一致，默认 4。

```bash
python3 Online.py -data data/data_so/fold1 -checkpoint ws-thp.pt -mode full \
    -split dev -n_head 4 -interval 16 -fraction 0.5 -rate 0.5 \
    -log online.jsonl -save ws-consolidated.pt
```

| 模式 | 参数变化 |
|---|---|
| `frozen` | 使用原始 THP 或 WS-THP，预测权重不变 |
| `wake` | 仅当前流的工作记忆 P 更新 |
| `light` | 增加 P 到 E 的写回 |
| `full` | 增加 E 到 S 的共享分量整合，默认模式 |

消融时从同一份离线权重重新加载，保持数据顺序固定，为每个模式使用独立日志。原始 THP 对照用 `-mode frozen -checkpoint thp.pt`。dev 写回后的权重不应作为独立 test 对照的起点。

### Wake

首个事件只建立历史。每次收到新事件，先用已发出的预测计算 marked TPP NLL，再更新当时获胜槽的 P。最后处理新事件，发布下一次预测。缓存每一层的 K/V、查询 EMA 和可选 LSTM 状态，历史位置不会因后续写回而被重算。控制器冻结传入的模型并关闭 dropout。请在普通 PyTorch 环境或 `torch.no_grad()` 中调用，不能使用 `torch.inference_mode()`。

```text
logits_i = linear(h_i)
lambda_k(t) = softplus_beta(logits_i[k] + alpha * (t - t_i) / (t_i + 1))
NLL = -log lambda_target(t_next) + integral(sum_k lambda_k(t), t_i, t_next)
z = (NLL - mean_previous) / (sqrt(variance_previous) + 1e-6)
gate = sigmoid(gamma * z + bias)
loss = NLL + l2 / 2 * ||P||_F^2
P_new = P - lr * gate * clip_by_norm(grad_P(loss))
```

初次 surprise 取 0，初始方差取 1。门控只使用此前的 NLL 均值和方差，最后才把本次 NLL 纳入 EMA。默认学习率 0.01、EMA 衰减 0.95、gamma 1、bias 0、梯度范数上限 1、L2 系数 0.0001、中点积分 32 个采样点。在线损失不加入类型和时间辅助项。

### Light Sleep

每 16 次有反馈的转移、切槽前或流结束时，对刚发出预测的槽 a 尝试一次写回。多个条件同时满足时只触发一次。

**按时间分开构建与验证。** 对该槽自上次检查以来保留的 n 条反馈，默认取最后 `min(4, max(1, n // 2))` 条做验证。例子中如果有 16 条反馈，就用第 12 条更新后的 P 作为候选快照，在第 13 到 16 条上验证。Wake 仍按时处理全部反馈。每条预测保存发出时的 P，候选只取验证窗口第一条预测的快照，验证反馈不会进入这次候选。单条反馈可以验证上次访问留下的 P。若首次访问只有一条反馈，快照为零，拒绝写入并保留 Wake 更新。

**转移与等价性。** 设 `delta = fraction * P_snapshot`，默认 fraction 为 0.5。尝试 `E[a] += delta` 和 `P_current[a] -= delta`，因此验证期间的更新留在工作记忆。任意软路由下的有效矩阵 `S + sum_m pi_m (E[m] + P[m])` 保持不变。程序检查 E[a]+P[a]、本次及历史样本的隐藏状态和强度头 logits。检查失败会恢复原值并报错。

**写回效用。** 为模拟清空工作记忆后的效果，写回前后都关闭全部 P，并固定已观测的上下文、路由与可选 LSTM 前态。默认仅当候选非零、效用严格大于零且所有历史槽都通过遗忘检查时写入。

```text
local_gain   = mean_NLL_before(validation) - mean_NLL_candidate(validation)
drift[m]     = mean_NLL_candidate(history[m]) - mean_NLL_before(history[m])
interference = max(0, max over m != a of drift[m])
write_cost   = ||delta||_F^2
utility      = local_gain - lambda_interf * interference - lambda_write * write_cost
```

其他槽没有历史样本时，干扰项取零。每个有历史样本的槽（含当前槽和 fallback）都必须满足 `drift[m] <= max_forgetting`。拒绝时恢复候选写回前的 E 与 P，保留已经完成的 Wake 更新。无论是否写入，本次样本都会进入有界历史缓存，P 快照随之释放。在线得分始终来自收到反馈之前的预测。

| 参数 | 默认值 | 用途 |
| --- | ---: | --- |
| `-validation_size` | 4 | 验证尾窗上限。设为 0 时用最新 P 并在构建样本上打分，仅用于消融 |
| `-lambda_interf` | 1 | 其他槽最大正向 NLL 增量的惩罚系数 |
| `-lambda_write` | 0.0001 | 转移矩阵平方范数的惩罚系数 |
| `-max_forgetting` | 0.0001 | 各历史槽允许的平均 NLL 增量上限 |
| `-require_gain` | 开启 | 要求效用严格为正。`-allow_no_gain` 仅用于消融，关闭效用判断但保留遗忘与等价性检查 |

日志中 `reason` 表示触发时机，`decision` 取 `accepted`、`no_candidate`、`nonpositive_utility` 或 `forgetting_limit`。检查 `construction_count`、`validation_count`、`local_gain`、`interference`、`write_cost` 和 `utility` 可复核判定。`candidate_nll` 为尝试值，`episodic_nll_after` 为最终值，拒绝时后者等于 `episodic_nll_before`。`anchor_nll_delta` 按槽记录候选造成的历史 NLL 变化。

### Deep Sleep

单流模式在每条有效流最后一次 Light 结束后执行一次，批量 CL 在每批结束后执行一次。使用离线槽计数与已完成在线预测的槽计数之和，计算 `p_m = n_m / sum(n)`、`C = sum_m p_m E_m`，执行 `S += rate C`、`E_m -= rate C`。默认 rate 为 0.5，所有槽都执行平移，包括零频槽和 fallback。总计数为零时跳过。

完整模型在相同 P 快照下做写回前后回放，并检查每个 S+E_m 和所有有效位置的强度头 logits。另开 `semantic_only=True`，关闭 E 和 P 并重建 LSTM 历史，独立报告语义分支的 NLL。正的 `semantic_gain` 表示回放 NLL 下降。完整模型保持等价并不保证语义分支提高。

### Python 接口与输出

```python
from Online import load_model, run_stream
from transformer.Wake import WakeController
from transformer.Sleep import LightSleep, DeepSleep

model = load_model("ws-thp.pt", heads=4)
wake = WakeController(model, sleep=LightSleep(interval=16, fraction=0.5))
deep = DeepSleep(rate=0.5)
report = run_stream(wake, [0., 0.7, 2.1, 3.2], [1, 1, 2, 1], deep)
print(report)
```

上例需要至少两个事件类型。每次 `run_stream` 接受一条无 padding 的独立流，类型从 1 开始。控制器跨流保留 S、E、使用次数和每槽有限的历史样本（命令行默认最近 16 条，由 `-interval` 决定，Python 接口用 `replay_size` 设置）。每条新流清空 P、EMA、注意力缓存和 RNN 状态。将同一条连续流切成多个片段会改变重置和整合时机。

逐事件调用时，第一步 `wake.step(t, k)` 返回 None，之后 `wake.predict()` 可读出已发出的预测。下一个 `step` 返回这次预测的得分。最后一步传 `end=True`，再调用 `deep(wake, replay=(times, marks))`。流结束未知时可调用 `wake.end_stream()` 关闭未获反馈的预测。在线控制器独占一个模型，一个时间点只处理一条流。

`online.jsonl` 的事件记录含预测时的槽位、时间间隔、预测类型、更新前 NLL、surprise、gate、梯度和更新范数。Light 和 Deep 另附等价性与回放诊断。末尾的 summary 只汇总更新前预测的平均 NLL、准确率和 RMSE。`ws-consolidated.pt` 是流边界处的模型权重及累计槽计数，不含临时工作记忆或回放样本。重新加载后历史约束从新收集的样本开始。旧版离线检查点可直接加载，比较修复效果时应从同一份离线权重重新运行在线阶段。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖残差公式、因果性、在线缓存与批量前向一致性、梯度裁剪、跨槽软路由、候选与验证窗口分离、写入成本与干扰惩罚、历史回放拒绝与双向回滚、全槽重心平移、语义分支隔离、四种模式及权重恢复。合成序列验证程序和数值性质，真实数据的性能需要单独评估。
