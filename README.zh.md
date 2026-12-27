# Gungnir：原始版与优化版 IPv6 FRP 发现流水线

[English](README.md) | **简体中文**

本仓库包含两代 Gungnir IPv6 全响应前缀（FRP）发现框架：

- **`original/`**：ICNP 2025 原始实现（优化前基线）——词级上下文词表、正弦位置编码、自回归前缀生成与带粒度矫正的陷阱探测。
- **`optimized/`**：优化后的实验流水线——base16 nibble 编码 + RoPE、异步提前停止 ZMapv6 探测、在线反馈、在线微调、partial refine、粒度矫正开关以及 Top-p 实验编排脚本。

两个目录各自独立可用：均包含对应的模型权重、词表/数据文件与入口脚本。

## 仓库结构

```text
.
├── README.md / README.zh.md
├── .gitignore / .gitattributes
├── docs/figures/                     # 论文关键图（英文标注 PNG）
├── original/                         # ICNP 2025 原始 Gungnir（优化前）
│   ├── Config.py                     # 相对路径默认配置（在 original/ 下运行）
│   ├── Tokendict.py                  # 260 项词级词表
│   ├── Dataset.py / Environment.py / Tools.py / load_data.py
│   ├── model_v2.py                   # 正弦位置编码 Transformer
│   ├── inference_v3.py / Strategy.py # 自回归 FRP 生成
│   ├── make_Prediction.py / train.py
│   ├── make_Population/              # Population CSV 生成
│   ├── adaptive_probe.py / ipv6_bulk_zmap_scan_nibble.py / zmapv6_runtime.py
│   ├── trap_det/trap.py              # 16/16 FRP 确认 + 粒度矫正
│   ├── tools/                        # 最短前缀过滤、MRT -> pyasn dat 构建
│   ├── run_week.sh                   # 可移植的生成 + 探测编排脚本
│   ├── requirements.txt
│   ├── vocab_Gungnir.csv
│   ├── model/Gungnir.pth             # 原始训练模型（260 词表）
│   ├── data/
│   │   ├── Population_Gungnir_sample.csv   # 可重建 260 词表的紧凑合成 CSV
│   │   ├── as_org_category.csv             # 合成 AS 查询占位表（文档 ASN）
│   │   ├── latestv6.dat                    # 合成 pyasn BGP 占位库（16 条文档前缀）
│   │   ├── routingprefix.txt               # 100 行合成占位 "<cidr>\t<asn>"
│   │   └── FRPseed/ICMPv6.txt              # 5,000 条合成占位种子前缀
│   └── Prediction/Target_ICMPv6.csv        # 256 行合成目标上下文 CSV
└── optimized/                        # 优化版 base16 + RoPE 在线流水线
    ├── base16_encoding.py / base16_runtime.py
    ├── base16_online_pipeline.py     # 在线反馈 + 在线微调入口
    ├── base16_gate.py                # 离线生成冒烟门控（不发探测包）
    ├── async_feedback_frp_pipeline.py
    ├── online_finetune_async_pipeline.py
    ├── feedback_frp_pipeline.py
    ├── early_stop_prober.py
    ├── candidate_trace.py / kv_incremental.py
    ├── run_base16_online_pipeline.sh # 单组运行封装
    ├── run_top_p_series.sh           # Top-p 系列运行入口
    ├── requirements.txt
    ├── Gungnir/
    │   ├── model_v2.py               # RoPE Transformer
    │   ├── adaptive_probe.py / zmapv6_runtime.py
    │   └── data/latestv6.dat         # 合成 pyasn 占位数据库
    ├── model/
    │   ├── Gungnir.pth               # 优化版 base16 + RoPE 模型
    │   ├── config.json / vocab.pkl / training_history.jsonl
    ├── data/Target_ICMPv6_latest.csv # 256 行合成目标上下文 CSV
    └── results/ICMPv6-top-p-20261224/metrics.json
```

## 版本对比

| 项目 | `original/`（ICNP 2025） | `optimized/` |
|---|---|---|
| 前缀编码 | 词级二进制 token `0` / `1`，每 bit 一个 token | base16 nibble token（每 token 4 bit） |
| 上下文词表 | 260 项（合成样本 CSV 保持完全一致的 token 顺序） | 自包含 `model/vocab.pkl`，含字段级 OOV token |
| 位置编码 | 正弦位置编码 | RoPE（`rope_base=10000`） |
| 生成 | `top_p=0.6`、`max_length=20`、每上下文 50 个样本 | `max_length=9`、Top-p 系列、KV cache 增量解码、无固定原始预算 |
| 反馈闭环 | 无（单向生成 + 扫描） | 异步在线反馈 + 在线微调 + partial refine |
| 探测 | `trap_det/trap.py`（16/16 确认、粒度矫正） | 提前停止批量 ZMapv6 探测；粒度矫正可开关 |
| 粒度矫正 | 始终开启 | 默认开启；`GRANULARITY_CORRECTION=0` 关闭 |
| 默认目标 | `Prediction/Target_ICMPv6.csv` | `data/Target_ICMPv6_latest.csv` |
| 模型文件 | `original/model/Gungnir.pth` | `optimized/model/Gungnir.pth` |

## 数据说明

本仓库随附的所有 IPv6 前缀、BGP 上下文、种子前缀、路由前缀、pyasn 数据库条目与 AS 查询表项均为**合成占位数据**，由 RFC 3849 文档地址空间（`2001:db8::/32`）、RFC 5398 文档 ASN（`64496-64511`）和占位标签构造。仓库不包含真实主机 IPv6 地址、凭据或测量数据。内置文件仅用于冒烟测试与格式演示；进行真实扫描或复现论文结果前请替换为您已获授权的数据。模型权重与 260 项词表标签为保持 checkpoint 兼容性而未改动（词表标签属于公开 AS 注册信息）。

## 论文关键图

以下图片选取自 Gungnir 论文，默认使用英文标注；中文镜像页仅翻译图注。论文完整版本还包含更多测量与附录图。

### 框架与方法

![Gungnir 总览](docs/figures/overview.png)

*Gungnir 总览：语义学习、前缀推理、在线扫描，以及利用已确认 FRP 与矫正后前缀长度进行空间抑制和参数自适应更新的反馈闭环。*

![语义学习过程与模型架构](docs/figures/semantic_learning.png)

*语义学习过程与模型架构：自回归 Transformer 在协议、路由前缀、AS、组织和业务类别条件下学习 FRP 模式 token 的联合分布。*

![前缀推理框架](docs/figures/prefix_inference.png)

*前缀推理框架：上方为推理流水线整体流程，下方为逐 token 的 Top-p 决策过程。*

![粒度矫正](docs/figures/granularity_correction.png)

*粒度矫正：对预测前缀在逐步矫正的长度上进行探测，直至确定真实的 FRP 粒度。*

### 优化在线流水线

![有无流水线的执行时序对比](docs/figures/online_pipeline.png)

*有无优化在线流水线时的执行时序对比：生成、探测/确认、粒度矫正与反馈四个阶段重叠执行，将总耗时从 T_seq 降至 T_pipe。*

### 评估要点

![ICMPv6 覆盖指标与名义探测预算](docs/figures/icmpv6_budget_correction.png)

*ICMPv6 在不同 Top-p（0.80/0.85/0.90/0.95）与粒度矫正开关下的覆盖指标随名义探测预算（10^6 个 16 包预算单位）的变化。*

![四协议覆盖指标与名义探测预算](docs/figures/multiprotocol_overview.png)

*四协议（ICMPv6、TCP/22、TCP/80、TCP/443）上 Gungnir、Luori 与 MAPD 在 B_prefix = 10/30/50 时的覆盖指标随名义探测预算变化（已做过滤与最短覆盖去重）。*

![位置编码训练损失曲线](docs/figures/positional_encoding_loss.png)

*无位置编码、Rotary PE（RoPE）与 Sinusoidal PE 三种方案的语义学习训练损失曲线。*

## 环境要求

- 具备 IPv6 连通性的 Linux 主机，且探测网卡已配置 IPv6 源地址
- Python 3.8+（已用 Python 3.8 与 PyTorch 2.1.2 验证）
- `torch>=2.0`、`pyasn>=1.6`；`original/` 另需 `numpy`、`pandas`
- 支持 `icmp6_echoscan`、`ipv6_tcp_synscan`、`ipv6_dns` 的 ZMapv6
- root 或免密 `sudo -n`（ZMap 需要 raw socket 权限）

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r optimized/requirements.txt   # torch>=2.0, pyasn>=1.6
pip install -r original/requirements.txt    # 另含 numpy, pandas
```

扫描前先检查本机参数：

```bash
export PYTHON=/path/to/python
export LOCAL_IPV6="<your-ipv6-address>"     # 绑定在 INTERFACE 上的 IPv6 地址
export INTERFACE=eth0
export ZMAP_PATH=/usr/local/bin/zmap        # 也兼容 GUNGNIR_ZMAP_PATH
export DEVICE=cuda:0                        # cuda:0、cuda:1、auto 或 cpu
ip -6 addr show dev "$INTERFACE" | grep 'inet6'
sudo -n true && echo "sudo ok"
zmap --version
```

## 优化版流水线（`optimized/`）

### 快速开始

离线门控仅检查生成质量，不发送任何探测包：

```bash
"$PYTHON" optimized/base16_gate.py \
  --model optimized/model/Gungnir.pth \
  --input optimized/data/Target_ICMPv6_latest.csv \
  --output logs/gate_ICMPv6_top080.json \
  --limit 32 --samples 16 --top-p 0.80 --device "$DEVICE"
```

顺序运行四组 Top-p 实验（默认开启粒度矫正）：

```bash
export LOCAL_IPV6="<your-ipv6-address>" INTERFACE=eth0 ZMAP_PATH=/usr/local/bin/zmap DEVICE=cuda:0
bash optimized/run_top_p_series.sh
```

不带粒度矫正的配对消融：

```bash
GRANULARITY_CORRECTION=0 bash optimized/run_top_p_series.sh
```

可通过环境变量覆盖默认值，例如：

```bash
TOP_P_VALUES="0.80 0.85 0.90 0.95" \
PROTOCOL=ICMPv6 \
GRANULARITY_CORRECTION=1 \
RUN_TIMEOUT_SECONDS=86400 \
bash optimized/run_top_p_series.sh
```

输出位于 `optimized/online-results/ICMPv6/` 与 `optimized/logs/ICMPv6/`（均已 gitignore）。每组完成目录包含 `summary.json`、`events.jsonl`、`online_finetune/online_finetune.jsonl` 以及 `generated/`、`zmap/` 工作文件。系列脚本会跳过 `summary.json` 中 `complete == true` 的组，并拒绝向已存在但未完成的运行目录继续追加。

手动运行单组：

```bash
LOCAL_IPV6="$LOCAL_IPV6" INTERFACE="$INTERFACE" ZMAP_PATH="$ZMAP_PATH" \
TOP_P=0.80 RUN_ID=online-base16-hexrope-top080-partial-refine-b50-feedback \
OUTPUT_ROOT="$PWD/optimized/online-results/ICMPv6" DEVICE="$DEVICE" \
INPUT="$PWD/optimized/data/Target_ICMPv6_latest.csv" GRANULARITY_CORRECTION=1 \
bash optimized/run_base16_online_pipeline.sh
```

### 固定实验配置

| 模块 | 参数 | 取值 |
|---|---|---|
| 模型 | 编码 / 位置编码 | base16 nibble + RoPE（`rope_base=10000`） |
| 模型输入 | 最大长度 | `9` |
| 采样 | Top-p | **0.80 / 0.85 / 0.90 / 0.95**（基线 `0.98`） |
| 采样 | 温度 / 随机种子 | `1.0` / `0` |
| 预算 | 每 BGP 唯一候选预算 `B` | `50` |
| 预算 | 每 BGP 最大生成尝试 `A` | `150`（`--no-fixed-raw-budget`） |
| 生成 | batch / group size | `1024` / `1024`；开启 KV cache；关闭 decode dedup |
| 在线反馈 | 在线微调 | batch `20`、lr `1e-5`、steps `1`、梯度裁剪 `1.0`、flush partial、不保存 checkpoint、min suffix bits `1` |
| 粒度矫正 | 开关 | 默认开启；通过 `GRANULARITY_CORRECTION=0` 关闭 |
| Partial refine | 配置 | min hits `1`、depth `4`、children `2`、每 BGP 预算单位 `8`、全局 `1024`、fullscan `1024`、max suffix bits `8` |
| 扫描 | 协议 / 阈值 | ZMapv6 mixed scan（ICMPv6 使用 `icmp6_echoscan`）、响应阈值 `1.0`、workers `2`、cooldown `2.0 s` |
| 扫描 | 速率 | `10 Mbps` / 每包 `48 B` -> batch rate `26041 pps`；`bgp-rate=10`、`as-rate=0` |
| 扫描 | 上限 | `scan-batch-candidates=100000`、`queue-capacity=200000`、`scan-max-wait=20 s`、`max-idle-passes=16` |

如果目标机器带宽或包长不同，可覆盖 `SCAN_BANDWIDTH_MBPS` 或 `BATCH_RATE`。仓库仅内置 256 行合成占位 ICMPv6 上下文 CSV。真实实验请用已获授权的上下文 CSV 替换 `optimized/data/Target_ICMPv6_latest.csv`（或通过 `INPUT` 指定）；其他协议请将 `Target_<PROTOCOL>_latest.csv` 放到 `optimized/data/`，并设置 `PROTOCOL=ICMPv6`、`TCP80`、`TCP443`、`TCP22` 或 `UDP53`。

### 输出指标与成本口径

`summary.json` 是每组实验的权威汇总，主要字段包括：

- `complete`、`contexts`、`confirmed_frps`
- `totals.generated` / `totals.generation_attempts` —— 唯一候选数与原始生成尝试数
- `totals.scanner_probes` —— 实际发送的探测包数
- `totals.candidate_probe_packets`、`totals.correction_probe_packets`、`totals.partial_refine_probe_packets`
- `totals.screen_jobs`、`correction_jobs`、`partial_refine_jobs_scanned`、`scanned_jobs`
- `totals.zmap_batches`、`totals.probe_batch_calls`、`timing_seconds`
- `online_finetune` —— 更新轮次、训练样本数、跳过的短后缀确认数

**成本汇报口径：** 比较实验时，探测成本必须同时给出两种单位：

1. 实际探测包数：`totals.scanner_probes`；
2. 16 包预算单位：`scanner_probes / 16`（例如 `16` 个包 = `1` 个预算单位）。

不要把实际探测包数与名义候选/任务数混用。

### ICMPv6 Top-p 实验归档摘要（`optimized/results/ICMPv6-top-p-20261224/metrics.json`）

以下归档全量实验使用 270,262 个真实上下文、`B=50`、`A=150`、`T=1.0`，开启粒度矫正；仓库仅保留数值指标摘要（内置目标 CSV 为合成占位数据，并非这些实验的输入）。

| Top-p | 确认 FRP | 唯一生成候选 | 生成尝试次数 | 实际探测包数 | 16 包预算单位 | 总耗时（s） | 在线更新 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.80 | 13,706 | 3,444,844 | 39,144,034 | 4,240,235 | 265,014.6875 | 5,313.58 | 370 |
| 0.85 | 14,880 | 5,012,216 | 38,673,083 | 5,894,542 | 368,408.875 | 5,376.27 | 427 |
| 0.90 | 16,157 | 6,160,363 | 38,291,618 | 7,182,421 | 448,901.3125 | 5,482.93 | 492 |
| 0.95 | 22,320 | 11,005,985 | 35,164,027 | 12,606,401 | 787,900.0625 | 5,663.40 | 810 |

## 原始版流水线（`original/`）

### 内置输入

- `model/Gungnir.pth`：原始模型权重（260 词表、正弦位置编码 Transformer）。
- `data/Population_Gungnir_sample.csv`：紧凑合成占位 CSV（51 行），`Tokendict.load_csv_data` 可据此重建 checkpoint 所需的完整 260 项词表/ID 映射。
- `Prediction/Target_ICMPv6.csv`：256 行合成占位 ICMPv6 上下文 CSV，可直接供 `Strategy.py` 使用。
- `data/latestv6.dat` 与 `data/as_org_category.csv`：覆盖文档前缀与文档 ASN 的合成 pyasn/AS 查询占位数据。
- `data/FRPseed/ICMPv6.txt`：5,000 条位于 `2001:db8::/32` 下的合成占位种子前缀。
- `data/routingprefix.txt`：100 行合成占位 `"<ipv6/cidr>\t<asn>"`，供 `make_Prediction.py` 使用。

完整的真实 `Population_Gungnir.csv`（2.8 GB）、完整 FRP 种子列表（377 MB）、完整 BGP 数据库以及真实网络目标/路由输入未打包。内置占位文件仅用于格式检查与冒烟测试；生产运行前请替换为您已获授权的数据（或跳过目标 CSV 重建，直接向 `Strategy.py` 传入真实目标 CSV）。

### 快速开始

请在 `original/` 目录下执行命令，以便 `Config.py` 中的相对路径正确解析：

```bash
cd original
```

可选：从路由前缀生成目标 CSV（100 行示例输出 100 行）：

```bash
"$PYTHON" make_Prediction.py --target_type ICMPv6 \
  --seedfile data/FRPseed/ICMPv6.txt \
  --routingprefix_file data/routingprefix.txt \
  --Prediction_path /tmp/Target_demo.csv
```

对 2 行小样本执行生成冒烟（每行 50 个采样）：

```bash
head -n 2 Prediction/Target_ICMPv6.csv > /tmp/Target_smoke.csv
: > /tmp/PredictionFRP_smoke.txt
"$PYTHON" Strategy.py --target_type ICMPv6 \
  --seedfile data/FRPseed/ICMPv6.txt \
  --Prediction_path /tmp/Target_smoke.csv \
  --genarate_FRP_path /tmp/PredictionFRP_smoke.txt
```

全量真实运行时请用已获授权的目标 CSV 替换合成输入，将 `--Prediction_path` 指向该文件，先清空输出文件（`Strategy.py` 以追加模式写入），并预留足够运行时间（归档全量单协议实验使用了 271,287 个上下文 x 50 样本）。

对候选前缀执行探测与粒度矫正：

```bash
"$PYTHON" trap_det/trap.py \
  --predict_path /tmp/PredictionFRP_smoke.txt \
  --bgp-dat data/latestv6.dat \
  --local_ipv6 "$LOCAL_IPV6" \
  --generated_folder /tmp/gungnir/generated \
  --zmap_folder /tmp/gungnir/zmap \
  --outputfrp /tmp/gungnir/confirmed.txt \
  --protocol icmp \
  --response-threshold 1.0 \
  --no-early-stop \
  --batch-rate 0 \
  --bgp-rate 10 \
  --as-rate 0 \
  --batch-targets 0
```

`--response-threshold 1.0 --no-early-stop` 对应论文 16/16 探测口径。`trap_det/trap.py` 支持通过 `GUNGNIR_ZMAP_PATH` 指定 ZMap 可执行文件（默认 `zmap`），并通过 `sudo -n` 调用。

可选端到端编排（生成 -> 探测 -> 最短前缀过滤 -> 发布）：

```bash
LOCAL_IPV6="$LOCAL_IPV6" INTERFACE="$INTERFACE" \
PROTOCOLS="ICMPv6" PYTHON="$PYTHON" \
ZMAP_PATH="$ZMAP_PATH" \
bash run_week.sh
```

`run_week.sh` 默认将运行产物写入 `original/results/<run_id>/`，并将最终前缀发布到 `original/published/<proto>/`。其他协议需要自行提供对应的 `data/FRPseed/<proto>.txt`、路由前缀与查询表。

## 注意事项与排障

- **`LOCAL_IPV6` 不匹配：** 脚本会检查 `ip -6 addr show dev "$INTERFACE"` 中是否存在 `inet6 $LOCAL_IPV6/`；不匹配时会在发包前中止。
- **`sudo -n` 失败：** 请为 ZMap 配置免密 sudo，或以 root 运行。
- **找不到 `zmap`：** 安装带 IPv6 模块的 ZMap，或设置 `ZMAP_PATH`（优化版）/ `GUNGNIR_ZMAP_PATH`（原始版，`zmapv6_runtime.py` 同样支持）。需要显式网关 MAC 的主机可设置 `GUNGNIR_GATEWAY_MAC`。
- **粒度矫正消融：** 在 Top-p、预算、模型、输入完全一致时比较 `GRANULARITY_CORRECTION=1`（默认）与 `GRANULARITY_CORRECTION=0`。关闭时，通过 16/16 严格确认的候选直接按预测前缀长度确认，不做向上父前缀探测；summary 记录 `granularity_correction.enabled`、`direct_confirmations`、`correction_jobs` 与 `correction_probe_packets`。
- **训练数据：** `optimized/` 已内置 `model/vocab.pkl`，推理/在线微调不需要训练 CSV；仅在重建词表或重训时设置 `DATASET=/path/to/Population_Gungnir_base16.csv`。`original/` 仅使用紧凑合成 `data/Population_Gungnir_sample.csv` 重建词表。
- **模型配置：** `optimized/model/config.json` 仅保留相对训练溯源路径；运行时校验要求 `routing_prefix_encoding = base16_nibble_right_pad_v1`、`positional_encoding = rope` 与 `rope_base`。

仅对已获授权测量的网络发送探测包。

## 引用

Gungnir、Luori（会议版）及其期刊扩展版（IEEE Transactions on Networking 2026）属于我们在 IPv6 全响应前缀（FRP）发现方向上的系列研究工作。如果这些工作对您的研究有帮助，欢迎引用并持续关注本系列的后续工作。

```
@inproceedings{Wei2025gungnir,
  title = {Gungnir: Autoregressive Model for Unified Generation of IPv6 Fully Responsive Prefixes},
  author = {Wei, Chentian and Liu, Ying and He, Lin and Cheng, Daguo and Zhou, Jiasheng},
  booktitle = {Proceedings of the 33rd IEEE International Conference on Network Protocols (ICNP 2025)},
  year = {2025},
  pages = {},
  doi = {},
  address = {Seoul, South Korea},
  date = {September 22-25},
}
```

```
@INPROCEEDINGS{cheng2024luori,
  author={Cheng, Daguo and He, Lin and Wei, Chentian and Yin, Qilei and Jin, Boran and Wang, Zhaoan and Pan, Xiaoteng and Zhou, Sixu and Liu, Ying and Zhang, Shenglin and Tan, Fuchao and Liu, Wenmao},
  booktitle={2024 IEEE 32nd International Conference on Network Protocols (ICNP)},
  title={Luori: Active Probing and Evaluation of Internet-Wide IPv6 Fully Responsive Prefixes},
  year={2024},
  volume={},
  number={},
  pages={1-12},
  keywords={Protocols;Current measurement;Internet;Transforms;Routing;Optimization;IPv6;fully responsive prefix;active probing},
  doi={10.1109/ICNP61940.2024.10858548}}
```

```
@ARTICLE{11616620,
  author={He, Lin and Wei, Chentian and Cheng, Daguo and Yin, Qilei and Jin, Boran and Wang, Zhaoan and Pan, Xiaoteng and Zhou, Sixu and Liu, Ying and Zhang, Shenglin and Tan, Fuchao and Liu, Wenmao},
  journal={IEEE Transactions on Networking},
  title={Do Not Fall Into the Trap: Efficiently Discovering IPv6 Fully Responsive Prefixes in the Wild},
  year={2026},
  volume={34},
  number={},
  pages={6364-6379},
  keywords={Probes;Internet;Seeds (agriculture);Trees (botanical);Vegetation;Measurement;Ports (computers);Pediatrics;Conferences;Routing;IPv6;fully responsive prefix;active probing},
  doi={10.1109/TON.2026.3715537}}
```
