# 经验库（Scheme A：按消费阶段与 4-Expert 分片）

本目录是 `npu-model-tuning` 的长期经验库，共 **78 条**，按 **「谁在哪个阶段消费」** 物理拆分为 **3 个领域 × 7 个分片文件**，与 **P0–P8 SOP、Roofline v2.0 与 4-Expert 无损多 Agent（Layer 0→4）** 严格对齐。

## 分片布局总表

| 物理文件 | `category` | `expert_scope` | `edit_layer` | 数量 | 消费时机与内容 |
|---|---|---|---:|---:|---|
| `roofline-profiling.json` | `roofline_profiling` | `orchestrator` | `null` | 13 | P1 拆 DiT/TE/VAE 三段、P2 选卡/冷启动/摊薄基线、P3 硬件校准/Profiler 开销归一与 `kernel_details.csv` |
| `env-setup.json` | `env_setup` | `orchestrator` | `null` | 18 | P0 依赖版本/ABI/系统库/代理/ulimit、CUDA 迁移检查清单与 DrivingSDK Patcher/补丁机制(5)（按需兜底，不进 P3/P4/P5） |
| `optimization/common.json` | `optimization` | `common` | `0` | 4 | 优化通用：L0 分层顺序与基础环境变量(3) + 默认无损红线 `lossy_guardrail`(1，`precision_impact=lossless`) |
| `optimization/cpu_host.json` | `optimization` | `cpu_host` | `1` | 11 | L1 CPU/Host 调度专家：同步点/nonzero 消除、静态索引缓存、异步 DataLoader、向量化、tcmalloc/LTO-PGO |
| `optimization/npu_compute.json` | `optimization` | `npu_compute` | `2` | 16 | L2 NPU 计算专家：融合算子/16-32 对齐/`npu_prefetch`/VAE `FRACTAL_NZ`(13) + `>5D matmul`/fp64/VLM fp32 坑(3) |
| `optimization/comm_parallel.json` | `optimization` | `comm_parallel` | `3` | 9 | L3 通信与并行专家：FSDP/TP/HCCL 芯片开关(3) + HCCL 分布式运行坑(6)（单卡自动裁剪；P0 亦可按需命中） |
| `optimization/memory_graph.json` | `optimization` | `memory_graph` | `4` | 7 | L4 显存与静态图专家：ACLGraph/DLO 显存/XG-03b 反例/重计算(6) + `torch.compile` `_triton.py` 坑(1) |

## 结构化字段规范

每条经验统一携带：

- `category`：`roofline_profiling` / `optimization` / `env_setup`；
- `expert_scope`：`orchestrator`（非优化领域）/ `common` / `cpu_host` / `npu_compute` / `comm_parallel` / `memory_graph`；
- `expert_role`：`optimization` 条目与 `expert_scope` 一致，其余为 `null`；
- `edit_layer`：`optimization` 条目为 `0..4`，其余为 `null`；
- `sub_category`：保留细粒度二级分类（如 `layer1_cpu_host`、`distributed_runtime`、`compiler_and_dtype`、`patch_mechanism`、`lossy_guardrail` 等）；
- `sop_phases`：适用 SOP 阶段数组（如 `["P4", "P5a"]`）；
- `precision_impact`：`lossless` / `op_approx` / `lossy` / `n/a`（注意 `lossy_guardrail` 标记为 `lossless`，确保不被 `--lossless-only` 误过滤）；
- `polarity`：`positive`（正向有效经验）或 `anti_pattern`（反模式，必填 `failure_boundary`）。

## 分阶段隔离召回与内联卡片

1. **R2 冷启动粗召回**：按 `task` 均衡召回 `roofline_profiling` + `optimization`（`common` + 活跃专家）+ 命中查询的 `env_setup`。
2. **P0 环境与硬作用域刷新**：`route_task.py --stage P0` 加载 `env_setup` + `roofline_profiling` + 多卡 HCCL/硬作用域过滤后的 `optimization`。
3. **P3 Roofline / Profiling 隔离召回**：`route_task.py --stage P3` **只召回 `roofline_profiling`**，彻底隔离环境与优化噪音。
4. **P4/P5 优化症状 + 专家配额召回**：`route_task.py --stage P4 --world-size <N>` **只召回 `optimization`**（`common` 保底 + 各活跃专家配额 + `anti_pattern`）；`plan_p4_scouts.py` 与 `plan_experts.py` 直接在 JSON/MD 中内联 `common_experience_cards`、`recalled_experience_cards` 与 `effective_experience_cards`，子 Agent 开箱即用。
5. **R5 草稿与闭环沉淀**：收尾先跑 `harvest_experience.py --out-dir <out_dir> --draft`；新经验写入**本地 Skill 经验库**，再经 `experience.py promote --from <local> --to <repo>` 校验脱敏后自动分片回合 Git 仓库（兼容读取历史 3 文件 JSON/JSONL 源库）。
   - **不写死局部无收益项**：仅因当前场景/占比/流水线掩盖导致端到端无收益（`inconclusive` / `drop_no_e2e_gain`）的优化点，**严禁写死为全局 `anti_pattern` 禁用**（`--draft` 已自动跳过）；换模型、分辨率或上游瓶颈消除后仍须实测验证。

## 常用检索与维护命令

```bash
# 仅检索 Roofline / Profiling 阶段经验
python scripts/experience.py search --category roofline_profiling --phase P3 --all

# 检索某个专家的专属经验 + common 通用经验（自动排除 roofline/env 噪音）
python scripts/experience.py search --expert-role comm_parallel --include-common --lossless-only --all --limit 50

# R5 草稿与旧库/本地库回合（自动按分片落盘）
python scripts/harvest_experience.py --out-dir <out_dir> --draft
python scripts/experience.py promote --from <local_skill_store> --to <repo_store> --dry-run

# 统计全库 3 领域 × 7 分片分布
python scripts/experience.py stats
```

> 默认库目录为本目录；可通过环境变量 `NPU_TUNE_EXPERIENCE_DIR` 覆盖。严禁写入私有绝对路径（如 `/mnt/...`）、密钥或客户数据。
