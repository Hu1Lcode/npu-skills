# 经验库（按 P0–P8 与 4-Expert 无损架构分级）

本目录是 `npu-model-tuning` 的长期经验库。采用 **「3 个顶层一级文件 × 14 个二级子分类」** 体系，与 **P0–P8 SOP、Roofline v2.0 与 4-Expert 无损多 Agent（Layer 0→4）** 严格对齐。

## 分类体系总表

| 一级文件 (`category`) | 二级子分类 (`sub_category`) | 归属专家 / Layer | 对应 SOP 阶段 | 说明 |
|---|---|---|---|---|
| `code-reading.json` (`code`) | `pipeline_structure` | — | P1, P2 | Diffusers/自研框架入口、DiT/TextEnc/VAE 拆解 |
| `code-reading.json` (`code`) | `patch_mechanism` | — | P1, P5a, P5b | Patcher 顺序、import 注入、补丁隔离测试 |
| `code-reading.json` (`code`) | `migration_audit` | — | P0, P1, P4 | CUDA API 审计、文档 FAQ 与迁移检查清单 |
| `device-issues.json` (`device`) | `env_dependency` | — | P0, P2 | ABI 匹配、编译依赖、系统库、网络/HF、ulimit |
| `device-issues.json` (`device`) | `card_and_baseline` | — | P0, P2, P5a | 空闲卡校验、20-step 基线构建、StageTimer 摊薄 |
| `device-issues.json` (`device`) | `profiler_and_roofline` | — | P3, P4, P7.5 | `kernel_details.csv` 差异、采集开销归一、Vector 校准防误报 |
| `device-issues.json` (`device`) | `distributed_runtime` | — | P0, P2, P5a | HCCL 挂起、残留进程、rendezvous、端口与通信错误 |
| `device-issues.json` (`device`) | `compiler_and_dtype` | — | P0, P5a, P7 | matmul 维度限制、ZeRO fp64→fp32、`torch.compile` 坑 |
| `optimization-methods.json` (`optimization`) | `layer0_warmstart` | `warmstart` (L0) | P4, P5a, P5b | 分层优化总序、基础环境变量组、internal format 开关 |
| `optimization-methods.json` (`optimization`) | `layer1_cpu_host` | `cpu_host` (L1) | P4, P5a, P5b | 消除同步点/nonzero、静态索引缓存、异步 DataLoader、向量化 |
| `optimization-methods.json` (`optimization`) | `layer2_npu_compute` | `npu_compute` (L2) | P4, P5a, P7 | 融合算子、16/32 对齐、减 HBM 往返 + `npu_prefetch` |
| `optimization-methods.json` (`optimization`) | `layer3_comm_parallel` | `comm_parallel` (L3) | P5a | FSDP/TP/SP 掩盖、HCCS zero-copy、950 CCU_SCHED |
| `optimization-methods.json` (`optimization`) | `layer4_memory_graph` | `memory_graph` (L4) | P5a, P5b, P7 | 静态图、重计算、OOM 配对、动态 shape 重编译反模式 |
| `optimization-methods.json` (`optimization`) | `lossy_deferred` | `npu_compute` (L2) | P4, P5a | 默认 `lossless_only=true` 下拦截的量化/DiT Cache 规则 |

## 结构化字段规范

每条经验除基础字段（`id`, `category`, `title`, `symptom`, `action`, `evidence`, `confidence`, `tags`, `applies_to`, `caveats`, `source_run`, `created_at`, `last_verified`, `usage`）外，统一携带：

- `sub_category`：上表中的二级子分类；
- `sop_phases`：适用 SOP 阶段数组（如 `["P4", "P5a"]`）；
- `expert_role`：`optimization` 条目为 `warmstart` / `cpu_host` / `npu_compute` / `comm_parallel` / `memory_graph`（`code`/`device` 为 `null`）；
- `edit_layer`：`optimization` 条目对应 `0..4`（`code`/`device` 为 `null`）；
- `precision_impact`：`lossless` / `op_approx` / `lossy` / `n/a`；
- `polarity`：`positive`（正向有效经验）或 `anti_pattern`（反模式 / 踩坑边界）。

## 置信度

- `verified`：已实测验证并附性能/精度证据；
- `observed`：实践中观察到，待当前环境成对复测；
- `hypothesis`：先验假设，不得直接写入报告结论。

## 三段式递进召回与 R5 闭环沉淀

1. **R2 冷启动粗召回**：按 `task` 均衡召回 `code` / `device` / 4-Expert `optimization` 经验（避免全局 Top-10 饿死专家）。
2. **P0 硬作用域刷新**：`env_check.py` 与 `model_info.json` 落盘后运行 `route_task.py --stage P0 --out-dir <out_dir>`，带真实 `soc_version` / `cann_version` / `torch_npu_version` / `mode` + `--lossless-only` 过滤。
3. **P4 症状驱动 + 专家配额召回**：`profiling_analysis.md` / `slo_feasibility.json` 产出后运行 `route_task.py --stage P4 --out-dir <out_dir> --world-size <N>`，自动抽取 `op_families` 与 Ascend 报错词反查 `error_patterns`、每专家独立配额与 `anti_pattern`。
4. **R5 草稿与闭环回写**：收尾先跑 `harvest_experience.py --out-dir <out_dir> --draft` 生成 `experience_candidates.draft.json`（含召回 `update_id` 回写桩、正向与反模式草稿）；`anti_pattern` 必填 `failure_boundary`；`source_run` 自动脱敏；R5 门禁检查 `recall_feedback.unaccounted_ids`。
5. **本地 Skill 库写入 + 回合 Git 仓库**：新经验**严禁滞留在远程开发机临时目录**，统一先写入本地 Skill 经验库，再通过 `experience.py promote --from <local_skill_store> --to <repo_store>` 校验脱敏后回合 Git 仓库。

## 常用检索与维护命令

```bash
# 按 4-Expert 角色与无损门禁检索（plan_experts.py 也会按 expert_role 自动切片召回）
python scripts/experience.py search --expert-role cpu_host --phase P5a --lossless-only

# 按二级子分类与硬作用域检索
python scripts/experience.py search --sub-category profiler_and_roofline --soc-version Ascend910C

# R2 强制召回与 R5 回收（所有任务必做）
python <skills_root>/npu-model-tuning/scripts/route_task.py --task op_optimize --out-dir <out_dir> --query "sync nonzero"
python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>

# R5 草稿生成与回合 Git 仓库
python scripts/harvest_experience.py --out-dir <out_dir> --draft
python scripts/experience.py promote --from <local_skill_store> --to <repo_store> --dry-run

# 统计全库分类分布
python scripts/experience.py stats
```

> 默认库目录为本目录；可通过环境变量 `NPU_TUNE_EXPERIENCE_DIR` 覆盖。严禁写入包含私有绝对路径（如 `/mnt/...`）、密钥或客户数据的内容。
