# P5 · 优化迭代：并行单点筛选 + 串行叠加 · 单变量 · 固化

P5 分为两个阶段：

- **P5a · 并行单点筛选**：每个优化点一个独立 Agent、一个变量、一张独占空闲 NPU 卡，全部从同一冻结基线出发，产出 `standalone_gain`；单点完成后立即做 **P6 安全红线**，再交 **P4 实验复核**。
- **P5b · 串行叠加**：只有 P4 `accept` 的补丁才允许按顺序叠加到干净集成分支/工作区；每叠加一个都复测 P2 性能与 P6 安全红线，记录 `stacked_gain`。最终性能和最终交付以串行叠加后的全栈复测为准。

一句话：**单点实验并行做，叠加验证串行做；P5 负责实验与叠加，P6 负责红线，P4 负责复核。**

## 为什么一次只改一个变量

多个改动一起上，无法归因是哪个起了作用、哪个其实有害；也无法在某项导致精度回归时定位。单变量 + 每次复测，才能把“有效”沉淀为可复用的确定收益。

例外：P5 Warm-start 的**环境变量组**作为一个优化点成组测量（用户已确认）；融合算子必须逐个替换、逐个测量。

## 两阶段执行模型

| 阶段 | 并行度 | 起点 | 主要产出 | 用途 |
|---|---|---|---|---|
| **P5a 单点筛选** | 多 Agent / 多卡并行；并行度 = 可用空闲卡数 | Warm-start 后的同一冻结基线 | `standalone_gain`、`p6_gate`、`experiment_reports/<id>.md` | 判断每个优化点自身是否有效、是否安全 |
| **P4 实验复核** | 可按完成顺序流式复核 | P5a 逐项报告 | `experiment_review.json`（`accept` / `promote_to_full` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive`） | 只放行 `accept` 项进入叠加 |
| **P5b 串行叠加** | 严格串行，一次只加一个 patch | 当前已集成栈（第一次为冻结基线） | `stacked_gain`、累计收益、逐步 P6 结果 | 发现交互影响，形成最终固化栈 |

### 异步 FIFO 优化队列与四权分离（`opt_queue.py`，推荐默认）

在端到端 Thin Orchestrator 模式下，由 **L1 独立队列管家（Queue Coordinator Sub-Orchestrator）** 托管阶段五/六/七（主 Agent 仅发 1 次、收 1 次排空答卷，零轮询污染）：

1. **阶段五（4× Scout Workers 并发只读）**：边分析边跑 `scripts/opt_queue.py enqueue` 按 FIFO 入队；入队瞬间自动调用 `assets/expert_rules.json` 拦截量化/DiT Cache/稀疏剪枝至 `deferred_lossy_items[]`；完结后跑 `mark-scout-done`。
2. **阶段六（严格单并发，每项新建即毁 Executor Worker）**：先冻结 Layer 0（`plan_experts.py` 顶层 `layer0_warmstart[]`），每次 `opt_queue.py claim` 认领队头 1 项，在隔离 worktree + 独占空闲卡上完成单变量实测与 P6 红线后调 `complete-exec` **立即释放槽位并销毁上下文**。
3. **独立硬门禁（每项新建即毁 Hard-Gate Verifier Worker）**：与阶段六取下一项异步并行，专职跑 `sop_state.py verify-frozen` + `check_experiment_reports.py` + `opt_queue.py gate-check` 落盘客观 `hard_gate`（**绝不由 Root 主 Agent 或队列管家代跑**）；`tier=screen` 强制自动追加 `tier_required=full` 跟进项（不消耗 `revision`）。
4. **阶段七（原提出专家多并发 Review Workers）**：基于客观 `hard_gate` 跑 `opt_queue.py review-commit` 提交 `accept` / `discard` / `revise`（`allow_accept=false` 时硬锁死禁止 `accept`；`revise` 必填且去重 `delta_from_prev`、受 `max_revisions=2` 与全局 `max_experiments` 封顶）。
5. **排空合闸 → 阶段八 P5b**：`opt_queue.py next-action` 显示 `drain_ready=true` 后交回主 Agent 亲手 `audit` + `verify-frozen` + `export-p5b`；`manage_stack_p5b.py init` 已双源兼容 `artifacts/opt_queue.json` 与传统 `experiment_review.json`。

### 4-Expert 无损路由与波次租约（兼容/批量前置）

调用 `scripts/plan_experts.py --out-dir <out_dir> --devices <0,1,...> --world-size <N>` 生成 `artifacts/expert_plan.json` 与 `expert_plan.md`：

- **默认无损门禁**：量化（W8A8/FP8/INT8）、DiT Cache（TeaCache/TaylorSeer/PAB）、有损剪枝/稀疏自动拦截至 `deferred_lossy_items[]`，仅显式传入 `--allow-lossy` 才放行。
- **动态 `+Add/-Prune`**：按 Roofline v2 `bound_profile`、`free_ms`、`communication_ms`、`world_size`、`hbm_peak_pct`/`oom_detected` 启停 4 个专家（角色详情见 `references/expert-agents.md`）。
- **异构卡波次租约**：
  - **Wave 1 (`parallel_single_card`)**：`cpu_host`、`npu_compute`（以及单卡模式下的 `memory_graph`）各自独占 1 张空闲卡并行筛选；卡数不足自动拆分子波次。
  - **Wave 2 (`exclusive_multi_card`)**：`comm_parallel`（以及多卡模式下的 `memory_graph`）按子波次串行独占 `devices[:world_size]`。
- **P5b 确定性叠加顺序**：严格按 **Layer 0 (Warm-start Env) → Layer 1 (`cpu_host`) → Layer 2 (`npu_compute`) → Layer 3 (`comm_parallel`) → Layer 4 (`memory_graph`)** 串行叠加，P5b 执行时由 `manage_stack_p5b.py init` 按同层 P5a 实测 `standalone_gain_pct` 降序重排。

### P5a · 并行单点筛选（硬约束）

1. 每个优化点一个独立实验 Agent，使用独立 worktree/代码副本、独立日志目录与独立 `ASCEND_OPP_CACHE`。
2. 每个 Agent 使用**一张单独的 NPU 卡**，该卡必须没有其他任务在跑；开工前运行 `npu-model-tuning/scripts/check_cards.py --devices <卡号> --json <out_dir>/artifacts/tests/<item_id>/cards_before.json`，退出码必须为 0，确认 `process_count == 0` 且 AICore 利用率低；测试结束后采 `cards_after.json`。
3. 同一实验的 control 与 candidate 必须使用**同一张卡**、同一输入/seed、同一 batch/分辨率、同一环境变量、同一 commit，顺序执行（可 AB/BA 交替）；不同实验才允许并行。
4. P5a 的所有实验都从 **Warm-start / 环境变量组完成后的同一冻结基线** 出发，不从前一个实验的临时结果出发。
5. 每项记录 `standalone_gain`，即“该单点相对同一冻结基线的收益”；并行结果只用于筛选，不能直接当作最终固化收益。

### P6 · 单点安全红线（每项 P5a 完成后立即执行）

每个优化点实验完成、进入 P4 复核之前，必须做 P6 安全检查，结果写入实验报告的 `p6_gate`：

- **精度**：`cosine >= 0.999`；检查 NaN/Inf、输出 shape/dtype、图像/视频辅助指标；
- **显存**：峰值显存变化、是否 OOM；
- **运行时**：是否出现 AICPU fallback、额外编译/重编译、运行时报错、日志异常；
- **依赖与回退**：CANN/torch_npu 版本兼容性、开关是否可关闭、补丁是否可独立回滚。

`p6_gate.passed` 必须等于“精度通过且其他影响检查全部通过”。`p6_gate.passed=false` 的项不得进入 P4 `accept`，也不能进入 P5b 叠加。

### P4 实验复核（P5a → P5b 接口）

P5 只产出实验报告，不做采纳裁决。P4 `npu-optimization-analysis`（`analysis_scope=experiment_review`）逐项对照 `expected_gain_pct` / `confidence` / `measurement_plan` 与 `p6_gate`：

- `accept`（含 `partial_accept`）：完整 `tier=full` E2E 实际收益达到预期下限（或显著正收益达重试上限）、精度与 P6 全部通过 → **进入 P5b 叠加候选**；
- `promote_to_full`：`tier=screen` 快筛通过但不得直入 P5b → 须补跑完整 `tier=full` E2E 后再裁决；
- `retry`：收益为正但低于预期下限、测量无效、P6 非精度项未通过、报告缺失 → 返回 P5a 重测或修正；
- `rollback`：收益为负或精度失败 → 回退；P6 非精度项未通过先 `retry` 修复后重测，确认不可修复才人工回滚；
- `replan`（含 `compound_replan`）：方案不可行、报告阻塞，或高潜耦合项（预期上限 `>=10%` 或 `unit_gain_pct>=5%` 且显式 `coupling_detected`）命中 OOM/碎片/边界 offload/`TransData`/`Cast`/同步抵消 → 回 P4 做配对派生；
- `inconclusive`（`next_action=drop_no_e2e_gain`）：端到端不显著达重试上限 → 默认回滚，**严禁写死为全局 `anti_pattern`**（换模型/形状/上游瓶颈消除后仍须实测）。

**`accept` 只代表“可进入叠加”，不代表最终固化。** 最终是否固化由 P5b 每步的 P2 + P6 结果决定。

### P5b · 串行叠加（硬约束）

1. 从 `baseline_commit` / Warm-start 后冻结基线新建干净集成分支或 worktree。
2. Round 1 运行 `scripts/manage_stack_p5b.py init --out-dir <out_dir>`（Round 2/3 使用 `extend` 或 `init --append-round` 保留前轮 `active_stack` 与冲突对）生成/更新 `artifacts/p5b_stack.json`：跨层固定 **Layer 0 → 1 → 2 → 3 → 4**，**同层内改按 P5a 实测 `standalone_gain_pct` 降序排列**（让大收益项先占坑，避免贪心顺序陷阱）。每次应用 patch 前先 `git apply --check` 或 `patch --dry-run`。
3. 每叠加一个优化点，按 P2 完整端到端（`tier=full`）同口径复测性能并重跑 P6 安全红线（control = 当前已集成栈，candidate = 当前栈 + 本优化点），随后运行 `manage_stack_p5b.py record`：
   - 显著正收益且 P6 通过 → 直接入栈（`kept`）；
   - 明确 `retention_role="enabler"` + `enables_item_ids` + 正向 `compound_e2e_gain_pct` → `kept_enabler`。
4. **两级专家冲突分诊与实测胜者置换**（无显著收益 / 劣化 / P6 失败时自动触发）：
   - **快速剪枝**：无劣化、无资源冲突且单点收益低于栈内最小项/同层最大项 → `dropped_subsumed`（省卡时）；
   - **Tier 1（同专家优先诊断，~80%）**：由提出当前项的专家检查本层已入栈前序项，给出 `swap(X)` / `adapt` / `drop` / `escalate` 提案；
   - **Tier 2（跨专家共享资源升级，~20%）**：排除本层冲突后运行 `manage_stack_p5b.py escalate --resource-hint <hbm|graph_break|layout|cpu_core|same_file>`，定向拉上关联上游专家联合定位；
   - **实测拍板硬门禁**：`manage_stack_p5b.py resolve --action swap|adapt` 强制要求实测 `S\{X}+B` 或适配后栈通过 P6 且净收益严格大于当前栈（未胜出 `exit 2` 拒绝置换）；高价值冲突对（双方单点均 `>=5%`）自动写入 `stack_conflict_pairs[]` 供下一轮 `plan_p4_scouts.py` 做 `compound_replan`。
5. 最终性能与最终交付以全部 `accept` 项串行叠加后的全栈复测为准。

### 单测/快筛有收益，但端到端无收益的 4 步分诊

1. **Profile 查根因**：对比 trace，若收益被新增 `TransData` / `Cast` / 隐式同步 / `aclrtFreePhysical` / 请求边界 offload 副作用抵消，标 `coupling_detected=true` 触发 `compound_replan` 配对消除副作用复测。
2. **默认回滚零收益补丁**：若属 Amdahl 稀释、非关键路径掩盖或被上游优化吃掉，默认回滚（`drop_no_e2e_gain`），避免维护负担与精度风险。
3. **唯一例外 `enabler`**：仅为后续大收益项提供硬前置条件（如省显存防 OOM、消动态 shape 供抓图）时，允许以 `retention_role="enabler"` + `enables_item_ids` + 正向 `compound_e2e_gain_pct` 留存。
4. **快筛必过 `full` E2E**：`tier="screen"` 最高判 `promote_to_full`，P5b `phase="stacking"` 严禁使用 `tier="screen"`。
5. **经验沉淀红线（不写死局部无收益）**：仅因当前场景/占比/掩盖而 E2E 无收益（`inconclusive` / `drop_no_e2e_gain`）的项**不得写死为全局 `anti_pattern` 禁用**；换模型、分辨率或上游瓶颈消除后仍须实测验证。

## 两阶段优化与无损自动执行边界（4-Expert 架构）

**第一阶段 · 无损可开关自动实施（P5a 自动实验）**：只要同时满足 **`lossless_only=true`（`lossless` / `op_approx`）+ 环境变量开关可一键回退 + 隔离 worktree + P6 `cosine >= 0.999` 门禁**，4 个专家域内的全部改动都在 P5a 自动实测：

1. **Layer 0 · 环境变量组**：按场景选组、成组测量；
2. **Layer 1 · `cpu_host`**：消除 Host 同步点（`.item`/`.cpu`/`nonzero`/`unique`）、冗余计算、无损静态缓存、DataLoader 参数调优（`num_workers` / `pin_memory` / `prefetch`）与前后处理并行化；
3. **Layer 2 · `npu_compute`**：全组件（DiT + TextEncoder + VideoVAE + AudioVAE）`torch_npu` 融合算子替换、Attention backend 切换、FP16 `FRACTAL_NZ` 预转换、16/32 shape 对齐、`npu_prefetch` 权重预取与片上 double-buffer；
4. **Layer 3 · `comm_parallel`**：不改变分布式启动拓扑/`world_size` 的通信计算掩盖与 HCCL/HCCS 参数调优；
5. **Layer 4 · `memory_graph`**：组件常驻与跨请求 Hook、消除冗余 offload/staging、`PYTORCH_NPU_ALLOC_CONF` allocator 策略、选择性重计算、VAE Tiling/Slicing 与 ACLGraph/`torch.compile(npugraph_ex)` 静态图捕获。

**第二阶段 · 架构级 / 有损待决策（只列 `invasive_candidates.md`，交用户拍板）**：

| 类别 | 典型手段 | 处理 |
|---|---|---|
| **无损可开关（P5a 自动）** | 上述 Layer 0–4 内带开关可回退、不改变分布式启动拓扑且通过 P6 精度门禁的优化 | 自动实施、单变量/配对实测、P4 复核、P5b 叠加 |
| **有损 / 架构级（只列清单）** | 量化（W8A8/FP8/INT8）、DiT/Attention Cache（TeaCache/TaylorSeer/PAB）、有损稀疏/剪枝；改变分布式启动拓扑或 `world_size`（TP/SP/CFG/CP 重排、VAE patch parallel）；自定义 C++/AscendC 编译算子 | 不自动实施；按预期收益降序写入 `invasive_candidates.md`，用户显式批准后再实施 |

**融合算子的收益与精度权衡（必须逐点执行）**：融合算子通常都能减少下发/访存并带来正收益，但幅度由热点占比决定；同时可能因 dtype 降级、累加顺序变化或近似激活产生舍入误差。每个融合点必须基于 P1 的模型结构与调用映射定位到具体 `file:line`，按 P7 做输出级精度对比（主判据 `cosine ≥ 0.999`）；不通过时先尝试精度保持变体或只替换非敏感层，仍不通过就回滚。

**侵入性清单排序规则（从高到低，推理折算为 E2E 时延、训练折算为 `s/step`/吞吐的百分比）**：
1. 优先用 P4 直接证据估算：`热点算子/阶段耗时占比 × 预计可消除比例`（如 attention 占 `dit_denoise` 60%、换后端预计省 20% → 推理 E2E 约 8–10%；训练按 `s/step` 同法折算）；
2. 其次用经验库/同类模型实测收益（注明来源与适用条件）；
3. 最后是理论估算（Roofline、FLOPs、通信量），必须标“待验证”。

收益接近时，侵入程度低、工作量小、依赖少的排前面。清单每项必须写：优先级、优化点、证据、预期收益及依据、侵入程度、改动位置 `file:line`、工作量、风险、依赖、回退方式。

## 实验协议

1. **P5a 起点**：Warm-start / 环境变量组完成后的同一冻结基线（不是开箱，也不是其他候选的临时结果）。
2. **P5a 单点**：只应用一个改动（一个环境变量组 / 一个融合算子替换 / 一个代码逻辑点），独立 worktree、独立日志、独占空闲卡。
3. **P5b 叠加**：从冻结基线新建干净集成分支，只按顺序叠加 P4 `accept` 的 patch；一次只加一个。
4. 用 P2/P7 同口径复测：**先测无打点基线**——推理 warmup 1 次 + 3 次测量取 E2E 平均值（抖动 > 5% 无效重采）；训练 20 step（前 10 步 warmup）后 10 步取 `s/step` 平均值。阶段耗时只来自单独的打点拆解，不能替代无打点数字。
5. **增益判定**：相对当前基线提升要显著大于运行间抖动（以 `baseline_stats.py` AB/BA 配对统计 `significant=true` 且超过 `baseline_noise_floor_pct` 为准）；同时通过 P6 安全检查。
6. **两阶段结论**：
   - P5a 通过（P6 通过）→ 写实验报告并交 P4 复核；`accept` 才进入 P5b；
   - P5b 每步通过（性能 + P6）→ 固化到当前集成栈，更新“当前集成基线”；
   - 无显著收益 / 劣化 / P6 失败 → 由 `manage_stack_p5b.py record` 触发快速剪枝（`dropped_subsumed`）或两级专家冲突分诊（先 Tier 1 同专家排查本层前序项，无关再 `escalate` 至 Tier 2 跨专家共享资源），`swap`/`adapt` 须实测通过 `resolve` 硬门禁，高价值冲突对（双方均 `>=5%`）写入 `stack_conflict_pairs[]` 供下轮 `compound_replan`。
7. **逐项实验小报告（强制）**：每项 P5a 实验结束（无论成功、失败还是阻塞）都要写 `experiment_reports/<item_id>.md`，并在 `artifacts/experiment_reports.json` 追加结构化条目：独占卡与卡空闲证据、性能、精度、抖动、`p6_gate`、是否达到 `expected_gain_pct` / `measurement_plan` 的预期、建议。P5 只产出报告，`accept` / `promote_to_full` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive` 由 P4 `npu-optimization-analysis` 独立裁判复核。

## 固化产物

- `experiment_reports/<item_id>.md`：每项 P5a 实验的小报告；`artifacts/experiment_reports.json`：全部实验的结构化汇总（P4 复核输入，含 `p6_gate`）。
- git 仓库：每个最终固化优化点一个 commit，消息格式：`opt(01): attention 改用 npu_fused_infer_attention_score`；非 git 仓库见下节“每点备份与回滚”。
- `artifacts/applied.patch` 可作运行态备份，但正式交付以 P8 的 `patches/NNN-*.patch` + `all.patch` 为准。
- `artifacts/env.applied.sh`：所有已固化环境变量（可 `source`）。
- `optimization_ledger.md`：每次实验/叠加一行，至少包含：
  - `id`、`stage`（P5a / P5b）、`device`（独占卡号与卡空闲证据路径）、`stack_order`；
  - `standalone_gain`（P5a 单点增益）、`stacked_gain`（P5b 相对上一个集成栈的增量）、`cumulative_gain`；
  - `p6_gate.passed` 与关键检查项（精度、显存/OOM、fallback、编译、运行时）；
  - `p4_verdict`（`accept` / `promote_to_full` / `partial_accept` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive`）、`experience_id`（若候选来自经验库）、`experience_result`、原因/证据、精度结论（统一 `cosine ≥ 0.999`）、状态。最终报告以 `stacked_gain` 为准。
- `invasive_candidates.md`：所有未实施的侵入性候选，按预期收益降序；每项含优先级、证据、预期收益及依据、侵入程度、改动位置、工作量、风险、依赖、回退方式（模板见 `assets/invasive-candidates-template.md`）。表头：

  | 优先级 | 优化点 | P4 证据 | 预期收益（依据） | 侵入程度 | 改动位置 | 工作量 | 风险/副作用 | 依赖 | 回退方式 |
  |---|---|---|---|---|---|---|---|---|---|

## 非 git 仓库：每点备份与回滚（用户已确认）

非 git 仓库没有分支/commit 兜底，必须让**每一个优化点都能单独回退**：

1. **P0 完整备份**：`rsync -a --exclude 'perf_reports' <repo>/ perf_reports/<date>/backup_src/`（无 rsync 时用 `tar --exclude='./perf_reports' -cf - . | tar -xf - -C <backup_dir>`），作为最终兜底；记录备份时间与源路径。必须排除 `perf_reports/` 自身，避免递归拷贝。
2. **每点文件级备份**：动手前把本点将修改的文件按原相对路径复制到 `artifacts/backups/<opt_id>/`；在 `artifacts/backups/backup_manifest.json` 记录 `opt_id`、原路径、备份路径、`sha256`、时间、改动范围。
3. **每点 diff 即 patch**：用 `a/<相对路径>`、`b/<相对路径>` 标签生成可 `patch -p1` 的 diff——`diff -uN --label a/<rel> --label b/<rel> artifacts/backups/<opt_id>/<rel> <repo>/<rel> > patches/NNN-<name>.patch`（`-N` 兼容新增文件）；新增文件在 `backup_manifest.json` 记 `change_type: add`；追加 `artifacts/changes.log`（时间、优化点、文件、原因、回退命令）。
4. **回退**：`patch -R -p1 < patches/NNN-*.patch`，或 `cp -a artifacts/backups/<opt_id>/. <repo>/`；回退后核对 `sha256` 与备份一致。
5. 即使某个优化点被否决，也保留其备份、diff 与台账记录，不要删除证据。

## 候选看板（多候选并行筛选时）

单候选循环直接用上面的两阶段模型即可。当 P4 一次给出多个候选、或开启分卡并行筛选时，为每个候选建一行看板，状态用：

| 状态 | 含义 | 与本技能阶段对应 |
|---|---|---|
| `待决策` | 属有损方案（量化/DiT Cache/剪枝）、改分布式启动拓扑/`world_size` 或自定义 C++/AscendC 算子，等用户拍板 | 写入 `invasive_candidates.md`，不进入 P5a |
| `待实现` | 用户已批准（或属无侵入项），尚未实施验证 | 准备进入 P5a |
| `P5a中` | 已分配独占空闲卡与独立 worktree，正在单点实验 | P5a 并行筛选 |
| `P6通过` | P5a 完成且 P6 安全红线通过，等待 P4 复核 | P5a → P4 接口 |
| `P4接受` | P4 复核 `accept`，允许进入 P5b | P5b 叠加候选 |
| `已叠加` | 已串行叠加并通过该步 P2 + P6，`stacked_gain` 已记录 | P5b 完成 |
| `淘汰` | 无效/负收益/精度或 P6 失败/实现失败/被更优方案替代 | 回退并记录 |

看板每行至少记录：`plan_id`、来源（profiling 证据 / 经验库）、方案描述、预期收益、风险、侵入性、互斥组、可叠加性、`standalone_gain`、`stacked_gain`、`p6_gate`、`p4_verdict`、状态、证据链接。

- **互斥组**：同一段代码或同一机制的两种改法互斥（例如“融合算子改写 attention”与“多流切分 attention”、“图模式”与“多流”）。同组最终只能留一个 `已叠加`。
- **可叠加**：必须逐个应用并记录 `stacked_gain`，最终验收前实测组合效果；组合无收益或退化时按 `manage_stack_p5b.py` 两级专家分诊与实测胜者置换处理，高价值冲突对喂给下轮 `compound_replan`。
- **派生**：实施/复核中发现新路径，追加新的 `plan_id`，不覆盖旧候选。

## 何时需要重采 profiling

不是每轮都要重采。判断标准：**现有 profile 还能不能支撑接下来的收益判断**。

需要重采：
- 上一轮改动改变了算子下发时序、计算图结构、dtype 或 layout（多流、融合、图模式、量化基本都属于这类）；
- 现有 profile 与当前代码已对不上，或 reviewer 认为证据不足；
- 切换到新方向/新热点模块；
- 终裁某方案或进入最终验收前（最终代码路径必须有一份同口径的最新 profile 与 baseline 对照；见下文 P7.5）。

可以不重采：
- 只动了开关或参数，未改变算子与计算结构，且仍用同一份数据对照；
- 改动与性能结构无关（纯精度修复、日志等）。

## P7.5 最终全栈 Profile 复核（P8 前硬门禁）

最终验收前，必须证明“所有已采纳优化叠加后的最终代码路径”上机制真实生效、瓶颈按预期迁移，而不是只看单项收益表。

**采集规则**：
- `prof/baseline/`：P2 完成、P5 Warm-start / 环境变量组**之前**采集；原始代码状态（P5 的 O1 若只是最小跑通接入，可包含在基线内并在 manifest 说明），`NPU_TUNE_PROBE=0`；同时供 P3 `T_emp` 与 P4 分析使用。
- `prof/final/`：在 P7 的干净集成分支/工作区（`baseline_commit` + 全部已采纳 patch，内容与最终 `all.patch` 等价）、加载最终环境变量（`artifacts/env.applied.sh` 或 manifest 记录）后采集；`NPU_TUNE_PROBE=0`，无调试代码、无未提交改动。
- baseline/final 必须同 profiler 配置（Level1 + PipeUtilization）、同主 rank、同 warmup、同 active/denoise steps、同输入 shape/dtype/batch；每份 profile 都要有 `manifest.json`，记录环境变量与 purpose。
- profile 只作为机制证据，**profiling run 不作为最终性能数字**；最终性能仍取 P7 第 2 步的打点关闭复测。

**判定流程**：
1. 汇总 baseline/final 的 `step_trace_time.csv`（Computing / Communication / Free）、Task Type 占比、Top-N kernel/算子、AICPU/CPU fallback、HCCL/memcpy 变化，写入 `final_profiling_analysis.md`。
2. 在 `optimization_verification.md` 为每个已采纳优化点记录：预期 profiling 签名、baseline 证据、final 证据、逐点性能收益、状态。
3. 状态定义：`verified`（预期签名出现且指标改善）、`mechanism_verified`（预期机制出现但整体指标被其他变化掩盖；留存必须附前置 `enabler` 依赖或 P7/全栈 E2E 净收益证据）、`time_only`（profile 无可见机制，但有 P7 同卡成对性能证据）、`failed`（预期机制未出现且无性能证据）。
4. **门禁**：`failed` 项不得计入“有效优化”，必须回查并回滚；`time_only` 项必须附 P7 的成对性能证据，不能只凭历史数据。复核结论同步到 `optimization_ledger.md` 和报告第 7 节。

## 最终验收清单（P8 前）

- [ ] P5a 每项都有独占空闲卡记录（`cards_before.json` / `cards_after.json`），无多任务共用卡；
- [ ] P5a 每项都有 `standalone_gain`、`p6_gate` 与 `experiment_reports/<id>.md`；
- [ ] 只有 P4 `accept` 项进入 P5b；`promote_to_full` / `retry` / `rollback` / `replan` / `compound_replan` / `inconclusive` 均有处置记录；
- [ ] P5b 每个叠加步骤都有 `stacked_gain`、累计收益、P2 同口径复测与 P6 重检记录；
- [ ] 看板无 `待实现`/`待决策`/`P5a中` 遗留（待决策项必须明确“本次不实施”并写进报告）；
- [ ] 所有 `已叠加` 项已在最终代码路径真实生效；
- [ ] 所有 `淘汰` 项已回退或开关已关闭；
- [ ] 互斥组状态自洽；
- [ ] 可叠加组合已实测；
- [ ] 基线为无打点基线：推理 1 warmup + 3 次平均且 E2E 抖动 ≤ 5%，训练 20 step 后 10 步平均，且 `baseline_stats.json` 有记录；
- [ ] 精度/功能满足初始口径；
- [ ] 最终性能与 baseline 同场景、同口径对比（打点关闭），且来自串行叠加后的全栈复测；
- [ ] `prof/baseline/` 与 `prof/final/` 均存在，manifest 同口径（配置、rank、warmup、active/denoise steps）；
- [ ] `final_profiling_analysis.md` 与 `optimization_verification.md` 已完成，所有已采纳项无 `failed`，`time_only` 有 P7 成对性能证据；
- [ ] 确认无法再派生出仍有潜在收益的新候选。

## 冲突与待决策（一定交人工）

典型：
- `PYTORCH_ALLOC_CONF` 与 `PYTORCH_NPU_ALLOC_CONF` 互斥（同义，不能同设）。
- 融合算子与 dtype/精度要求冲突（如 `npu_rms_norm` 只接受 fp16/bf16 输入，与 fp32 精度要求冲突）。
- 两个优化互相抵消（一个改善通信、一个破坏重叠）。
- 有损方案、改变分布式启动拓扑或自定义 C++/AscendC 编译算子（`invasive_candidates.md` 中的待决策项）。

处理：在台账标 `[!] 待决策`，汇总成决策清单给用户（列：冲突点、各方案收益/代价、建议），等用户选择后再动。

## 循环终止

达标（目标指标满足）或无更多 4-Expert 无损收益（按 `sop_state.py next-round` 5 项停机条件收敛）时停止；剩下的侵入性/待决策项按预期收益降序进入最终报告，不自动实施。

## 一轮的伪代码

```text
# P5a：并行单点筛选
freeze baseline_after_warmstart
for each candidate in optimization_analysis.items (warmstart first, then priority_rank):
    spawn one Agent with one dedicated idle card and isolated worktree
    assert check_cards(device).process_count == 0
    control, candidate = paired_run(same card, same input, baseline_after_warmstart)
    standalone_gain = measure_gain(control, candidate)
    p6_gate = p6_checks(precision, memory, fallback, compile, runtime, rollback)
    write experiment_reports/<id>.md + artifacts/experiment_reports.json (含 p6_gate)
    assert check_cards_after(device) has no residual process

# P4 实验复核（独立裁判，可流式）
verify_frozen_anchors()  # sop_state.py verify-frozen
for each report:
    # P5a 推荐 L1 快筛 (tier=screen) + AB/BA 配对统计 (baseline_stats.py --control --candidate)
    verdict = independent_review(report, expected_gain_pct, measurement_plan, p6_gate, max_retries=2)
    # accept (incl. partial_accept) / promote_to_full / retry / rollback / replan (incl. compound_replan) / inconclusive

# P5b：manage_stack_p5b.py 串行叠加（跨层 Layer 0->4，同层按 P5a 实测降序）
stack_state = manage_stack_p5b.init(out_dir)
integration = clean_worktree(baseline_commit + warmstart)
for each accepted in stack_state.queue:
    apply_patch(integration, accepted.patch)
    stacked_gain, sig = paired_run(control=integration_before, candidate=integration_after, tier="full")
    p6_gate = p6_checks(...)
    outcome = manage_stack_p5b.record(item_id, stacked_gain, significant=sig, p6_passed=p6_gate.passed)
    if outcome in ("kept", "kept_enabler"):
        integration = integration_after
    elif outcome == "dropped_subsumed":
        revert_last_patch()
    else:  # triage_intra_expert (Tier 1) -> optional escalate -> triage_cross_expert (Tier 2)
        proposal = dispatch_expert_triage(stack_state.pending_triage)
        # swap/adapt 必须在干净 worktree 实测 S\{X}+B 且 p6_passed=True、gain > current 才能通过 resolve 硬门禁
        manage_stack_p5b.resolve(item_id, action=proposal.action, measured_evidence=proposal.evidence)

# 多轮瓶颈迁移（P5b 结束后，硬上限 max_rounds=3）
decision = sop_state.next_round(
    round_gain_pct, min_round_gain_pct=1.0,
    current_metric_ms=stacked_ms, remaining_candidates=remaining, has_replan=has_compound_replan
)
# continue -> 采集 prof/round_<k>/ 并运行 profile_compare.py -> plan_p4_scouts.py plan/merge 增量深扫
# stop_slo_met / stop_roofline_ceiling / stop_exhausted / stop_stagnated / stop_max_rounds -> 进入 P7

# P7/P7.5：最终全栈复测与机制复核
final_profile = collect_and_compare("prof/baseline", "prof/final")  # 同配置、probe 关闭
write_final_profiling_analysis(final_profile)
write_optimization_verification_matrix(final_profile)
```
