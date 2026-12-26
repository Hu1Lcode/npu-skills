# 多 Agent 协作架构（总控串行 + P4 4-Expert 侦察 + P5a 并行筛选 + P4 独立裁判）

本技能采用 **「主 Agent 单线程编排 + P4 4-Expert 并发只读侦察 + P5a 4-Expert 无损并行筛选 + P4 独立裁判（含高潜耦合派生） + P5b Layer 0→4 严格串行叠加 + 最多 3 轮自动重采闭环」** 架构。

仅在以下情况优雅降级为纯单 Agent 顺序执行，并在 `<out_dir>/agent/plan.md` 记录原因：
- 用户明确要求单 Agent；
- 运行环境不支持子代理 / 并行执行；
- 任务仅为单点局部子流程（如仅跑 P1 或 P2）。

---

## 1. 角色总览

| 角色 | 执行形态 | 负责阶段 | 核心职责 | 严禁动作 | 主要产出 |
|---|---|---|---|---|---|
| **主 Agent（SOP 总控 / 架构师）** | 单 Agent 严格串行 | R0–R2、P0–P3、P4 合并立项、P5 前置路由、P5b、P7/P7.5、P8/R5 | 统一输入门禁与经验召回；冻结只读锚点（SHA-256）；委派 P1–P4 子 Skill；运行 `plan_experts.py` 生成 Wave 1/2 租约并冻结 Layer 0；由 `manage_stack_p5b.py` 按 **Layer 0 → 1 → 2 → 3 → 4**（同层 P5a 实测降序）串行叠加 `accept` 项并托管 Tier 1/Tier 2 专家冲突分诊与实测胜者置换；验收 P7/P7.5；运行 `finalize_deliverables.py --prune` 收口并做 R5 经验回收 | 不越权绕过 P3/P6 硬门禁；不在 P5b 混入未复核补丁；不篡改冻结锚点 | `agent/state.json`、`artifacts/expert_plan.json`、`optimization_ledger.md`、`final_report.html`、`patches/` |
| **P4 4-Expert 只读侦察子 Agent** | **多 Agent 只读并发**（CPU 无卡并行） | P4 优化点深扫（Round 1–3） | 由 `plan_p4_scouts.py plan` 分配组件矩阵（覆盖全部 `>=5%` 组件），分域深挖无损优化点，经 `merge` 校验双轨阈值与覆盖率 | 只读源码与 Profile，不改代码不上卡；严禁遗漏 `>=5%` 次级组件 | `artifacts/p4_scouts/scout_<role>.json` |
| **P5a 4-Expert 无损专家子 Agent** | **多 Agent 并行**（Wave 1 真并行 / Wave 2 多卡独占） | P5a 单点筛选 + P6 单点红线 | 按 `artifacts/expert_plan.json` 切片，执行**全部无损可开关改动**（不限 env/简单融合），独占卡+隔离 worktree+AB/BA 配对测速（抖动 `≤ 5%`）与 P6 红线检查 | 严禁执行有损方案（量化/DiT Cache/剪枝）、改分布式拓扑或自定义 C++ 算子；严禁跨层改动 | `experiment_reports/<item_id>.md`、`artifacts/experiment_reports.json`（含 `expert_role`、`edit_layer`、`p6_gate`） |
| **P4 独立裁判 Agent** | **独立 Agent（与 P5a 解耦）** | P4 实验复核（`experiment_review`） | 先跑 `sop_state.py verify-frozen` 校验锚点未漂移，再调用 `npu-optimization-analysis/scripts/review_experiment_reports.py`，对照预期收益、AB/BA 95% 置信区间、`baseline_noise_floor_pct` 与 `p6_gate` 做出裁决 | 严禁由 P5a 实施子 Agent 自审自批；严禁放行 `p6_gate.passed=false` 的项 | `experiment_review.md`、`artifacts/experiment_review.json` |

---

## 2. 协作主流程（与 P0–P8 映射）

```mermaid
flowchart TD
    U[用户目标 / 约束] --> M0["主 Agent（单）: R0-R2 入口 + P0 建档/冻结锚点"]
    M0 --> M1["主 Agent（单）: P1 调用链 -> P2 无打点基线(抖动<=5%) + prof/baseline"]
    M1 --> P3["主 Agent（单）: P3 硬件校准 + Roofline v2.0 三层下界"]
    P3 --> SCOUT["P4 4-Expert 并发只读侦察: route_task(--stage P4) + plan_p4_scouts.py plan/merge"]
    SCOUT --> PLAN["主 Agent（单）: plan_experts.py (默认无损拦截 + 冲突组 + Wave 1/2)"]
    PLAN --> W0["主 Agent（单）: Layer 0 Warm-start 环境变量组（冻结 P5a 起点）"]

    subgraph P5A["P5a · 4-Expert 无损并行筛选（manage_worktree_lease.py 硬隔离）"]
        W1["Wave 1 (parallel_single_card): cpu_host(L1) / npu_compute(L2) / memory_graph(L4 单卡)"]
        W2["Wave 2 (exclusive_multi_card): comm_parallel(L3) / memory_graph(L4 多卡)"]
        W1 --> W2
    end

    W0 --> W1
    P5A -- "experiment_reports/<id>.md + JSON + p6_gate" --> JUDGE["P4 独立裁判 Agent: verify-frozen + review_experiment_reports.py"]
    JUDGE -- "retry / promote_to_full" --> P5A
    JUDGE -- "compound_replan" --> SCOUT
    JUDGE -- "仅 accept 项" --> P5B["主 Agent（单）: P5b manage_stack_p5b.py (Layer 0->4, 同层降序 + 2级专家分诊/置换)"]
    P5B --> LOOP{"sop_state.py next-round (<=3轮)"}
    LOOP -- "continue: 采 prof/round_<k>/" --> SCOUT
    LOOP -- "stop / 达标" --> P7["主 Agent（单）: P7/P7.5 全栈精度 + Shape 泛化 + prof/final 对比"]
    P7 --> P8["主 Agent（单）: R5 经验回收 -> finalize_deliverables.py --prune"]
```

---

## 3. 交接规范（Artifact-First）

```text
<out_dir>/agent/
├── state.json                 # 全局状态机、execution_profile (full/lite)、frozen_files、iteration
├── plan.md                    # 阶段清单与降级说明（如启用单 Agent 降级）
├── route.json                 # R0 路由结论
├── experience_recall.json     # R2 强制经验召回
├── input_check.json           # R1 输入门禁
├── result_summary.md          # R4 统一结果摘要
├── experience_candidates.json # R5 经验候选
└── experience_harvest.json    # R5 经验回收结果
```

- 派发子 Agent 时使用 `assets/context-pack-template.md` 组装最小充分上下文（只传关键结论、路径与切片，不粘贴完整 transcript）。
- 子 Agent 收尾时使用 `assets/handoff-template.md` 输出结构化交接摘要，写明 `experience_id`、证据路径与未决风险。

---

## 4. P5a 四专家分工与波次卡租约调度

4 个无损领域专家的详细负责范围、严禁动作、Ascend NPU 访存受限两层优化原则（HBM 减少往返 vs 片上 UB `npu_prefetch` / double-buffer / 16-32 对齐）及可直接派发的 Prompt 模板统一维护在 **`skills/npu-op-optimize/references/expert-agents.md`**，此处不重复拷贝。

| Layer | 专家角色 | 租约模式 | 精度门禁 | 触发规则（`plan_experts.py`） |
|---:|---|---|---|---|
| 1 | `cpu_host` | `single_card` | `lossless` | `free_ms > 0`、`launch_or_latency_bound >= 5%` 或存在 Host/IO 项 |
| 2 | `npu_compute` | `single_card` | `op_approx` / `lossless` | `eliminable_overhead >= 3%`、`memory_bound >= 10%`、`vector_compute >= 10%`、`cube_compute > 0` 或存在融合/算子项 |
| 3 | `comm_parallel` | `multi_card_exclusive` | `lossless` / `op_approx` | 仅 `world_size > 1` 且满足通信阈值或存在并行项（单卡自动裁剪） |
| 4 | `memory_graph` | 单卡 `single_card` / 多卡 `multi_card_exclusive` | `lossless` / `op_approx` | `oom_detected`、`hbm_peak_pct >= 80%`、`launch_or_latency_bound >= 10%`、`mode == training` 或存在图/显存项 |

### 4.1 确定性沙箱托管（硬约束）

每个 P5a 子 Agent 必须通过 `skills/npu-op-optimize/scripts/manage_worktree_lease.py` 托管生命周期，严禁手工裸跑争卡：

```bash
# 1. 获取卡锁 + 创建隔离 worktree + 独立 ASCEND_OPP_CACHE（撞卡直接 exit 2）
python skills/npu-op-optimize/scripts/manage_worktree_lease.py acquire \
  --out-dir <out_dir> --item-id <item_id> --devices <devs> --repo <repo> --mode git-worktree

# 2. 在隔离环境带超时执行（自动注入 ASCEND_RT_VISIBLE_DEVICES / ASCEND_OPP_CACHE，超时 exit 124 强杀整组）
python skills/npu-op-optimize/scripts/manage_worktree_lease.py run \
  --out-dir <out_dir> --item-id <item_id> --timeout 600 -- <cmd...>

# 3. 释放卡锁并清理临时 worktree
python skills/npu-op-optimize/scripts/manage_worktree_lease.py release \
  --out-dir <out_dir> --item-id <item_id>
```

- 开工前与收尾后必须运行 `scripts/check_cards.py --devices <devs>` 确认 `process_count == 0` 且无残留进程。
- **Wave 1** 空闲卡数少于单卡专家数时自动拆分为多个 `sub_waves` 轮转；**Wave 2** 按子波次串行独占 `devices[:world_size]`。
- 同一实验的 `control` 与 `candidate` 必须在**同一张/同一组卡**上背靠背 AB/BA 交替执行，抖动阈值默认 **`≤ 5%`**（`baseline_stats.py` 同时输出 `cv_pct` 与 `noise_floor_pct`）。

---

## 5. 质量控制与防作弊（Anti-Gaming）

1. **提案与裁判解耦**：P5a 实施方不得自行判定 `accept`；必须经独立的 P4 裁判 Agent 运行 `review_experiment_reports.py` 裁决。
2. **只读锚点冻结**：P0 使用 `sop_state.py freeze` 锁死评测/参考文件 SHA-256，P4 复核、P5、P7、P7.5 与 P8 强制执行 `verify-frozen`。
3. **无损门禁双向校验**：`check_experiment_reports.py` 自动联动 `expert_plan.json`——豁免 `deferred_lossy_items` 与 `unassigned_items`，同时反向报错拦截任何越权执行有损项或 `expert_role` 不一致的报告。
4. **冲突组预检与串行归因**：`plan_experts.py` 输出 `conflict_groups[]`；P5b 由 `manage_stack_p5b.py init` 按 `Layer 0 → 1 → 2 → 3 → 4`（同层 P5a 实测降序）逐 patch 叠加并先 `git apply --check`，每步复测 P2 完整 E2E（`tier=full`）+ P6 安全红线；无显著收益/劣化/P6 失败时触发 Tier 1 同专家 → Tier 2 跨专家共享资源分诊，`swap`/`adapt` 须实测通过 `resolve` 硬门禁，高价值冲突对写入 `stack_conflict_pairs[]` 供下轮 `compound_replan`。
5. **验收标准前置**（清单见 `assets/acceptance-checklist.md`）：精度门禁（`lossless` / `op_approx` / `algorithmic`）、抖动阈值（默认 `5%`）与预期收益区间必须在实验前冻结，不得在看到结果后下调。

---

## 6. 失败与异常处理

| 场景 | 处理方式 |
|---|---|
| `check_cards.py` 显示目标卡被占用 | 不得 `kill` 外部进程；记录 PID/HBM 并上报主 Agent 换卡或等待释放 |
| `manage_worktree_lease.py acquire` 返回 `exit 2` | 卡锁冲突，严禁强抢；按 `waves` 子波次排队重试 |
| `manage_worktree_lease.py run` 超时（`exit 124`） | 进程组已强杀；留存日志与 `status=failed`/`blocked` 实验报告，再 `release` |
| P5a 触发 `p6_gate.passed=false` 或精度未过 | 如实落报告，不得进入 `accept`；由 P4 判定 `retry` 或 `rollback` |
| P5b 叠加后无收益/劣化或冲突 | 运行 `manage_stack_p5b.py record` 触发快速剪枝或 Tier 1→Tier 2 专家冲突分诊，实测胜者置换（`swap`/`adapt`）或放弃（`drop`），高价值冲突对自动喂给下轮 `compound_replan` |
| P7.5 某已采纳项状态为 `failed` | 不得计入有效优化，回查并回滚后重采 `prof/final/` |
