# 多 Agent 协作架构（L0 薄总控 + L1 独立队列管家 + L2 一次性纯净 Worker）

本技能采用 **「L0 薄总控（Thin Orchestrator）+ 一次性纯净阶段 Worker + L1 独立队列管家（Queue Coordinator Sub-Orchestrator）托管的四权分离异步 FIFO 流水线 + 阶段八 P5b Layer 0→4 串行叠加 + 最多 3 轮自动重采闭环」** 架构。

仅在以下情况优雅降级为 `single_agent` 顺序执行，并在 `<out_dir>/agent/plan.md` 记录原因：
- 用户明确要求单 Agent；
- 运行宿主不支持子 Agent；
- 任务仅为单点局部子流程（如仅跑 P1 或 `precision_compare`）。

---

## 1. 三级隔离与四权分离角色总表

| 层级 | 角色 | 执行形态 | 负责阶段 | 核心职责 | 严禁动作 | 主要产出 |
|---|---|---|---|---|---|---|
| **L0** | **Root 主 Agent（薄总控）** | 常驻单 Agent（目标上下文 20k–40k） | R0–R2、全部 `dispatch-pack` 发作业、`validate_artifacts` 收作业、用户拍板、P8 `--prune` | 唯一对接用户拍板（缺参/硬件异常/`marginal`/`infeasible`/有损授权）；跑轻量确定性脚本；发作业与亲手硬验收；维护 `state.json` 与 `running_notes.md`（≤50 行）；阶段五/六/七**仅发 1 次给 L1 管家、仅收 1 次排空答卷** | 不亲自读大仓源码或跑长日志；不参与队列高频轮询；不轻信 Worker 口头汇报 | `agent/state.json`、`agent/running_notes.md`、`final_report.html`、`patches/` |
| **L2** | **阶段 Workers（P0/P1/P2/P3/P4-Prof/P5b/P7/P7.5/P8）** | 一次性纯净子 Agent（干完即毁） | 各自单一阶段 | 仅读 `dispatch-pack` 给出的 1 个子 Skill + 精确上游产物 + `running_notes.md` + 本阶段隔离经验；把脏日志与试错留在临时上下文；收尾交 ≤30 行 `handoff`（含 `pitfalls[]`） | 严禁改 `state.json`、`frozen_files.json`、验收阈值或自宣告阶段通过 | 各阶段产物 + `agent/handoffs/<stage>_r<round>_handoff.md` |
| **L1** | **Queue Coordinator Sub-Orchestrator（独立队列管家）** | 每轮新建 1 个 | 阶段五/六/七（P4 侦察 + P5a + 原专家复核） | 全权托管本轮异步 FIFO 流水线：并发拉起 4× Scout → 维护 `artifacts/opt_queue.json` → 单并发逐项拉起 Executor → 每项交卷并发拉起独立 Hard-Gate Verifier → 门禁落盘后并发拉起原专家 Reviewer → 排空合闸导出 P5b | 不自己做单点实验也不自己做硬门禁校验；不绕过 `max_revisions=2` 或预算上限 | `artifacts/opt_queue.json`、`artifacts/opt_queue_p5b_export.json` |
| **L2** | **Scout Workers（阶段五，4 专家）** | 最多 4 并发只读 | 阶段五（P4 优化点深扫） | 按 `scout_plan.json` 覆盖全部 `>=5%` 组件，边分析边调用 `opt_queue.py enqueue` 入 FIFO 队列（入队即拦截有损），完结跑 `mark-scout-done` | 只读不上卡、不改代码、不漏扫 `>=5%` 组件 | `artifacts/p4_scouts/scout_<role>.json`、`opt_queue.json` |
| **L2** | **Executor Worker（阶段六）** | **严格单并发，每项新建即毁** | 阶段六（单点实测 + P6） | 按 FIFO `claim` 认领队头 1 项，基于冻结 Layer 0 基线在独立 worktree + 独占空闲卡上做单变量 AB/BA 实测与 P6 红线检查，`complete-exec` 释放槽位后立即销毁 | 严禁同时跑多个实验；严禁执行有损项或跨层改动 | `experiment_reports/<id>.md`、`artifacts/experiment_reports.json` |
| **L2** | **Hard-Gate Verifier Worker（独立硬门禁）** | **每项新建即毁（与阶段六异步并行）** | 阶段六→七衔接 | 专职运行 `verify-frozen` + `check_experiment_reports.py` + `opt_queue.py gate-check` 写入不可绕过的客观 `hard_gate`（**绝不由 Root 主 Agent 或队列管家代跑**） | 严禁放行 `p6_gate=false`、精度 `<0.999`、抖动 `>5%`、锚点漂移或 `tier=screen` 直进 P5b | `opt_queue.json` 中 `hard_gate` |
| **L2** | **Original Expert Review Workers（阶段七）** | **多并发（原提出专家）** | 阶段七（复盘与回流） | 基于客观 `hard_gate` 与实测数据提交 `accept` / `discard` / `revise`（改版须带非空 `delta_from_prev` 且 `revision <= 2`） | `hard_gate.allow_accept=false` 时严禁 `accept`；不得冒充其他专家复核 | `opt_queue.json` 中 `review_decision` |

---

## 2. 协作主流程与异步 FIFO 流水线

```mermaid
flowchart TD
    U["用户需求"] --> R0["L0 主 Agent: R0-R2 路由 / 门禁 / 冷启动召回"]
    R0 --> P0["L2 Worker-P0 -> 主控 validate P0 + freeze"]
    P0 --> P1["L2 Worker-P1 -> 主控 validate P1"]
    P1 --> P2["L2 Worker-P2 -> 主控 validate P2 (抖动<=5% + prof/baseline)"]
    P2 --> P3["L2 Worker-P3 -> 主控 validate P3 (异常/SLO阻断交用户)"]
    P3 --> P4P["L2 Worker-P4-Prof -> profiling_analysis + profile_summary.json"]
    P4P --> QC["L1 Queue Coordinator (仅派发1次，主控零轮询)"]

    subgraph ASYNC["L1 托管异步 FIFO 流水线 (四权分离)"]
        S5["阶段五: 4x Scout Workers 并发只读 enqueue (入队拦截有损)"]
        Q[("FIFO 队列 artifacts/opt_queue.json")]
        S6["阶段六: Executor Worker 单并发 claim (每项新建即毁)"]
        VG["独立 Hard-Gate Verifier Worker (每项新建即毁)"]
        S7["阶段七: 原专家 Review Workers 多并发 (accept/discard/revise)"]
        S5 --> Q --> S6 --> VG --> S7
        S7 -- "revise (revision<=2 + delta)" --> Q
    end

    QC --> ASYNC
    ASYNC --> VQ["L0 主 Agent 一次性收卷: opt_queue audit + verify-frozen + export-p5b"]
    VQ --> P5B["L2 Worker-P5b (每轮新建): 阶段八 Layer 0->4 串行叠加 + Tier1/2 冲突分诊"]
    P5B --> LOOP{"L0 主 Agent: validate P5 + next-round (<=3轮)"}
    LOOP -- "continue: 采 prof/round_<k>" --> P4P
    LOOP -- "stop / 达标" --> P7["L2 Worker-P7 / P7.5: make_patches -> verify_stack -> 精度 -> prof/final"]
    P7 --> P8["L2 Worker-P8: final_report -> R4 -> R5 harvest_experience"]
    P8 --> END["L0 主 Agent: validate P8/R5 -> finalize_deliverables --prune -> 汇报用户"]
```

---

## 3. 薄总控派单、接力与返工熔断规范

### 3.1 自动派单与硬坑接力（`sop_state.py`）
- 初始化：`sop_state.py init --orchestration-mode thin_orchestrator` 自动创建 `agent/context_packs/`、`agent/handoffs/` 与 `agent/running_notes.md`。
- 派单前：`sop_state.py dispatch-pack --out-dir <out_dir> --stage <P0|P1|P2|P3|P4_prof|P4_P5a_queue|P4_scout|P5a|P4_review|P5b|P7|P7.5|P8>` 自动生成 `<out_dir>/agent/context_packs/<stage>_r<round>.md`。
- 收卷后：主 Agent 亲手跑 `validate_artifacts.py --stage <Px>` 与 `verify-frozen`；从 Worker `handoff` 的 `pitfalls[]` 摘录新硬坑，调用 `sop_state.py note --out-dir <out_dir> --stage <Px> --text "..."` 追加写入 `agent/running_notes.md`（自动去重、硬限 **≤ 50 行**，超限 FIFO 淘汰）。
- 派发子 Agent 统一基于 `assets/context-pack-template.md`（由 `sop_state.py dispatch-pack` 自动生成）；收尾交接基于 `assets/handoff-template.md`；前置验收清单见 `assets/acceptance-checklist.md`；P0 模型结构模板见 `assets/model-info-template.json`。
- **返工熔断**：验收失败时，主 Agent 仅退回精简 `errors[]` 让该阶段 Worker 返工，**最多 2 次**；第 3 次仍失败立即阻断并上报用户。

### 3.2 嵌套派发能力降级（Fallback）
- 若运行宿主平台不支持 L1 子 Agent 再拉起 L2 孙 Agent，自动降级为：主 Agent 仅调用 `opt_queue.py next-action --out-dir <out_dir>` 读取极简 JSON 调度指令派发底层 Worker，**严禁主 Agent 读取任何单点实验长日志或代码 diff**。

---

## 4. 四专家职责与 `opt_queue.py` 核心防线

4 个无损领域专家的详细负责范围、严禁动作与 Prompt 模板统一维护在 **`skills/npu-op-optimize/references/expert-agents.md`**，此处不重复拷贝。

| Layer | 专家角色 | 精度门禁 | 核心边界（默认 `lossless_only=true`） |
|---:|---|---|---|
| 1 | `cpu_host` | `lossless` | 消同步、冗余消除、静态缓存、DataLoader 与框架调度减负 |
| 2 | `npu_compute` | `op_approx` / `lossless` | 融合算子、消 AICPU/TransData/Cast、FP16 NZ、16/32 对齐、`npu_prefetch` |
| 3 | `comm_parallel` | `lossless` / `op_approx` | 仅 `world_size > 1` 激活；无损通信计算掩盖与 HCCL 调优 |
| 4 | `memory_graph` | `lossless` / `op_approx` | 静态图捕获（ACLGraph/`npugraph_ex`）、常驻 Hook、重计算与碎片治理 |

### 4.1 队列三重熔断与硬门禁锁死
1. **入队即拦截有损**：`opt_queue.py enqueue` 读取共享 `assets/expert_rules.json`，量化/DiT Cache/稀疏剪枝直接分流 `deferred_lossy_items[]`。
2. **硬门禁不可绕过**：`opt_queue.py gate-check` 校验 `frozen_ok`、`exec_status==completed`、`p6_passed`、精度、抖动 `≤5%` 与统计显著性（或合规 `enabler`）；`tier=screen` 强制自动追加 `tier_required=full` 跟进项（不消耗 `revision`），禁止直进阶段八；不通过项硬锁死禁止 `accept`。
3. **防死循环三重熔断**：单点 `max_revisions = 2`（最多测 `v1/v2/v3`）、`revise` 必填且去重 `delta_from_prev`、全局 `max_experiments`（默认 24）封顶。
4. **排空合闸（Drain Barrier）**：仅当 `scouts_active == 0 && queued == 0 && running == 0 && awaiting_hard_gate == 0 && in_review == 0` 时合闸，交回主 Agent 亲手 `audit` + `verify-frozen` + `export-p5b`。

---

## 5. 阶段六隔离托管与异常处理

每个阶段六 Executor 仍须通过 `skills/npu-op-optimize/scripts/manage_worktree_lease.py` 获取独占卡锁、隔离 worktree 与独立 `ASCEND_OPP_CACHE`，并在开工前后运行 `check_cards.py`：

| 场景 | 处理方式 |
|---|---|
| `check_cards.py` 显示卡被占用 | 不得 `kill` 外部进程；记录 PID/HBM 并上报换卡或等待释放 |
| `manage_worktree_lease.py run` 超时（`exit 124`） | 强杀进程组，留存日志后 `complete-exec --status failed` 并 `release` |
| `opt_queue.py gate-check` 判 `allow_accept=false` | 原专家仅允许 `discard` 或带 `delta_from_prev` 的 `revise`（`revision <= 2`） |
| P5b 叠加后无收益/劣化或冲突 | 运行 `manage_stack_p5b.py record` 触发快速剪枝或 Tier 1→Tier 2 专家冲突分诊与实测胜者置换 |
| P7.5 某已采纳项状态为 `failed` | 不得计入有效优化，回查并回滚后重采 `prof/final/` |
