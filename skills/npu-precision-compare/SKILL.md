---
name: npu-precision-compare
description: >-
  Use when comparing tensor, image, or video outputs for Ascend NPU precision
  alignment (cosine, PSNR, SSIM) or locating divergent layers via hooks.
metadata:
  author: Hu1Lcode
  tags:
    - ascend-npu
    - precision
    - accuracy-alignment
    - verification
    - tensor-compare
---

# NPU Precision Compare（精度对比与逐层对齐排查）

## Purpose

对 Ascend NPU 与标杆（或优化前基线 vs 优化后候选）的张量、图像、视频输出进行标准化精度对比（主判据 `cosine >= 0.999`，辅以 `max_abs_diff`、`mean_abs_diff`、`rel_l2` 及图像/视频 PSNR/SSIM）；当输出级精度不达标时，使用 forward hook 做逐层 dump 对比，定位首个出现精度偏差的模块。

本技能可**独立运行**（广泛用于日常精度对齐、跨卡/跨框架/跨版本数值比对、量化或融合算子验收），也可作为 `npu-model-tuning` SOP 的精度硬门禁。

## Input / Output Contract

统一输入定义见 [docs/task-input-contract.md](../../docs/task-input-contract.md)。独立调用时先运行 `python <skills_root>/npu-model-tuning/scripts/check_task_inputs.py --task precision_compare --mode <mode> --reference <ref> --candidate <cand> --out-dir <out_dir>`；也可提供恰好两组 `--run-command`；缺失必填项时按 `<out_dir>/agent/input_request.md` 询问用户，禁止猜测。

### Required Inputs（二选一）
- **L1**：`task=precision_compare`、`mode`、`out_dir`（需用户确认）；
- **文件/目录对比模式（L2）**：参考输出路径（`reference`）与候选输出路径（`candidate`），支持 `.pt` / `.pth` / `.npy`、`.png` / `.jpg` / `.bmp`、`.mp4` / `.avi` / `.mov` 或包含同名文件的目录；
- **逐层排查模式（L2）**：模型代码目录、两组运行配置/开关与固定输入样本（固定 seed 与 deterministic 条件）。

### Optional Inputs
- `<out_dir>/pipeline_breakdown.md`（逐层排查时快速确定需要挂载 hook 的关键模块）；
- 自定义精度阈值（默认主判据 `cosine >= 0.999`）。

- `<out_dir>/agent/experience_recall.json`：Step 0 / R2 强制召回的精度坑点与算子 caveat 经验（无命中为空数组 `[]`）。

### Standardized Outputs
- `<out_dir>/precision_report.md`：**阶段可读分析报告**（含 PASS/FAIL 结论、对齐条件、cosine/max_abs_diff/rel_l2/PSNR/SSIM 对比表，以及未达标时的逐层偏差轨迹与根因分析）；
- `<out_dir>/artifacts/precision/precision_report.json`（或用户指定的 `--json` 路径）：结构化指标数据（机器可读）；
- 逐层排查模式下：首个异常层报告（层名、输入/输出 cosine 与误差变化轨迹）；
- `<out_dir>/agent/result_summary.md`：R4 统一结果摘要（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`）；
- `<out_dir>/agent/experience_candidates.json`、`<out_dir>/agent/experience_harvest.json`：R5 经验回收候选与沉淀结果（无经验时候选为 `[]`）。

## Instructions

详细精度判据、训练监控口径与逐层 hook 方法请先阅读 `references/precision-validation.md`。

0. **Recall prior experience（Step 0 · 经验召回，强制）**：在任何精度比对动作之前运行
   `python <skills_root>/npu-model-tuning/scripts/route_task.py --task precision_compare --out-dir <out_dir> --query "<精度/cosine/融合算子/模型>"`。
   该脚本读取 `agent/input_check.json`，按 task 映射召回 `optimization` 与 `roofline_profiling` 域历史算子舍入误差、dtype 降级与精度对齐经验，写入 `<out_dir>/agent/experience_recall.json` 与 `agent/route.json`；上游已有召回结果时复用（`--force-recall` 可刷新）。无命中时写入空数组 `[]` 并标记 `no_match`，**不得跳过**。命中条目仅作候选假设，须以当前比对实证为准。
1. **统一对齐前置条件**：确保 reference 与 candidate 使用**相同随机种子、相同输入样本、相同步数与配置**；训练精度比对使用固定数据 batch。
2. **执行输出级对比与多 Shape 泛化门禁**：
   - 运行 `scripts/compare_outputs.py <ref> <cand> --gate-tier <lossless|op_approx|algorithmic> --json <out_json>`（省略 `--gate-tier` 时默认启用 `cosine >= 0.999` + 全有限值校验）；支持单文件与同名目录递归对比；
   - 默认主判据：`cosine >= 0.999`；`max_abs_diff`、`mean_abs_diff`、`rel_l2` 作为辅助定位指标；图像/视频同步检查 PSNR / SSIM 与采样帧视觉差异；
   - 若涉及 ACLGraph / 静态图 / 动态分辨率优化，须额外运行 `scripts/check_shape_generalization.py --input <runs.json> --out <out_dir>/artifacts/precision/shape_generalization.json` 校验多 Shape 冒烟无重编译风暴、无 OOM 与无精度回归。
3. **训练场景不变量与曲线监控**：除固定 batch 前向输出 `cosine >= 0.999` 外，必须运行 `scripts/check_training_invariants.py --baseline <base_meta.json> --candidate <cand_meta.json> --json <out_dir>/artifacts/precision/training_invariants.json` 核验 Global Batch Size、优化器步数、dtype/AMP 一致性以及 loss / grad_norm 有限性，连续观察若干 step 的曲线无持续偏离或发散。
4. **未达标时逐层定位**：
   - 若 `cosine < 0.999` 或出现明显视觉/数值异常，按 `references/precision-validation.md` 注册 forward hook 导出关键模块输出；
   - 按执行顺序逐层运行 `scripts/compare_outputs.py`，定位首个 `cosine` 显著下跌的层，检查 dtype 转换、融合算子累加精度、mask/layout 差异。
5. **输出结论**：写入 JSON 数据并生成人类可读的 `<out_dir>/precision_report.md`（含 `PASS`/`FAIL` 结论、指标对比表、训练曲线观察与异常层定位）。
6. **Summarize（R4 结果摘要）**：写 `<out_dir>/agent/result_summary.md`（模板见 `<skills_root>/npu-model-tuning/assets/result-summary-template.md`），汇总 `cosine`/结论、异常层（如有）、经验使用情况与输出件路径。
7. **Harvest experience（R5 经验回收）**：复盘本次执行，把可复用的精度坑点、算子 caveat 与逐层定位经验写入 `<out_dir>/agent/experience_candidates.json`；无经验时写 `[]`。运行 `python <skills_root>/npu-model-tuning/scripts/harvest_experience.py --out-dir <out_dir>`，生成 `<out_dir>/agent/experience_harvest.json`（`updated` / `partial` / `no_update`；`rejected` 必须修正后重跑），并把结果补进 `agent/result_summary.md` 第 6 节，不得跳过。

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/compare_outputs.py` | 对比张量（`.pt/.pth/.npy`）、图像或视频输出，支持分级门禁（`lossless`/`op_approx`/`algorithmic`）与边界大尺寸抽检 | `<ref> <cand>`, `--frames 10`, `--gate-tier <tier>`, `--cosine-threshold`, `--max-abs-threshold`, `--psnr-threshold`, `--ssim-threshold`, `--rel-l2-threshold`, `--json <out>` |
| `scripts/check_shape_generalization.py` | 多 Shape/动态分辨率冒烟门禁（防 ACLGraph 重编译、OOM 与精度回归） | `--input <runs.json>`, `--out <json>`, `--max-recompile-ratio`, `--max-regression-pct` |
| `scripts/check_training_invariants.py` | DiT 训练语义不变量校验（Global Batch Size 守恒、步数守恒、dtype/AMP 一致性、loss/grad_norm 有限性） | `--baseline <json>`, `--candidate <json>`, `--max-loss-rel-diff-pct 5.0`, `--json <out>` |
| `<skills_root>/npu-model-tuning/scripts/route_task.py` | Step 0：读取 `input_check.json` 并强制召回任务相关经验 | `--task precision_compare`, `--out-dir <dir>`, `--query`, `--force-recall` |
| `<skills_root>/npu-model-tuning/scripts/harvest_experience.py` | R5：读取经验候选，去重后沉淀并生成 `experience_harvest.json` | `--out-dir <dir>`, `--candidates <json>`, `--store <dir>` |

调用示例（`run_script` 或终端执行）：
```bash
# run_script("scripts/compare_outputs.py", "/path/to/ref.pt /path/to/cand.pt --json /tmp/precision_report.json")
python scripts/compare_outputs.py /path/to/ref.pt /path/to/cand.pt --json /tmp/precision_report.json

# 对比视频输出（等间隔采样 10 帧）
python scripts/compare_outputs.py /path/to/ref.mp4 /path/to/cand.mp4 --frames 10 --json /tmp/video_precision.json
```

## Examples

### Example 1：日常独立精度对齐（张量目录对比）
```bash
python scripts/compare_outputs.py /path/to/ref_dumps /path/to/npu_dumps --json /tmp/precision_report.json
```

### Example 2：调优单点精度验收
```bash
python scripts/compare_outputs.py   /path/to/repo/perf_reports/20261130/artifacts/precision/baseline_out.pt   /path/to/repo/perf_reports/20261130/artifacts/precision/opt01_out.pt   --json /path/to/repo/perf_reports/20261130/artifacts/precision/opt01.json
```

## Prerequisites

- Python 3 + `numpy`；对比 `.pt/.pth` 需 `torch`；对比图像需 `Pillow`；对比视频需 `av`（PyAV）。

## Limitations

- `scripts/compare_outputs.py` 默认使用 `torch.load(..., weights_only=True)` 与 `np.load(..., allow_pickle=False)`，不加载包含自定义任意对象的非安全 pickle 文件；
- 当输出包含多个张量且无法通过唯一张量或 `"output"` 键自动选取时，需先拆分为单张量文件或同名目录。

## Troubleshooting

| Error / 现象 | Cause | Solution |
|---|---|---|
| `ValueError: shape mismatch` | 两次运行输入分辨率、步数或输出维度不一致 | 核对两次运行参数与输出切分逻辑，确认 shape 一致后再比对 |
| torch.load 报错无法反序列化自定义对象 | 文件含非纯张量 pickle 对象，被 `weights_only=True` 拦截 | 保存输出时仅存纯 `Tensor` 或 `{str: Tensor}` 字典，或导出为 `.npy` |
| 视频对比提示缺少模块 | 环境未安装 PyAV | 安装 `av` 或先将关键帧导出为 `.png` 目录后再用本脚本比对 |
