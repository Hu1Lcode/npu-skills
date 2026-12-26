#!/usr/bin/env python3
"""经验库：检索、沉淀、更新调优经验。

默认经验库目录：<skill_root>/experience/（可用环境变量 NPU_TUNE_EXPERIENCE_DIR 覆盖）。
三类经验（JSON 数组文件；同时兼容读取历史 JSONL 库）：
  - optimization-methods.json : 常用有效的优化手段
  - device-issues.json         : 设备/驱动/CANN/torch_npu 常见问题与对策
  - code-reading.json          : 看代码、找调用链、识别框架结构的经验

用法:
    python experience.py search --query "AICPU RMSNorm" --model-type DiT --framework diffusers
    python experience.py search --category device --query "HCCL hang" --json out.json
    python experience.py add --category optimization --title "..." --symptom "..." --action "..." \
        --confidence observed --tags "fusion,AICPU" --model-types "DiT,VAE" --frameworks "diffusers"
    python experience.py update --id opt-20260101-abc123 --result success --note "在 Qwen-Image 上复现"
    python experience.py stats

经验不是教条：命中只作为候选假设，必须结合当前模型的 profiling/测量结果验证。
"""
import argparse
import difflib
import json
import os
import re
import sys
import uuid
from datetime import date

SKILL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ASSETS_EXP = os.path.join(SKILL_ROOT, "assets", "experience")
DEFAULT_STORE = os.environ.get("NPU_TUNE_EXPERIENCE_DIR") or (
    _ASSETS_EXP if os.path.isdir(_ASSETS_EXP) else os.path.join(SKILL_ROOT, "experience")
)
CATEGORY_FILES = {
    "optimization": "optimization-methods.json",
    "device": "device-issues.json",
    "code": "code-reading.json",
}
LEGACY_CATEGORY_FILES = {
    "optimization": "optimization-methods.jsonl",
    "device": "device-issues.jsonl",
    "code": "code-reading.jsonl",
}
CATEGORY_ALIASES = {
    "optimization_methods": "optimization",
    "optimization-methods": "optimization",
    "device_issue": "device",
    "device-issues": "device",
    "code_reading": "code",
    "code-reading": "code",
}
# 任务类型 -> 必查经验类别。统一调用流程 R2 按此映射召回，避免各 Skill 各自决定。
TASK_CATEGORIES = {
    "end_to_end": ["code", "device", "optimization"],
    "pipeline_analysis": ["code"],
    "baseline_benchmark": ["device"],
    "profiling": ["device", "optimization"],
    "optimization_analysis": ["optimization", "device"],
    "op_optimize": ["optimization", "device"],
    "precision_compare": ["optimization", "device"],
}
CONFIDENCES = ("verified", "observed", "hypothesis")
SUB_CATEGORIES = {
    "code": ("pipeline_structure", "patch_mechanism", "migration_audit"),
    "device": ("env_dependency", "card_and_baseline", "profiler_and_roofline", "distributed_runtime", "compiler_and_dtype"),
    "optimization": ("layer0_warmstart", "layer1_cpu_host", "layer2_npu_compute", "layer3_comm_parallel", "layer4_memory_graph", "lossy_deferred"),
}
EXPERT_ROLES = ("warmstart", "cpu_host", "npu_compute", "comm_parallel", "memory_graph")
PRECISION_IMPACTS = ("lossless", "op_approx", "lossy", "n/a")
SUB_TO_LAYER = {
    "layer0_warmstart": ("warmstart", 0),
    "layer1_cpu_host": ("cpu_host", 1),
    "layer2_npu_compute": ("npu_compute", 2),
    "layer3_comm_parallel": ("comm_parallel", 3),
    "layer4_memory_graph": ("memory_graph", 4),
    "lossy_deferred": ("npu_compute", 2),
}


def canonical_category(value, fallback=None):
    value = CATEGORY_ALIASES.get(str(value), str(value))
    if value in CATEGORY_FILES:
        return value
    if fallback in CATEGORY_FILES:
        return fallback
    raise ValueError(f"未知经验类别: {value}")


def store_path(store, category):
    return os.path.join(store, CATEGORY_FILES[category])


def legacy_store_path(store, category):
    return os.path.join(store, LEGACY_CATEGORY_FILES[category])


def _load_json_array(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("entries", [data])
    if not isinstance(data, list):
        raise ValueError("经验库 JSON 顶层必须是数组（或含 entries 数组的对象）")
    return data


def _load_jsonl(path):
    entries = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[experience] 警告：{path}:{line_number} JSON 解析失败：{exc}", file=sys.stderr)
    return entries


def load_entries(store, category=None):
    entries = []
    categories = [category] if category else list(CATEGORY_FILES)
    for cat in categories:
        path = store_path(store, cat)
        if os.path.exists(path):
            try:
                raw_entries = _load_json_array(path)
            except (json.JSONDecodeError, ValueError) as exc:
                print(f"[experience] 警告：{path} 经验库解析失败：{exc}", file=sys.stderr)
                continue
        else:
            legacy_path = legacy_store_path(store, cat)
            if not os.path.exists(legacy_path):
                continue
            raw_entries = _load_jsonl(legacy_path)
        for entry in raw_entries:
            if not isinstance(entry, dict):
                print(f"[experience] 警告：{path} 中存在非对象条目，已跳过", file=sys.stderr)
                continue
            entry["category"] = canonical_category(entry.get("category", cat), fallback=cat)
            entries.append(entry)
    return entries


def rewrite_category(store, category, entries):
    os.makedirs(store, exist_ok=True)
    path = store_path(store, category)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(entries, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append_entry(store, category, entry):
    os.makedirs(store, exist_ok=True)
    entries = load_entries(store, category)
    entries.append(entry)
    rewrite_category(store, category, entries)


PRIVATE_PATH_RE = re.compile(r"(?:/mnt/|/home/|/root/|[A-Za-z]:\\Users\\|[A-Za-z]:/Users/)", re.I)
SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|(?:password|passwd|api_key|secret_key|access_token)\s*[:=]\s*['\"]?[^\s'\"]{6,})", re.I)
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
TOKEN_SPLIT_RE = re.compile(r"[\s,，。；;、/|()\[\]{}:：]+")


def tokenize_query(query):
    """中英文混合轻量分词：保留英文/数字 token，对中文连续串提取短词与 2-gram。"""
    if not query:
        return []
    tokens = []
    seen = set()
    def _add(tok):
        t = tok.strip().lower()
        if not t or t in seen:
            return
        seen.add(t)
        tokens.append(t)
    for chunk in TOKEN_SPLIT_RE.split(str(query)):
        chunk = chunk.strip()
        if not chunk:
            continue
        pos = 0
        for m in CJK_RUN_RE.finditer(chunk):
            if m.start() > pos:
                asc = chunk[pos:m.start()].strip("-_.")
                if len(asc) >= 2:
                    _add(asc)
                    for part in re.split(r"[-_]+", asc):
                        if len(part) >= 2:
                            _add(part)
            cjk = m.group(0)
            if len(cjk) <= 4:
                _add(cjk)
            if len(cjk) >= 2:
                for i in range(len(cjk) - 1):
                    _add(cjk[i:i + 2])
            pos = m.end()
        if pos < len(chunk):
            asc = chunk[pos:].strip("-_.")
            if len(asc) >= 2:
                _add(asc)
                for part in re.split(r"[-_]+", asc):
                    if len(part) >= 2:
                        _add(part)
    return tokens


def sanitize_source_run(raw):
    """将私有绝对路径脱敏为相对运行标识 run:<basename>。"""
    s = str(raw or "").strip()
    if not s:
        return ""
    if has_private_path(s):
        cleaned = s.replace("\\", "/").rstrip("/")
        base = cleaned.split("/")[-1] or "sanitized_run"
        return f"run:{base}"
    return s


def has_private_path(text):
    return bool(PRIVATE_PATH_RE.search(str(text or "")))


def has_secret_pattern(text):
    return bool(SECRET_RE.search(str(text or "")))


def infer_taxonomy_fields(entry):
    """确保条目具备合法的 3x14 分类字段（向后兼容最小输入候选）。"""
    cat = canonical_category(entry.get("category", "optimization"))
    entry["category"] = cat
    entry.setdefault("polarity", "positive")
    blob = entry_text(entry)
    sub = entry.get("sub_category")
    if sub not in SUB_CATEGORIES[cat]:
        if cat == "code":
            if any(k in blob for k in ("patch", "monkey", "import", "补丁")):
                sub = "patch_mechanism"
            elif any(k in blob for k in ("cuda", "faq", "迁移", "audit")):
                sub = "migration_audit"
            else:
                sub = "pipeline_structure"
        elif cat == "device":
            if any(k in blob for k in ("hccl", "rootinfo", "rank", "nic", "rdma", "ret[19]", "分布式")):
                sub = "distributed_runtime"
            elif any(k in blob for k in ("roofline", "profiler", "kernel_details", "calibration", "校准", "开销")):
                sub = "profiler_and_roofline"
            elif any(k in blob for k in ("baseline", "check_cards", "warmup", "冷启动", "基线", "抖动", "stagetimer")):
                sub = "card_and_baseline"
            elif any(k in blob for k in ("fp64", "compile", "matmul", "zero", "format_cast", "dtype")):
                sub = "compiler_and_dtype"
            else:
                sub = "env_dependency"
        else:
            if any(k in blob for k in ("w8a8", "fp8", "int8", "teacache", "taylorseer", "pab", "rainfusion", "量化", "剪枝")):
                sub = "lossy_deferred"
            elif any(k in blob for k in ("aclgraph", "torch.compile", "npugraph", "recomput", "expandable_segments", "allocator", "dlo", "resident", "oom", "offload", "静态图", "重计算", "显存")):
                sub = "layer4_memory_graph"
            elif any(k in blob for k in ("fsdp", "ulysses", "ring", "allgather", "allreduce", "sequence parallel", "hccs", "zero_copy", "通信")):
                sub = "layer3_comm_parallel"
            elif any(k in blob for k in ("dataloader", "pin_memory", "nonzero", "unique", ".item(", "host-bound", "host bound", "sync", "调度", "同步", "缓存")):
                sub = "layer1_cpu_host"
            elif any(k in blob for k in ("task_queue", "cpu_affinity", "combined_enable", "warmstart", "环境变量")):
                sub = "layer0_warmstart"
            else:
                sub = "layer2_npu_compute"
    entry["sub_category"] = sub
    if not isinstance(entry.get("sop_phases"), list) or not entry.get("sop_phases"):
        default_phases = {
            "pipeline_structure": ["P1", "P2"],
            "patch_mechanism": ["P5a", "P5b"],
            "migration_audit": ["P0", "P1", "P4"],
            "env_dependency": ["P0", "P2"],
            "card_and_baseline": ["P0", "P2", "P5a"],
            "profiler_and_roofline": ["P3", "P4", "P7.5"],
            "distributed_runtime": ["P0", "P2", "P5a"],
            "compiler_and_dtype": ["P0", "P5a", "P7"],
        }
        entry["sop_phases"] = default_phases.get(sub, ["P4", "P5a"])
    if cat == "optimization":
        role_auto, layer_auto = SUB_TO_LAYER[sub]
        if entry.get("expert_role") not in EXPERT_ROLES:
            entry["expert_role"] = role_auto
        if entry.get("edit_layer") not in (0, 1, 2, 3, 4) or isinstance(entry.get("edit_layer"), bool):
            entry["edit_layer"] = layer_auto
        if entry.get("precision_impact") not in PRECISION_IMPACTS:
            entry["precision_impact"] = "lossy" if sub == "lossy_deferred" else "lossless"
    else:
        entry["expert_role"] = None
        entry["edit_layer"] = None
        entry.setdefault("precision_impact", "n/a")
    return entry


def entry_text(entry):
    parts = [
        str(entry.get("title", "")),
        str(entry.get("symptom", "")),
        str(entry.get("action", "")),
        str(entry.get("notes", "")),
        " ".join(str(item) for item in entry.get("tags", [])),
        " ".join(str(item) for item in entry.get("caveats", [])),
        " ".join(str(item) for item in entry.get("error_patterns", [])),
    ]
    return " ".join(parts).lower()


def _normalize_text(value):
    value = str(value or "").lower()
    return re.sub(r"[\s\W_]+", "", value)


def _similarity(left, right):
    return difflib.SequenceMatcher(None, _normalize_text(left), _normalize_text(right)).ratio()


def find_duplicates(store, category, candidate):
    """返回标题相同或正文高度相似的经验，供 add 去重。"""
    duplicates = []
    for entry in load_entries(store, category):
        if entry.get("id") == candidate.get("id"):
            continue
        title_same = _normalize_text(entry.get("title")) == _normalize_text(candidate.get("title"))
        similarity = _similarity(
            entry.get("title", "") + " " + entry.get("symptom", "") + " " + entry.get("action", ""),
            candidate.get("title", "") + " " + candidate.get("symptom", "") + " " + candidate.get("action", ""),
        )
        if title_same or similarity >= 0.82:
            duplicates.append({
                "id": entry.get("id"),
                "title": entry.get("title"),
                "similarity": round(similarity, 3),
            })
    return duplicates


def verified_errors(entry):
    """校验 verified 条目是否真正有可追溯的证据。"""
    if entry.get("confidence") != "verified":
        return []
    errors = []
    evidence = entry.get("evidence")
    source = entry.get("source_run") or ""
    if isinstance(evidence, dict):
        source = source or evidence.get("source", "")
    if not str(source).strip():
        errors.append("verified 条目必须提供 source_run（或 evidence.source）")
    if not evidence:
        errors.append("verified 条目必须提供非空 evidence")
    return errors


def _scope_matches(allowed_list, target):
    if not target or not allowed_list:
        return True
    normalized = [str(item).strip().lower() for item in allowed_list if str(item).strip()]
    if not normalized or "any" in normalized:
        return True
    needle = str(target).strip().lower()
    return any(needle == item or needle.startswith(item) or item.startswith(needle) for item in normalized)


def _passes_hard_scope(entry, soc_version=None, cann_version=None, torch_npu_version=None, mode=None):
    applies = entry.get("applies_to", {}) or {}
    checks = (
        (applies.get("soc_versions"), soc_version),
        (applies.get("cann_versions"), cann_version),
        (applies.get("torch_npu_versions"), torch_npu_version),
        (applies.get("modes"), mode),
    )
    for allowed, target in checks:
        if not _scope_matches(allowed, target):
            return False
    return True


def score_entry_parts(entry, terms, model_type=None, framework=None, query=None,
                      soc_version=None, cann_version=None, torch_npu_version=None, mode=None,
                      expert_role=None, phase=None):
    """拆分 text_score（查询/症状命中）与 prior_score（作用域/置信度/反馈权重）。"""
    title = str(entry.get("title", "")).lower()
    symptom = str(entry.get("symptom", "")).lower()
    action = str(entry.get("action", "")).lower()
    tags = [str(item).lower() for item in entry.get("tags", [])]
    err_pats = [str(item).lower() for item in entry.get("error_patterns", [])]
    full_text = entry_text(entry)

    text_score = 0.0
    query_text = (query or " ".join(terms)).strip().lower()
    if query_text and query_text in full_text:
        text_score += 3.0
    for ep in err_pats:
        if ep and (ep in query_text or any(ep in t or t in ep for t in terms if len(t) >= 3)):
            text_score += 6.0
    for term in terms:
        term = term.lower()
        if not term:
            continue
        if term in title:
            text_score += 4.0
        if any(term == tg or term in tg for tg in tags):
            text_score += 3.0
        if term in symptom or term in action:
            text_score += 2.0
        if term in full_text:
            text_score += 1.0

    prior_score = 0.0
    applies = entry.get("applies_to", {}) or {}
    model_types = [str(item).lower() for item in applies.get("model_types", [])]
    frameworks = [str(item).lower() for item in applies.get("frameworks", [])]
    if model_type:
        needle = model_type.lower()
        if needle in model_types:
            prior_score += 6.0
        elif "any" in model_types:
            prior_score += 2.0
        elif model_types:
            prior_score -= 1.5
    if framework:
        needle = framework.lower()
        if needle in frameworks:
            prior_score += 6.0
        elif "any" in frameworks:
            prior_score += 2.0
        elif frameworks:
            prior_score -= 1.5
    if soc_version and applies.get("soc_versions") and _scope_matches(applies.get("soc_versions"), soc_version):
        if "any" not in [str(x).lower() for x in applies.get("soc_versions", [])]:
            prior_score += 4.0
    if mode and applies.get("modes") and _scope_matches(applies.get("modes"), mode):
        if "any" not in [str(x).lower() for x in applies.get("modes", [])]:
            prior_score += 3.0
    if cann_version and applies.get("cann_versions") and _scope_matches(applies.get("cann_versions"), cann_version):
        if "any" not in [str(x).lower() for x in applies.get("cann_versions", [])]:
            prior_score += 2.0
    if torch_npu_version and applies.get("torch_npu_versions") and _scope_matches(applies.get("torch_npu_versions"), torch_npu_version):
        if "any" not in [str(x).lower() for x in applies.get("torch_npu_versions", [])]:
            prior_score += 2.0
    if expert_role and entry.get("expert_role") == expert_role:
        prior_score += 4.0
    if phase and phase in (entry.get("sop_phases") or []):
        prior_score += 2.5
    confidence = entry.get("confidence", "observed")
    prior_score += {"verified": 3.0, "observed": 1.0, "hypothesis": 0.0}.get(confidence, 0.0)
    if entry.get("last_verified"):
        prior_score += 0.5
    usage = entry.get("usage", {}) or {}
    applied = int(usage.get("applied", 0) or 0)
    if applied:
        success = int(usage.get("success", 0) or 0)
        failed = int(usage.get("failed", 0) or 0)
        prior_score += max(-2.0, min(2.0, 2.0 * (success - failed) / applied))
    return text_score, prior_score


def score_entry(entry, terms, model_type=None, framework=None, query=None,
                soc_version=None, cann_version=None, torch_npu_version=None, mode=None,
                expert_role=None, phase=None):
    t_s, p_s = score_entry_parts(
        entry, terms, model_type=model_type, framework=framework, query=query,
        soc_version=soc_version, cann_version=cann_version,
        torch_npu_version=torch_npu_version, mode=mode,
        expert_role=expert_role, phase=phase,
    )
    return t_s + p_s


def format_entry(entry, index):
    applies = entry.get("applies_to", {}) or {}
    polarity_tag = " [ANTI-PATTERN]" if entry.get("polarity") == "anti_pattern" else ""
    lines = [
        f"[{index}]{polarity_tag} {entry.get('title', '<no title>')}  ({entry.get('id', '?')})",
        f"    category={entry.get('category')} confidence={entry.get('confidence')} last_verified={entry.get('last_verified')}",
    ]
    if applies:
        parts = [
            "model=%s" % (",".join(applies.get("model_types", [])) or "*"),
            "framework=%s" % (",".join(applies.get("frameworks", [])) or "*"),
        ]
        if applies.get("soc_versions"):
            parts.append("soc=%s" % ",".join(applies["soc_versions"]))
        if applies.get("cann_versions"):
            parts.append("cann=%s" % ",".join(applies["cann_versions"]))
        if applies.get("modes"):
            parts.append("mode=%s" % ",".join(applies["modes"]))
        lines.append("    applies_to: " + " ".join(parts))
    if entry.get("failure_boundary"):
        lines.append(f"    failure_boundary: {entry['failure_boundary']}")
    if entry.get("symptom"):
        lines.append(f"    symptom: {entry['symptom']}")
    if entry.get("action"):
        lines.append(f"    action : {entry['action']}")
    if entry.get("caveats"):
        lines.append(f"    caveats: {'; '.join(str(item) for item in entry['caveats'])}")
    if entry.get("evidence"):
        lines.append(f"    evidence: {json.dumps(entry['evidence'], ensure_ascii=False)}")
    return "\n".join(lines)


def search_entries(store, categories=None, query=None, model_type=None, framework=None,
                   tag=None, confidence=None, limit=10, include_all=False,
                   soc_version=None, cann_version=None, torch_npu_version=None,
                   mode=None, polarity=None, expert_role=None, sub_category=None,
                   phase=None, lossless_only=False):
    """按多个类别合并检索经验；供 CLI 与统一路由脚本复用。"""
    if categories is None:
        categories = list(CATEGORY_FILES)
    entries = []
    seen = set()
    for category in categories:
        for entry in load_entries(store, category):
            key = entry.get("id")
            if key is not None:
                if key in seen:
                    continue
                seen.add(key)
            entries.append(entry)
    terms = tokenize_query(query)
    scored = []
    for entry in entries:
        if confidence and entry.get("confidence") not in confidence.split(","):
            continue
        if tag:
            tags = {str(item).lower() for item in entry.get("tags", [])}
            if not all(item.strip().lower() in tags for item in tag.split(",")):
                continue
        if not _passes_hard_scope(
            entry,
            soc_version=soc_version,
            cann_version=cann_version,
            torch_npu_version=torch_npu_version,
            mode=mode,
        ):
            continue
        if polarity and entry.get("polarity", "positive") != polarity:
            continue
        if expert_role and entry.get("expert_role") != expert_role:
            continue
        if sub_category and entry.get("sub_category") != sub_category:
            continue
        if phase and phase not in (entry.get("sop_phases") or []):
            continue
        if lossless_only and entry.get("precision_impact") == "lossy":
            continue
        text_score, prior_score = score_entry_parts(
            entry,
            terms,
            model_type,
            framework,
            query=query,
            soc_version=soc_version,
            cann_version=cann_version,
            torch_npu_version=torch_npu_version,
            mode=mode,
            expert_role=expert_role,
            phase=phase,
        )
        if terms and text_score <= 0 and not include_all:
            continue
        scored.append((text_score + prior_score, entry))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("last_verified", "")), str(item[1].get("title", ""))))
    return [entry for _score, entry in scored[:limit]]


def cmd_search(args):
    categories = None
    if args.task:
        categories = TASK_CATEGORIES[args.task]
    if args.category:
        categories = [args.category]
    results = search_entries(
        args.store,
        categories=categories,
        query=args.query,
        model_type=args.model_type,
        framework=args.framework,
        tag=args.tag,
        confidence=args.confidence,
        limit=args.limit,
        include_all=args.all,
        soc_version=args.soc_version,
        cann_version=args.cann_version,
        torch_npu_version=args.torch_npu_version,
        mode=args.mode,
        polarity=args.polarity,
        expert_role=args.expert_role,
        sub_category=args.sub_category,
        phase=args.phase,
        lossless_only=args.lossless_only,
    )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)
        print(f"[experience] {len(results)} 条经验 -> {args.json}")
    for index, entry in enumerate(results, 1):
        print(format_entry(entry, index))
        print()
    if not results:
        print("[experience] 没有匹配的经验；按当前模型继续 profiling 即可。", file=sys.stderr)
    return 0


def build_entry(args):
    today = date.today().isoformat()
    prefix = {"optimization": "opt", "device": "dev", "code": "code"}[args.category]
    entry = {
        "id": f"{prefix}-{today.replace('-', '')}-{uuid.uuid4().hex[:6]}",
        "category": args.category,
        "title": args.title,
        "symptom": args.symptom,
        "action": args.action,
        "evidence": json.loads(args.evidence) if args.evidence else {},
        "confidence": args.confidence,
        "tags": [item.strip() for item in (args.tags or "").split(",") if item.strip()],
        "polarity": args.polarity or "positive",
        "applies_to": {
            "model_types": [item.strip() for item in (args.model_types or "any").split(",") if item.strip()],
            "frameworks": [item.strip() for item in (args.frameworks or "any").split(",") if item.strip()],
            "hardware": [item.strip() for item in (args.hardware or "").split(",") if item.strip()],
            "software": json.loads(args.software) if args.software else {},
            **({"soc_versions": [item.strip() for item in args.soc_versions.split(",") if item.strip()]} if args.soc_versions else {}),
            **({"cann_versions": [item.strip() for item in args.cann_versions.split(",") if item.strip()]} if args.cann_versions else {}),
            **({"torch_npu_versions": [item.strip() for item in args.torch_npu_versions.split(",") if item.strip()]} if args.torch_npu_versions else {}),
            **({"modes": [item.strip() for item in args.modes.split(",") if item.strip()]} if args.modes else {}),
        },
        "caveats": [item.strip() for item in (args.caveats or "").split(";") if item.strip()],
        "source_run": args.source_run or "",
        "created_at": today,
        "last_verified": today,
        "usage": {"applied": 0, "success": 0, "failed": 0},
    }
    if args.error_patterns:
        entry["error_patterns"] = [item.strip() for item in args.error_patterns.split(",") if item.strip()]
    if args.failure_boundary:
        entry["failure_boundary"] = args.failure_boundary
    if args.sub_category:
        entry["sub_category"] = args.sub_category
    if args.phases:
        entry["sop_phases"] = [p.strip() for p in args.phases.split(",") if p.strip()]
    if args.expert_role:
        entry["expert_role"] = args.expert_role
    if args.edit_layer is not None:
        entry["edit_layer"] = args.edit_layer
    elif entry.get("sub_category") in SUB_TO_LAYER:
        r_auto, l_auto = SUB_TO_LAYER[entry["sub_category"]]
        entry.setdefault("expert_role", r_auto)
        entry["edit_layer"] = l_auto
    if args.precision_impact:
        entry["precision_impact"] = args.precision_impact
    else:
        entry["precision_impact"] = "lossless" if args.category == "optimization" else "n/a"
    return entry


def cmd_add(args):
    if args.json_file:
        with open(args.json_file, "r", encoding="utf-8") as handle:
            entry = json.load(handle)
        entry["category"] = canonical_category(entry.get("category", args.category), fallback=args.category)
        entry.setdefault("created_at", date.today().isoformat())
        entry.setdefault("last_verified", date.today().isoformat())
        entry.setdefault("usage", {"applied": 0, "success": 0, "failed": 0})
        entry.setdefault("confidence", "observed")
        if not entry.get("id"):
            prefix = {"optimization": "opt", "device": "dev", "code": "code"}[entry["category"]]
            entry["id"] = f"{prefix}-{date.today():%Y%m%d}-{uuid.uuid4().hex[:6]}"
    else:
        entry = build_entry(args)
    for field in ("title", "symptom", "action"):
        if not entry.get(field):
            print(f"[experience] add 失败：缺少 {field}", file=sys.stderr)
            return 1
    errors = verified_errors(entry)
    if errors:
        for error in errors:
            print(f"[experience] add 失败：{error}", file=sys.stderr)
        return 1
    duplicates = find_duplicates(args.store, entry["category"], entry)
    if duplicates and not getattr(args, "force", False):
        print("[experience] add 失败：发现相似经验，请先 update 或加 --force：", file=sys.stderr)
        for item in duplicates[:5]:
            print(f"  - {item['id']}  {item['title']}  (similarity={item['similarity']})", file=sys.stderr)
        return 1
    append_entry(args.store, entry["category"], entry)
    print(f"[experience] added {entry['id']} -> {store_path(args.store, entry['category'])}")
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    return 0


def cmd_update(args):
    entries = load_entries(args.store)
    target = None
    for entry in entries:
        if entry.get("id") == args.id:
            target = entry
            break
    if target is None:
        print(f"[experience] 找不到 id={args.id}", file=sys.stderr)
        return 1
    if args.result:
        usage = target.setdefault("usage", {"applied": 0, "success": 0, "failed": 0})
        usage["applied"] = int(usage.get("applied", 0)) + 1
        if args.result == "success":
            usage["success"] = int(usage.get("success", 0)) + 1
            target["last_verified"] = date.today().isoformat()
            if target.get("confidence") == "hypothesis":
                target["confidence"] = "observed"
        elif args.result == "failed":
            usage["failed"] = int(usage.get("failed", 0)) + 1
    if args.note:
        target.setdefault("notes", []).append(args.note)
    if args.evidence:
        target.setdefault("evidence", {})
        if isinstance(target["evidence"], dict):
            target["evidence"].setdefault("updates", []).append(args.evidence)
        else:
            target["evidence"] = {"detail": target["evidence"], "updates": [args.evidence]}
    if args.confidence:
        target["confidence"] = args.confidence
    errors = verified_errors(target)
    if errors:
        for error in errors:
            print(f"[experience] update 失败：{error}", file=sys.stderr)
        return 1
    category = target.get("category")
    rewrite_category(args.store, category, [entry for entry in entries if entry.get("category") == category])
    print(f"[experience] updated {args.id}")
    print(json.dumps(target, ensure_ascii=False, indent=2))
    return 0


def cmd_promote(args):
    """将源经验库（如本地 Skill 经验库）中的合规经验合并回合到目标 Git 仓库经验库。"""
    src_store = os.path.abspath(args.src_store)
    dst_store = os.path.abspath(args.dst_store)
    src_entries = load_entries(src_store)
    dst_entries = load_entries(dst_store)
    dst_by_id = {e.get("id"): e for e in dst_entries if e.get("id")}
    added, updated, skipped_dups, rejected = [], [], [], []
    dirty_cats = set()

    for raw in src_entries:
        entry = json.loads(json.dumps(raw, ensure_ascii=False))
        eid = entry.get("id") or ""
        if entry.get("source_run"):
            entry["source_run"] = sanitize_source_run(entry["source_run"])
        blob_check = " ".join([
            str(entry.get("title", "")), str(entry.get("symptom", "")),
            str(entry.get("action", "")), str(entry.get("source_run", "")),
            json.dumps(entry.get("notes", []), ensure_ascii=False),
            json.dumps(entry.get("evidence", {}), ensure_ascii=False),
        ])
        if has_secret_pattern(blob_check):
            rejected.append({"id": eid, "title": entry.get("title"), "reason": "包含疑似密钥/token 模式"})
            continue
        body_check = " ".join([
            str(entry.get("title", "")), str(entry.get("symptom", "")),
            str(entry.get("action", "")), str(entry.get("source_run", "")),
        ])
        if has_private_path(body_check):
            rejected.append({"id": eid, "title": entry.get("title"), "reason": "包含私有绝对路径（/mnt/、/home/、C:\\Users\\）"})
            continue
        v_errs = verified_errors(entry)
        if v_errs:
            rejected.append({"id": eid, "title": entry.get("title"), "reason": "；".join(v_errs)})
            continue
        if entry.get("polarity") == "anti_pattern" and not str(entry.get("failure_boundary") or "").strip():
            rejected.append({"id": eid, "title": entry.get("title"), "reason": "anti_pattern 缺少 failure_boundary"})
            continue
        entry = infer_taxonomy_fields(entry)

        if eid and eid in dst_by_id:
            target = dst_by_id[eid]
            changed = False
            su = entry.get("usage") or {}
            tu = target.setdefault("usage", {"applied": 0, "success": 0, "failed": 0})
            for k in ("applied", "success", "failed"):
                if int(su.get(k, 0) or 0) > int(tu.get(k, 0) or 0):
                    tu[k] = int(su.get(k, 0) or 0)
                    changed = True
            for note in entry.get("notes") or []:
                if note not in target.setdefault("notes", []):
                    target["notes"].append(note)
                    changed = True
            if str(entry.get("last_verified") or "") > str(target.get("last_verified") or ""):
                target["last_verified"] = entry["last_verified"]
                changed = True
            if entry.get("failure_boundary") and entry.get("failure_boundary") != target.get("failure_boundary"):
                target["failure_boundary"] = entry["failure_boundary"]
                changed = True
            if changed:
                updated.append({"id": eid, "category": target["category"], "title": target.get("title")})
                dirty_cats.add(target["category"])
            continue

        cat = entry["category"]
        cand_norm_title = _normalize_text(entry.get("title"))
        dup = None
        for existing in dst_entries:
            if existing.get("category") != cat:
                continue
            sim = _similarity(
                existing.get("title", "") + " " + existing.get("symptom", "") + " " + existing.get("action", ""),
                entry.get("title", "") + " " + entry.get("symptom", "") + " " + entry.get("action", ""),
            )
            if _normalize_text(existing.get("title")) == cand_norm_title or sim >= 0.82:
                dup = {"id": existing.get("id"), "title": existing.get("title"), "similarity": round(sim, 3)}
                break
        if dup:
            skipped_dups.append({"id": eid, "title": entry.get("title"), "duplicate_of": dup})
            continue
        dst_entries.append(entry)
        if eid:
            dst_by_id[eid] = entry
        added.append({"id": eid, "category": cat, "title": entry.get("title")})
        dirty_cats.add(cat)

    if not args.dry_run:
        for cat in sorted(dirty_cats):
            rewrite_category(dst_store, cat, [e for e in dst_entries if e.get("category") == cat])

    report = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "src_store": src_store,
        "dst_store": dst_store,
        "promoted_added": added,
        "promoted_updated": updated,
        "skipped_duplicates": skipped_dups,
        "rejected": rejected,
    }
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_stats(args):
    entries = load_entries(args.store)
    by_category = {}
    by_sub_category = {}
    by_expert_role = {}
    by_precision = {}
    by_polarity = {}
    by_confidence = {}
    top_tags = {}
    for entry in entries:
        category = entry.get("category", "?")
        sub = entry.get("sub_category", "unclassified")
        role = entry.get("expert_role") or "none"
        prec = entry.get("precision_impact", "n/a")
        pol = entry.get("polarity", "positive")
        confidence = entry.get("confidence", "?")
        by_category[category] = by_category.get(category, 0) + 1
        by_sub_category[sub] = by_sub_category.get(sub, 0) + 1
        by_expert_role[role] = by_expert_role.get(role, 0) + 1
        by_precision[prec] = by_precision.get(prec, 0) + 1
        by_polarity[pol] = by_polarity.get(pol, 0) + 1
        by_confidence[confidence] = by_confidence.get(confidence, 0) + 1
        for tag in entry.get("tags", []):
            top_tags[tag] = top_tags.get(tag, 0) + 1
    print(f"store: {args.store}")
    print(f"total: {len(entries)}")
    print("by category:", json.dumps(by_category, ensure_ascii=False))
    print("by sub_category:", json.dumps(dict(sorted(by_sub_category.items())), ensure_ascii=False))
    print("by expert_role:", json.dumps(dict(sorted(by_expert_role.items())), ensure_ascii=False))
    print("by precision_impact:", json.dumps(dict(sorted(by_precision.items())), ensure_ascii=False))
    print("by polarity:", json.dumps(dict(sorted(by_polarity.items())), ensure_ascii=False))
    print("by confidence:", json.dumps(by_confidence, ensure_ascii=False))
    print("top tags:", json.dumps(sorted(top_tags.items(), key=lambda kv: -kv[1])[:20], ensure_ascii=False))
    return 0


def main():
    parser = argparse.ArgumentParser(description="NPU 调优经验库")
    parser.add_argument("--store", default=DEFAULT_STORE, help=f"经验库目录（默认 {DEFAULT_STORE}）")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search = subparsers.add_parser("search", help="检索经验")
    search.add_argument("--query", default=None)
    search.add_argument("--task", choices=list(TASK_CATEGORIES), default=None,
                        help="按任务类型自动选择经验类别（统一调用流程 R2 推荐用法）")
    search.add_argument("--category", choices=list(CATEGORY_FILES), default=None,
                        help="显式限定单个类别；与 --task 同时出现时以本参数为准")
    search.add_argument("--model-type", default=None)
    search.add_argument("--framework", default=None)
    search.add_argument("--tag", default=None, help="逗号分隔，必须全部匹配")
    search.add_argument("--confidence", default=None, help="逗号分隔：verified,observed,hypothesis")
    search.add_argument("--limit", type=int, default=10)
    search.add_argument("--soc-version", default=None, help="硬作用域过滤：Ascend SoC 版本，如 Ascend910B / Ascend910C")
    search.add_argument("--cann-version", default=None, help="硬作用域过滤：CANN 版本前缀，如 9.2")
    search.add_argument("--torch-npu-version", default=None, help="硬作用域过滤：torch_npu 版本前缀")
    search.add_argument("--mode", choices=("inference", "training"), default=None, help="硬作用域过滤：运行模式")
    search.add_argument("--polarity", choices=("positive", "anti_pattern"), default=None, help="按正/负经验筛选")
    search.add_argument("--expert-role", choices=EXPERT_ROLES, default=None, help="按 4-Expert/warmstart 角色筛选")
    search.add_argument("--sub-category", default=None, help="按二级子分类筛选")
    search.add_argument("--phase", default=None, help="按 SOP 阶段筛选，如 P2/P3/P5a")
    search.add_argument("--lossless-only", action="store_true", help="排除 precision_impact=lossy 的有损经验")
    search.add_argument("--all", action="store_true", help="即使 query 无命中，也列出经验")
    search.add_argument("--json", default=None)

    add = subparsers.add_parser("add", help="新增一条经验")
    add.add_argument("--category", choices=list(CATEGORY_FILES), required=True)
    add.add_argument("--json-file", default=None, help="从 JSON 文件导入（优先于其他字段）")
    add.add_argument("--title", default=None)
    add.add_argument("--symptom", default=None)
    add.add_argument("--action", default=None)
    add.add_argument("--evidence", default=None, help="JSON 字符串，如 '{\"gain\":\"4%%\",\"precision\":\"cosine 0.9999\"}'")
    add.add_argument("--confidence", choices=CONFIDENCES, default="observed")
    add.add_argument("--tags", default=None)
    add.add_argument("--model-types", default="any")
    add.add_argument("--frameworks", default="any")
    add.add_argument("--hardware", default=None)
    add.add_argument("--software", default=None, help="JSON 字符串，如 '{\"cann\":\">=8.0\"}'")
    add.add_argument("--soc-versions", default=None, help="逗号分隔适用 SoC 版本，如 Ascend910B,Ascend910C")
    add.add_argument("--cann-versions", default=None, help="逗号分隔适用 CANN 版本，如 9.2")
    add.add_argument("--torch-npu-versions", default=None, help="逗号分隔适用 torch_npu 版本")
    add.add_argument("--modes", default=None, help="逗号分隔适用模式：inference,training")
    add.add_argument("--polarity", choices=("positive", "anti_pattern"), default="positive")
    add.add_argument("--failure-boundary", default=None, help="负样本触发条件与边界说明")
    add.add_argument("--sub-category", default=None, help="二级子分类")
    add.add_argument("--expert-role", choices=EXPERT_ROLES, default=None, help="归属专家角色（optimization 推荐）")
    add.add_argument("--edit-layer", type=int, choices=(0, 1, 2, 3, 4), default=None, help="对应叠加层 0..4")
    add.add_argument("--phases", default=None, help="逗号分隔适用 SOP 阶段，如 P4,P5a")
    add.add_argument("--precision-impact", choices=PRECISION_IMPACTS, default=None, help="精度影响：lossless/op_approx/lossy/n/a")
    add.add_argument("--caveats", default=None, help="分号分隔")
    add.add_argument("--error-patterns", default=None)
    add.add_argument("--source-run", default=None)
    add.add_argument("--force", action="store_true", help="跳过相似经验去重检查")

    update = subparsers.add_parser("update", help="更新经验的使用结果")
    update.add_argument("--id", required=True)
    update.add_argument("--result", choices=("success", "failed", "inconclusive"), default=None)
    update.add_argument("--note", default=None)
    update.add_argument("--evidence", default=None)
    update.add_argument("--confidence", choices=CONFIDENCES, default=None)

    promote = subparsers.add_parser("promote", help="将本地 Skill 经验库校验脱敏后回合到 Git 仓库经验库")
    promote.add_argument("--from", dest="src_store", required=True, help="源经验库目录（如本地 Skill 经验库）")
    promote.add_argument("--to", dest="dst_store", required=True, help="目标经验库目录（如 Git 仓库 assets/experience）")
    promote.add_argument("--dry-run", action="store_true", help="仅预演，不写入目标目录")
    promote.add_argument("--json", default=None, help="输出 promote JSON 报告路径")

    stats = subparsers.add_parser("stats", help="统计经验库")

    for subparser in (search, add, update, stats):
        subparser.add_argument("--store", default=argparse.SUPPRESS, help="经验库目录（覆盖全局 --store）")

    args = parser.parse_args()
    if not getattr(args, "store", None):
        args.store = DEFAULT_STORE
    handlers = {"search": cmd_search, "add": cmd_add, "update": cmd_update, "stats": cmd_stats, "promote": cmd_promote}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
