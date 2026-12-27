#!/usr/bin/env python3
"""校验 `pipeline_breakdown.md` 的结构、表格、Markdown 流程图、打点位与 file:line。

用法:
    python check_pipeline_breakdown.py --out-dir <out_dir> --repo /path/to/model
    python check_pipeline_breakdown.py --out-dir <out_dir> --repo /path/to/model --strict
    python check_pipeline_breakdown.py --out-dir <out_dir> --json <out_dir>/artifacts/check.json

退出码：0=通过，1=错误（--strict 时 warning 也视为失败）。
"""
import argparse
import json
import os
import re
import sys

REQUIRED_SECTIONS = {
    1: ("启动入口",),
    2: ("阶段",),
    3: ("模型结构", "模型定义"),
    4: ("调用图", "流程图", "打点"),
    5: ("未解决", "假设"),
}
STAGE_COLUMNS = {
    "阶段": ("阶段", "stage"),
    "模型/模块": ("模型/模块", "使用的模型/模块", "模型"),
    "源码 file:line": ("源码 file:line", "源码", "file:line"),
    "输入 → 输出": ("输入 → 输出", "输入输出", "输入->输出"),
    "打点位置": ("打点位置", "打点"),
    "先验热点": ("先验热点", "热点"),
}
MAPPING_COLUMNS = {
    "组件": ("组件", "component"),
    "模型类/函数": ("模型类/函数", "模型类", "模型函数"),
    "定义 file:line": ("定义 file:line", "定义", "定义位置"),
    "构造/加载点": ("构造/加载点", "构造点", "加载点"),
    "pipeline 调用点": ("pipeline 调用点", "pipeline调用点", "调用点"),
    "forward 入口": ("forward 入口", "forward入口", "forward"),
    "关键算子/融合候选": ("关键算子/融合候选", "关键算子", "融合候选"),
    "证据/置信度": ("证据/置信度", "证据", "置信度"),
}
FILE_LINE_RE = re.compile(
    r"((?:[A-Za-z]:[\\/]|/)?(?:[A-Za-z0-9_.-]+[\\/])*[A-Za-z0-9_.-]+\.(?:py|sh|yaml|yml|json|md)):(\d+)"
)
PROBE_RE = re.compile(r"\bT\d+[a-z]?\b")
EXTERNAL_RE = re.compile(r"external:([A-Za-z0-9_.-]+)(?:==|@|\s+)([A-Za-z0-9_.+-]+)")
PLACEHOLDER_RE = re.compile(r"<(?![\s=])[^<>\n]{1,80}(?<![\s=])>")
HTML_TAG_RE = re.compile(r"</?(?:br|b|i|em|strong|code|span|div|p|sub|sup|a|img|table|tr|td|th)\b[^>\n]*>", re.IGNORECASE)
PY_REPR_RE = re.compile(r"^<(?:class|function|module|method|bound method|built-in|generator|cell)\b", re.IGNORECASE)
HEADING_RE = re.compile(r"^##\s+([1-5])\.\s*(.*)$")


def load_text(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def normalize(cell):
    return cell.strip().strip("`*").strip().replace(" ", "").lower()


def split_sections(text):
    lines = text.splitlines()
    headings = []
    for index, line in enumerate(lines):
        match = HEADING_RE.match(line)
        if match:
            headings.append((index, int(match.group(1)), match.group(2).strip()))
    sections = {}
    for position, (start, number, title) in enumerate(headings):
        end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        sections[number] = {"title": title, "text": "\n".join(lines[start + 1:end])}
    ordered_numbers = [number for _, number, _ in headings]
    return sections, ordered_numbers


def parse_tables(section_text):
    lines = section_text.splitlines()
    tables = []
    index = 0
    while index < len(lines):
        if lines[index].lstrip().startswith("|"):
            block = []
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                block.append(lines[index].strip())
                index += 1
            if len(block) >= 2:
                header = [cell.strip() for cell in block[0].strip("|").split("|")]
                separator = [cell.strip() for cell in block[1].strip("|").split("|")]
                if all(set(cell) <= {"-", ":", " "} for cell in separator):
                    rows = []
                    for line in block[2:]:
                        cells = [cell.strip() for cell in line.strip("|").split("|")]
                        if any(cells):
                            rows.append(cells)
                    tables.append((header, rows))
        else:
            index += 1
    return tables


def column_index(header, aliases):
    wanted = {normalize(alias) for alias in aliases}
    for index, cell in enumerate(header):
        if normalize(cell) in wanted:
            return index
    return None


def find_table(section_text, columns):
    best = None
    best_score = -1
    for header, rows in parse_tables(section_text):
        indices = {name: column_index(header, aliases) for name, aliases in columns.items()}
        score = sum(1 for value in indices.values() if value is not None)
        if score > best_score:
            best_score = score
            best = (header, rows, indices)
    if best is None:
        return None, list(columns)
    header, rows, indices = best
    missing = [name for name, index in indices.items() if index is None]
    return {"header": header, "rows": rows, "indices": indices}, missing


def cell_value(row, index):
    if index is None or index >= len(row):
        return ""
    return row[index].strip()


def check_required_sections(sections, ordered_numbers, errors):
    for number, keywords in REQUIRED_SECTIONS.items():
        if number not in sections:
            errors.append(f"缺少第 {number} 节（应包含：{'/'.join(keywords)}）")
            continue
        title = sections[number]["title"]
        if not any(keyword.lower() in title.lower() for keyword in keywords):
            errors.append(f"第 {number} 节标题不匹配：{title!r}（应包含 {'/'.join(keywords)}）")
    expected_order = [number for number in ordered_numbers if number in REQUIRED_SECTIONS]
    if expected_order != sorted(expected_order):
        errors.append(f"章节顺序错误：{ordered_numbers}")


def check_table(section_text, columns, label, errors):
    table, missing = find_table(section_text, columns)
    if table is None:
        errors.append(f"缺少 {label} 表格")
        return []
    if missing:
        errors.append(f"{label} 表格缺少列：{missing}")
        return []
    if not table["rows"]:
        errors.append(f"{label} 表格没有数据行")
    return table["rows"]


def check_stage_rows(rows, indices, errors):
    for row_number, row in enumerate(rows, 1):
        values = {name: cell_value(row, index) for name, index in indices.items()}
        for name, value in values.items():
            if not value:
                errors.append(f"阶段表第 {row_number} 行「{name}」为空")
        probes = PROBE_RE.findall(values.get("打点位置", ""))
        if not probes:
            errors.append(f"阶段表第 {row_number} 行没有 Tn 打点位")


def check_model_structure_diagram(section_text, errors, warnings):
    """第 3 节必须包含 Markdown 纯文本模型结构图（树形层级）。"""
    has_tree = False
    for language, body in FENCE_RE.findall(section_text):
        if language.strip().lower() == "mermaid":
            continue
        if re.search(r"(?:├──|└──)", body):
            has_tree = True
            break
    if not has_tree:
        errors.append("第 3 节缺少模型结构图：请用 ```text 代码块绘制带 ├──/└── 层级的模型结构图")


def check_mapping_rows(rows, indices, errors):
    for row_number, row in enumerate(rows, 1):
        values = {name: cell_value(row, index) for name, index in indices.items()}
        for name, value in values.items():
            if not value:
                errors.append(f"映射表第 {row_number} 行「{name}」为空")
        evidence = values.get("证据/置信度", "").lower()
        if evidence and not any(token in evidence for token in ("source", "external", "推断", "待核实", "high", "medium", "low", "置信")):
            errors.append(f"映射表第 {row_number} 行证据/置信度不明确：{values.get('证据/置信度')!r}")


def check_external_refs(text, errors, warnings):
    for match in re.finditer(r"external:[^\s,，;；|)]*", text):
        token = match.group(0)
        if not EXTERNAL_RE.search(token):
            warnings.append(f"external 引用缺少包名或版本: {token!r}（建议 external:<package>==<version>）")


def check_placeholders(text, errors):
    for match in PLACEHOLDER_RE.finditer(text):
        token = match.group(0)
        if HTML_TAG_RE.fullmatch(token):
            continue
        if PY_REPR_RE.match(token) or " at 0x" in token:
            continue
        inner = token[1:-1]
        if re.match(r"^[0-9.+-]", inner):
            continue
        prefix = text[max(0, match.start() - 9):match.start()]
        if prefix.endswith("external:"):
            continue
        errors.append(f"报告残留占位符: {token!r}")


def _resolve_ref(ref, repo):
    if os.path.isabs(ref):
        return ref
    if repo:
        return os.path.join(repo, ref)
    return None


def check_file_lines(text, repo, errors, warnings):
    checked = 0
    if not repo:
        if FILE_LINE_RE.search(text):
            warnings.append("未提供 --repo，跳过相对 file:line 存在性校验")
        return checked
    for match in FILE_LINE_RE.finditer(text):
        ref, line_text = match.group(1), match.group(2)
        if ref.startswith("external:"):
            continue
        path = _resolve_ref(ref, repo)
        if path is None:
            continue
        if not os.path.exists(path):
            errors.append(f"file:line 指向不存在的文件: {ref}:{line_text}")
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as handle:
                line_count = sum(1 for _ in handle)
        except OSError as exc:
            errors.append(f"无法读取 file:line 指向的文件 {ref}: {exc}")
            continue
        line_number = int(line_text)
        if line_number < 1 or line_number > line_count:
            errors.append(f"file:line 行号越界: {ref}:{line_text}（文件共 {line_count} 行）")
        checked += 1
    return checked


FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
FLOW_ARROW_RE = re.compile(r"(?:→|->|↓|▼|▲|│|└|├|▶|◀)")


def check_flowchart(section_text, errors, warnings):
    """第 4 节必须是 Markdown 纯文本流程图，不再使用 Mermaid。"""
    if re.search(r"```mermaid\b", section_text, flags=re.IGNORECASE):
        errors.append("第 4 节不应使用 Mermaid 代码块，请改用 Markdown 纯文本（```text）流程图")
    has_flow = False
    for language, body in FENCE_RE.findall(section_text):
        if language.strip().lower() == "mermaid":
            continue
        if FLOW_ARROW_RE.search(body):
            has_flow = True
            break
    if not has_flow:
        errors.append("第 4 节缺少 Markdown 纯文本流程图代码块（```text，需包含箭头或连线）")
    if not PROBE_RE.search(section_text):
        warnings.append("第 4 节流程图未标注 Tn 打点位置")


def check_unresolved(section_text, warnings):
    for line in section_text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("-", "*")):
            content = stripped.lstrip("-* ").strip()
            if content.lower() in ("无", "none", "n/a", "na"):
                continue
            if content and not any(token in content for token in ("：", ":", "原因", "建议", "reason")):
                warnings.append(f"未解决项缺少原因/建议说明: {content[:80]!r}")


def check_pipeline_map(out_dir, markdown_text, stage_rows, mapping_rows, errors, warnings):
    path = os.path.join(out_dir, "artifacts", "pipeline_map.json")
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"pipeline_map.json 无法解析: {exc}")
        return
    if not isinstance(payload, dict):
        errors.append("pipeline_map.json 顶层必须是对象")
        return
    required = {"schema_version", "repo", "mode", "entry", "pipeline", "components",
                "stages", "probes", "unresolved", "evidence"}
    missing = required - set(payload)
    if missing:
        errors.append(f"pipeline_map.json 缺少字段: {sorted(missing)}")
    if payload.get("mode") not in ("inference", "training"):
        errors.append(f"pipeline_map.json mode 非法: {payload.get('mode')!r}")
    for key in ("components", "stages", "probes", "unresolved", "evidence"):
        if key in payload and not isinstance(payload[key], list):
            errors.append(f"pipeline_map.json {key} 必须是数组")
    stage_names = {str(item.get("name", "")).strip() for item in payload.get("stages", [])
                   if isinstance(item, dict) and item.get("name")}
    component_names = {str(item.get("name", "")).strip() for item in payload.get("components", [])
                       if isinstance(item, dict) and item.get("name")}
    markdown_stages = {cell_value(row, indices.get("阶段")) for row, indices in stage_rows}
    markdown_components = {cell_value(row, indices.get("组件")) for row, indices in mapping_rows}
    for name in sorted(stage_names - markdown_stages):
        errors.append(f"pipeline_map.json 的 stage 未出现在 Markdown 阶段表: {name}")
    for name in sorted(component_names - markdown_components):
        errors.append(f"pipeline_map.json 的 component 未出现在 Markdown 映射表: {name}")
    probe_ids = {str(item.get("id", "")).strip() for item in payload.get("probes", [])
                 if isinstance(item, dict) and item.get("id")}
    if not probe_ids and payload.get("probes"):
        warnings.append("pipeline_map.json probes 中没有有效 id")
    markdown_probe_ids = set(PROBE_RE.findall(markdown_text))
    if probe_ids and markdown_probe_ids:
        for probe_id in sorted(probe_ids - markdown_probe_ids):
            errors.append(f"pipeline_map.json 的 probe 未出现在 Markdown: {probe_id}")


def main():
    parser = argparse.ArgumentParser(description="校验 pipeline_breakdown.md")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo", default=None, help="目标代码目录，用于 file:line 存在性校验")
    parser.add_argument("--json", default=None, help="结果写入 JSON")
    parser.add_argument("--strict", action="store_true", help="warning 也视为失败")
    args = parser.parse_args()

    report_path = os.path.join(args.out_dir, "pipeline_breakdown.md")
    repo = os.path.abspath(args.repo) if args.repo else None
    errors = []
    warnings = []
    stats = {"file_refs_checked": 0, "stage_rows": 0, "mapping_rows": 0, "probe_ids": []}
    if not os.path.exists(report_path):
        errors.append(f"缺少文件: {report_path}")
        text = ""
    else:
        text = load_text(report_path)
    if text:
        sections, ordered_numbers = split_sections(text)
        check_required_sections(sections, ordered_numbers, errors)
        stage_rows = check_table(sections.get(2, {}).get("text", ""), STAGE_COLUMNS,
                                 "阶段切分", errors)
        stage_table, _ = find_table(sections.get(2, {}).get("text", ""), STAGE_COLUMNS)
        check_stage_rows(stage_rows, stage_table["indices"] if stage_table else {}, errors)
        mapping_rows = check_table(sections.get(3, {}).get("text", ""), MAPPING_COLUMNS,
                                   "模型结构与调用映射", errors)
        mapping_table, _ = find_table(sections.get(3, {}).get("text", ""), MAPPING_COLUMNS)
        check_model_structure_diagram(sections.get(3, {}).get("text", ""), errors, warnings)
        check_mapping_rows(mapping_rows, mapping_table["indices"] if mapping_table else {}, errors)
        check_flowchart(sections.get(4, {}).get("text", ""), errors, warnings)
        check_unresolved(sections.get(5, {}).get("text", ""), warnings)
        check_external_refs(text, errors, warnings)
        check_placeholders(text, errors)
        stats["file_refs_checked"] = check_file_lines(text, repo, errors, warnings)
        probes = sorted(set(PROBE_RE.findall(text)))
        stats["probe_ids"] = probes
        if not probes:
            errors.append("报告没有任何 Tn 打点位")
        stats["stage_rows"] = len(stage_rows)
        stats["mapping_rows"] = len(mapping_rows)
        if stage_table and mapping_table:
            stage_rows_with_indices = [(row, stage_table["indices"]) for row in stage_rows]
            mapping_rows_with_indices = [(row, mapping_table["indices"]) for row in mapping_rows]
            check_pipeline_map(args.out_dir, text, stage_rows_with_indices,
                               mapping_rows_with_indices, errors, warnings)
    ok = not errors and (not args.strict or not warnings)
    payload = {
        "out_dir": os.path.abspath(args.out_dir),
        "ok": ok,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }
    json_path = args.json or os.path.join(args.out_dir, "artifacts", "pipeline_breakdown_check.json")
    try:
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except OSError as exc:
        warnings.append(f"无法写入检查结果 {json_path}: {exc}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
