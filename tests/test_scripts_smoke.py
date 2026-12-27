"""脚本冒烟测试：语法、`--help`、跨 Skill 依赖与文档引用。

所有测试仅依赖标准库，可在没有 Ascend NPU / torch_npu 的开发机上运行。
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = ROOT / "skills"
SCRIPTS = sorted(SKILLS_ROOT.glob("*/scripts/*.py"))


def _script_id(path: Path) -> str:
    return str(path.relative_to(ROOT))


def test_scripts_discovered():
    assert len(SCRIPTS) >= 13, f"expected >= 13 skill scripts, found {len(SCRIPTS)}"


@pytest.mark.parametrize("script", SCRIPTS, ids=_script_id)
def test_script_syntax(script: Path):
    ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


@pytest.mark.parametrize("script", SCRIPTS, ids=_script_id)
def test_script_help(script: Path):
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=script.parent,
    )
    assert result.returncode == 0, f"{script} --help failed:\n{result.stderr}"
    assert "usage:" in result.stdout.lower(), f"{script} --help has no usage section"


def test_no_cross_skill_local_imports():
    """每个脚本只能导入同目录下的本地脚本，禁止依赖其它 Skill 的 scripts 目录。"""
    scripts_by_dir: dict[Path, set[str]] = {}
    all_stems: set[str] = set()
    for script in SCRIPTS:
        stem = script.stem
        all_stems.add(stem)
        scripts_by_dir.setdefault(script.parent, set()).add(stem)

    violations = []
    for script in SCRIPTS:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        local_stems = scripts_by_dir[script.parent]
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for name in names:
                if name in all_stems and name not in local_stems:
                    violations.append(f"{script.relative_to(ROOT)} imports {name!r} from another Skill")
    assert not violations, "\n".join(violations)


def test_check_cards_single_source_of_truth():
    primary = SKILLS_ROOT / "npu-model-tuning/scripts/check_cards.py"
    duplicate = SKILLS_ROOT / "npu-baseline-benchmark/scripts/check_cards.py"
    assert primary.is_file(), "authoritative npu-model-tuning/scripts/check_cards.py is missing"
    assert not duplicate.exists(), "duplicate npu-baseline-benchmark/scripts/check_cards.py should not exist"


def test_skill_frontmatter_name_matches_directory():
    for skill_md in sorted(SKILLS_ROOT.glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        match = re.search(r"^name:\s*([^\s]+)\s*$", text, flags=re.MULTILINE)
        assert match, f"{skill_md} has no frontmatter name"
        assert match.group(1) == skill_md.parent.name, (
            f"{skill_md}: name={match.group(1)!r} != directory={skill_md.parent.name!r}"
        )


_REFERENCE_PATTERN = re.compile(
    r"(?<![\w./-])(?:(?:<skills_root>/)?(?:npu-[\w-]+/)?(?:scripts|assets|references)/[\w./-]+\.(?:py|md|json|sh))"
)


def _resolve_reference(skill_dir: Path, token: str) -> Path | None:
    token = token.replace("<skills_root>/", "")
    candidates = [skill_dir / token, SKILLS_ROOT / token]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def test_skill_markdown_file_references_exist():
    """SKILL.md 中引用的 scripts/assets/references 文件必须真实存在。"""
    missing = []
    for skill_md in sorted(SKILLS_ROOT.glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        for token in sorted(set(_REFERENCE_PATTERN.findall(text))):
            if _resolve_reference(skill_md.parent, token) is None:
                missing.append(f"{skill_md.relative_to(ROOT)} -> {token}")
    assert not missing, "broken skill file references:\n" + "\n".join(missing)
