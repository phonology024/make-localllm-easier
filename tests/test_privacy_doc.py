"""docs/qwen-telemetry.md (#181): what it says about localllm itself must stay true."""
import re
from pathlib import Path

from localllm import connect

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "qwen-telemetry.md").read_text(encoding="utf-8")
CODE = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "localllm").glob("*.py"))


def test_localllm_never_sets_up_or_starts_qwen_code():
    assert not any("qwen" in t for t in connect.TOOLS)
    # the doc's list of `connect` targets is the parser's list
    choices = re.search(r'cn\.add_argument\("tool", choices=\[([^\]]+)\]',
                        (ROOT / "localllm" / "cli.py").read_text(encoding="utf-8"))[1]
    names = {"hermes": "Hermes", "opencode": "OpenCode", "claude-code": "Claude Code", "codex": "Codex",
             "aider": "Aider", "cline": "Cline", "obsidian": "Obsidian"}
    listed = " ".join(DOC.split()).split("`localllm connect` sets up ", 1)[1].split(", not Qwen Code", 1)[0]
    assert {names[c.strip(' "')] for c in choices.split(",")} == set(re.split(r", | and ", listed))
    # nothing in localllm runs a `qwen` binary or sets Qwen Code's settings
    assert not re.search(r'["\']qwen["\']\s*[,\]]', CODE)
    assert "QWEN_USAGE_STATISTICS" not in CODE and ".qwen" not in CODE


def test_every_source_link_is_pinned_to_the_commit_we_read():
    links = re.findall(r"https://github\.com/QwenLM/qwen-code/[^\s)]+", DOC)
    assert len(links) >= 10
    assert all("e35f2ce0d71aade418a0d1104351c3d8b5c5692a" in u for u in links), [u for u in links if "e35f2ce" not in u]


def test_readme_and_faq_point_to_it():
    assert "(docs/qwen-telemetry.md)" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "(qwen-telemetry.md)" in (ROOT / "docs" / "faq.md").read_text(encoding="utf-8")
