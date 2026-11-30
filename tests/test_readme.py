"""The README and docs must show what the code prints and what we measured (#80)."""
import contextlib
import io
import re
import sys
from pathlib import Path

import pytest

from localllm import bench, catalog, cli, runtime, tune

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import headline  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
HOW = (ROOT / "docs" / "how-it-works.md").read_text(encoding="utf-8")      # the doctor sample lives here
# the PC the README sample comes from: RX 9070 XT (16304 MiB as llama.cpp lists it), 32 GB RAM, Thai Windows
DEV = {"id": "Vulkan0", "name": "AMD Radeon RX 9070 XT", "total_gb": 16304 / 1024, "free_gb": 15.0}


def _doctor(monkeypatch) -> str:
    monkeypatch.setattr(cli, "_machine", lambda: (Path("llama-server"), [DEV], DEV, 32.0))
    monkeypatch.setattr(runtime, "ram_available_gb", lambda: 17.5)
    monkeypatch.setattr(tune, "load", lambda: {})
    monkeypatch.setattr(runtime, "build_of", lambda server: None)
    monkeypatch.setattr(bench, "system_language", lambda: "th")
    monkeypatch.setattr("platform.system", lambda: "Windows")
    monkeypatch.setattr("localllm.docs.index_size", lambda root=None: (0, 0.0))     # not this PC's attached files
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.cmd_doctor(None)
    return out.getvalue()


def test_readme_doctor_sample_matches_real_output(monkeypatch):
    sample = HOW.split("## What `localllm doctor` tells you", 1)[1].split("```", 2)[1].strip("\n")
    real = _doctor(monkeypatch).split("\nRun it:", 1)[0].rstrip("\n")
    assert sample == real, "doctor sample is stale: paste the output of this test's _doctor() into docs/how-it-works.md"


def test_readme_and_docs_relative_links_resolve():
    """The README was split into docs/ pages (2026-10-14): every relative link still lands on a file."""
    for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"(https?:|mailto:|#)", target):
                continue
            path = (page.parent / target.split("#", 1)[0]).resolve()
            assert path.exists(), f"{page.name}: broken link {target}"


def test_readme_ram_table_matches_measurements():
    for name, n in headline.numbers().items():
        row = next(line for line in README.splitlines() if line.startswith(f"| {name} |"))
        cells = [c.strip(" *") for c in row.strip("|").split("|")]
        assert cells[1] == f"{n['default_gb']:.2f} GB RAM" and cells[2] == f"{n['localllm_gb']:.2f} GB", row
        speeds = [float(s) for s in re.findall(r"[\d.]+", cells[3])]
        assert all(abs(s - n["localllm_tok_s"]) <= 1 and abs(s - n["default_tok_s"]) <= 1 for s in speeds), row


# "Will it run on my PC?" (#182): each row is what `localllm` really picks. VRAM as llama.cpp lists such a card,
# free RAM = about half of the RAM column, as the README says.
NAMES = {"gemma4-26b-a4b-qat": "gemma-4-26B-A4B", "qwen3.5-9b-q4": "Qwen3.5-9B", "qwen3.5-4b-q4": "Qwen3.5-4B"}
TIERS = [("| 16 GB | 16 GB |", 15.9, 8.0, "gemma4-26b-a4b-qat", False),
         ("| 12 GB | 16 GB |", 11.9, 8.0, "gemma4-26b-a4b-qat", True),
         ("| 8 GB | 32 GB |", 7.9, 16.0, "gemma4-26b-a4b-qat", True),
         ("| 8 GB | 16 GB |", 7.9, 8.0, "qwen3.5-9b-q4", False),
         ("| 6 GB | 16 GB |", 5.9, 8.0, "qwen3.5-4b-q4", False)]
HW = README.split("## Will it run on my PC?", 1)[1].split("\n## ", 1)[0]
HW_FLAT = " ".join(HW.split())


def _doctor_on(monkeypatch, vram, ram_free, lang="en", dev=True) -> str:
    d = {**DEV, "total_gb": vram, "free_gb": vram - 0.5}
    monkeypatch.setattr(cli, "_machine", lambda: (Path("llama-server"), [d] if dev else [], d if dev else None,
                                                   ram_free * 2))
    monkeypatch.setattr(runtime, "ram_available_gb", lambda: ram_free)
    monkeypatch.setattr(tune, "load", lambda: {})
    monkeypatch.setattr(runtime, "build_of", lambda server: None)
    monkeypatch.setattr(bench, "system_language", lambda: lang)
    monkeypatch.setattr("localllm.docs.index_size", lambda root=None: (0, 0.0))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        cli.cmd_doctor(None)
    return out.getvalue()


def test_hardware_block_is_right_after_install():
    heads = re.findall(r"^## (.+)$", README, flags=re.M)
    assert heads.index("Will it run on my PC?") == heads.index("Install") + 1


@pytest.mark.parametrize("row,vram,ram_free,key,offload", TIERS)
def test_hardware_rows_are_what_doctor_picks(monkeypatch, row, vram, ram_free, key, offload):
    line = next(line for line in HW.splitlines() if line.startswith(row))
    assert catalog.pick(vram, "en", ram_free) == key
    assert (catalog.cpu_moe_layers(key, vram, ram_free) > 0) == offload
    assert NAMES[key] in line and ("experts in RAM" in line) == offload, line
    assert f"[{catalog.speed(key, vram, ram_free):g} tok/s]" in line, line
    assert f"Best measured model for you: {key}" in _doctor_on(monkeypatch, vram, ram_free)


def test_hardware_block_language_exceptions_hold():
    for lang in ("zh", "ja", "es"):
        assert catalog.pick(15.9, lang, 8.0) == "qwen3.8-27b-q3"
    for vram, ram_free in [(7.9, 16.0), (11.9, 8.0)]:
        assert catalog.pick(vram, "zh", ram_free) == "qwen3.5-9b-q4"
    for lang in ("hi", "ar"):
        assert catalog.pick(7.9, lang, 8.0) == "gemma4-e4b-q4"
    assert "on 16 GB, Chinese, Japanese and Spanish get Qwen3.8-27B" in HW_FLAT
    assert "on 8-12 GB, Chinese gets Qwen3.5-9B" in HW_FLAT
    assert "on 8 GB with 16 GB RAM, Hindi and Arabic get gemma-4-E4B" in HW_FLAT


def test_hardware_block_minimums_match_the_code(monkeypatch):
    from localllm import fix
    assert f"~{catalog.min_vram_gb()} GB" in HW
    assert catalog.pick(catalog.min_vram_gb(), "en", 0.0) is not None
    assert catalog.pick(catalog.min_vram_gb() - 0.1, "en", 0.0) is None
    # no GPU: doctor points at --fix, which offers the CPU model the README names
    assert "localllm doctor --fix" in _doctor_on(monkeypatch, 0.0, 8.0, dev=False)
    assert fix.check_gpu([], True).apply == {"model": "qwen3.5-4b-q4"} and "Qwen3.5-4B on the CPU" in HW
    # the RAM it promises is the measured table below it
    ram = [n["localllm_gb"] for n in headline.numbers().values()]
    assert f"{min(ram):.1f}-{max(ram):.1f} GB of RAM" in HW_FLAT


def test_hardware_block_speeds_are_the_measured_ones():
    bench_md = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    rows = {r.split("|")[1].strip(): [c.strip() for c in r.strip("|").split("|")]
            for r in bench_md.splitlines() if r.startswith("| Qwen3.5-")}
    assert f"[{rows['Qwen3.5-4B UD-Q4_K_XL'][-1]} tok/s]" in HW                    # CPU only
    assert rows["Qwen3.5-4B UD-Q4_K_XL"][-2] == "78" and rows["Qwen3.5-9B UD-Q4_K_XL"][-2] == "42"
    assert "45 / 36 / 31 tok/s" in " ".join(HOW.split())                           # the offload runs it links to


def test_tamil_readme_has_the_same_hardware_numbers():
    ta = (ROOT / "docs" / "README.ta.md").read_text(encoding="utf-8")
    block = ta.split("## என் PC-யில் இது ஓடுமா?", 1)[1].split("\n## ", 1)[0]

    def rows(text):     # (RAM, speed) of each table row; the first cell is "none" / "இல்லை" for the no-GPU row
        return [(line.split("|")[2].strip(), re.findall(r"\[([\d.]+ tok/s)\]", line))
                for line in text.splitlines() if re.match(r"\| (\d+ GB|none|இல்லை) \|", line)]
    assert len(rows(HW)) == 6 and rows(HW) == rows(block)
    assert f"~{catalog.min_vram_gb()} GB" in block and "32 GB RAM; இது தேவை அல்ல" in ta


def test_no_model_messages_say_what_to_do(monkeypatch):
    monkeypatch.setattr(cli, "_update_notice", lambda dev, ram_free: None)
    monkeypatch.setattr(runtime, "ram_available_gb", lambda: 8.0)
    monkeypatch.setattr(bench, "system_language", lambda: "en")
    monkeypatch.setattr(cli, "_machine", lambda: (Path("llama-server"), [], None, 16.0))
    with pytest.raises(SystemExit, match="no GPU found: `localllm doctor --fix`"):
        cli._start(None, 8080, None)
    small = {**DEV, "total_gb": 4.0}
    monkeypatch.setattr(cli, "_machine", lambda: (Path("llama-server"), [small], small, 16.0))
    with pytest.raises(SystemExit, match=rf"smallest needs ~{catalog.min_vram_gb()} GB VRAM"):
        cli._start(None, 8080, None)
