"""#95: the llama.cpp bump process - smoke-test verdicts, build-aware server lookup, stale-score notes."""
import sys
from pathlib import Path

from localllm import catalog, runtime

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import smoke_build  # noqa: E402

OK = {"loaded": True, "answer": "Paris.", "tok_s": 90.0, "spill_gb": 0.6}


def test_verdict_passes_a_build_within_tolerance():
    assert smoke_build.verdict({**OK, "tok_s": 87.0}, OK, 0.05) == []


def test_verdict_names_every_problem():
    assert smoke_build.verdict({"loaded": False, "error": "boom"}, OK, 0.05) == ["does not load: boom"]
    why = smoke_build.verdict({**OK, "answer": "Lyon", "tok_s": 80.0, "spill_gb": 3.0}, OK, 0.05)
    assert len(why) == 3 and "-11%" in why[2]


def test_find_server_uses_the_wanted_build(tmp_path, monkeypatch):
    for b in (runtime.LLAMA_BUILD, "b99998"):
        (tmp_path / "llama.cpp" / b).mkdir(parents=True)
        (tmp_path / "llama.cpp" / b / runtime.EXE).write_text("")
    monkeypatch.setattr(runtime, "HOME", tmp_path)
    monkeypatch.delenv("LOCALLLM_LLAMA_SERVER", raising=False)
    monkeypatch.delenv("LOCALLLM_LLAMA_BUILD", raising=False)
    assert runtime.find_server().parent.name == runtime.LLAMA_BUILD   # the pin, though a newer one is unpacked
    monkeypatch.setenv("LOCALLLM_LLAMA_BUILD", "b99998")
    assert runtime.find_server().parent.name == "b99998"
    assert runtime.build_of(runtime.find_server()) == "b99998"


def test_build_note_only_when_the_builds_differ():
    key = "gemma4-26b-a4b-qat"
    assert catalog.build_note(key, catalog.MODELS[key]["build"]) is None
    assert catalog.build_note(key, None) is None
    assert "newer" in catalog.build_note(key, "b99999")
    assert all(m.get("build") for m in catalog.MODELS.values())


def test_weights_a_model_keeps_in_ram_by_design_are_not_a_spill():
    """gemma-4 E4B on an RX 9070 XT: 2.6 GB shared on b11476 and 2.3 GB on b12171, its ~2.5 GB of embeddings. The bump
    was refused for the build that used less."""
    e4b = catalog.MODELS["gemma4-e4b-q4"]["cpu_mapped_gb"]
    new, old = {**OK, "spill_gb": 2.33}, {**OK, "spill_gb": 2.55}
    assert smoke_build.verdict(new, old, 0.05, e4b) == []
    assert any("spilled" in w for w in smoke_build.verdict(new, old, 0.05)), "without the allowance it is a spill"
    assert any("spilled" in w for w in smoke_build.verdict({**OK, "spill_gb": e4b + 1.6}, old, 0.05, e4b))


def test_only_a_model_that_keeps_more_than_the_normal_limit_in_ram_gets_an_allowance():
    assert smoke_build.in_ram_by_design("gemma4-e4b-q4") == catalog.MODELS["gemma4-e4b-q4"]["cpu_mapped_gb"] > 1.5
    assert smoke_build.in_ram_by_design("qwen3.8-27b-q3") == 0.0        # maps 0.5 GB: inside the normal limit
    assert smoke_build.in_ram_by_design("gemma4-26b-a4b-qat") == 0.0    # nothing mapped
