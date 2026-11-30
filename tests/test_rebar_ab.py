"""tools/rebar_ab.py: the Resizable BAR A/B behind docs/benchmarks.md. Its order and its arithmetic, and the published
file of runs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rebar_ab  # noqa: E402


def test_every_build_runs_with_and_without_the_variable_and_each_repetition_starts_elsewhere():
    builds = ["b1", "b2"]
    orders = [rebar_ab.order(builds, rep) for rep in range(4)]
    assert all(sorted(o) == [("b1", False), ("b1", True), ("b2", False), ("b2", True)] for o in orders)
    assert len({o[0] for o in orders}) == 4


def test_medians_leave_out_failed_loads_and_keep_resizable_bar_on_and_off_apart():
    def line(decode, bar, **extra):
        return json.dumps({"model": "m", "build": "b1", "var": False, "small_bar": bar, "decode": decode,
                           "prompt_tps": decode * 10, "spill_gb": 0.5, **extra})
    rows = rebar_ab.medians([line(10, True), line(30, True), line(12, True), line(99, True, error="reset"),
                             line(50, False), ""])
    assert [(r["small_bar"], r["n"], r["decode"], r["prompt_tps"]) for r in rows] == [(False, 1, 50.0, 500),
                                                                                      (True, 3, 12.0, 120)]


def test_a_repetition_reads_a_new_long_prompt_every_time():
    assert rebar_ab.long_prompt(0) != rebar_ab.long_prompt(1) and rebar_ab.long_prompt(0) == rebar_ab.long_prompt(0)
    assert len(rebar_ab.long_prompt(0).split()) > 1500


def test_the_published_runs_support_what_the_docs_say_about_b12171():
    """The sentences in docs/benchmarks.md, recomputed from tools/rebar_results.jsonl (Resizable BAR off)."""
    rows = {(r["model"], r["build"], r["var"]): r
            for r in rebar_ab.medians(rebar_ab.RESULTS.read_text(encoding="utf-8").splitlines()) if r["small_bar"]}
    models = sorted({k[0] for k in rows})
    qwen = [m for m in models if m.startswith("qwen")]
    assert len(models) == 6 and len(qwen) == 4

    def ratio(model, what, a, b):
        return rows[(model, *b)][what] / rows[(model, *a)][what]
    before, after = ("b12170", 0), ("b12171", 0)
    assert all(1.5 <= ratio(m, "decode", before, after) < 1.75 for m in qwen)
    assert all(3.1 <= ratio(m, "prompt_tps", before, after) < 4.85 for m in models)
    assert all(0.973 <= ratio(m, "decode", before, after) <= 0.986 for m in models if m not in qwen)
    for m in models:                                                  # on b12171 the variable changes nothing
        assert abs(ratio(m, "decode", after, ("b12171", 1)) - 1) < 0.02
        assert abs(ratio(m, "prompt_tps", after, ("b12171", 1)) - 1) < 0.025
    old_default = {m: int(m.startswith("qwen")) for m in models}      # what localllm did on b11476
    new = [ratio(m, "decode", ("b11476", old_default[m]), ("b12171", old_default[m])) for m in models]
    assert 0.965 < min(new) and max(new) < 1.045
    assert all(1.135 < ratio(m, "prompt_tps", ("b11476", 1), ("b12171", 1)) < 1.235 for m in qwen)
    g26 = "gemma4-26b-a4b-qat"
    assert 0.87 < ratio(g26, "decode", ("b11476", 0), ("b11476", 1)) < 0.885
    assert 4.55 < ratio(g26, "prompt_tps", ("b11476", 0), ("b11476", 1)) < 4.65


def test_cpu_load_is_a_percentage_from_the_processor_times(monkeypatch):
    readings = iter([(100.0, 1000.0), (130.0, 1100.0)])             # of 100 new units of time, 30 were idle
    monkeypatch.setattr(rebar_ab, "_cpu_times", lambda: next(readings))
    assert rebar_ab.cpu_load(0) == 70.0
    monkeypatch.setattr(rebar_ab, "_cpu_times", lambda: None)
    assert rebar_ab.cpu_load(0) is None


def test_this_computer_reports_a_cpu_load():
    load = rebar_ab.cpu_load(0.5)
    assert load is None or 0 <= load <= 100

