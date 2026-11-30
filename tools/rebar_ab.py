"""A/B of llama.cpp builds, with and without GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM, using localllm's own launch.

  python tools/rebar_ab.py run 0 gemma4-26b-a4b-qat,qwen3.8-27b-q3 [--builds b11476,b12171]     one repetition
  python tools/rebar_ab.py summary                                    medians of everything in rebar_results.jsonl

One repetition loads every model once on every (build, variable off/on), in an order that rotates with the repetition
number, so neither drift nor "the first run of a build compiles shaders" favours one. Run repetitions 0, 1 and 2 and use
the medians. Per load: one warm-up answer, two decode answers (the prompts of tools/runner.decode_speed) and one long
prompt for prompt-reading speed, without the prompt cache. Each line records whether Resizable BAR looked off, the
driver and how busy the GPU and CPU were just before the server started, so runs from before and after a BIOS change stay apart
and a disturbed run can be seen. Close other GPU programs and wait for an idle CPU first: with other programs using about
half of it, decoding and prompt reading here were measured much slower. The builds must already
be unpacked under LOCALLLM_HOME (localllm downloads the one in LOCALLLM_LLAMA_BUILD on first use).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))
from localllm import catalog, report, runtime, tune  # noqa: E402
import runner  # noqa: E402

RESULTS = Path(__file__).with_name("rebar_results.jsonl")
VAR = "GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM"
WORDS = ("river stone market lantern copper window orchard signal harbor meadow engine paper violin glacier "
         "desert comet teacher bridge salt forest").split()


def order(builds: list[str], rep: int) -> list[tuple[str, bool]]:
    """Every (build, variable on) once, starting at a different one in each repetition."""
    configs = [(b, v) for b in builds for v in (False, True)]
    start = rep % len(configs)
    return configs[start:] + configs[:start]


def long_prompt(rep: int) -> str:
    """About 1,800 words, new in each repetition so that nothing can be reused."""
    rng = random.Random(1000 + rep)
    return " ".join(rng.choice(WORDS) for _ in range(1800)) + "\nReply with the single word: done."


def medians(lines: list[str]) -> list[dict]:
    """One row per (Resizable BAR state, model, build, variable) over the runs that finished."""
    runs = defaultdict(list)
    for line in lines:
        if line.strip():
            r = json.loads(line)
            if "error" not in r and r.get("decode") and r.get("prompt_tps"):
                runs[(r.get("small_bar"), r["model"], r["build"], int(r["var"]))].append(r)
    return [{"small_bar": k[0], "model": k[1], "build": k[2], "var": k[3], "n": len(v),
             "decode": round(statistics.median(x["decode"] for x in v), 1),
             "prompt_tps": round(statistics.median(x["prompt_tps"] for x in v)),
             "spill_gb": statistics.median(x.get("spill_gb") or 0 for x in v)}
            for k, v in sorted(runs.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2], kv[0][3]))]


def _cpu_times() -> tuple[float, float] | None:
    """(idle, total) processor time since boot, all cores together; None where it is not known."""
    if os.name == "nt":
        import ctypes
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        return float(idle.value), float(kernel.value + user.value)          # kernel time includes idle time
    try:
        fields = [float(v) for v in Path("/proc/stat").read_text(encoding="ascii").split("\n", 1)[0].split()[1:9]]
    except (OSError, ValueError):
        return None
    return fields[3] + fields[4], sum(fields)                               # idle + iowait


def cpu_load(seconds: float = 5.0) -> float | None:
    """Percent of the whole processor in use over the next `seconds`."""
    before = _cpu_times()
    time.sleep(seconds)
    after = _cpu_times()
    if not before or not after or after[1] <= before[1]:
        return None
    return round(min(100.0, max(0.0, 100 * (1 - (after[0] - before[0]) / (after[1] - before[1])))), 1)


def gpu_load() -> float | None:
    """Windows: how busy the graphics engines are right now, in percent summed over every process and engine; None
    where that is not known."""
    if os.name != "nt":
        return None
    script = ("(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue)"
              ".CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object Sum")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True,
                             timeout=60)
        return round(float(out.stdout.strip().replace(",", ".")), 1)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def ask(url: str, prompt: str, n: int) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["timings"]


def server(build: str) -> Path:
    os.environ["LOCALLLM_LLAMA_BUILD"] = build
    os.environ.pop("LOCALLLM_LLAMA_SERVER", None)
    found = runtime.installed_server()
    if not found or runtime.build_of(found) != build:
        sys.exit(f"{build} is not unpacked under {runtime.HOME / 'llama.cpp'}")
    return found


def measure(exe: Path, key: str, build: str, var: bool, rep: int, dev: dict, state: dict) -> dict:
    """One load of one model on one build. Never raises: a failure is a field of the returned line."""
    from localllm.cli import _model_path
    url = f"http://127.0.0.1:{runner.PORT}"
    env = {k: v for k, v in os.environ.items() if k != VAR}
    if var:
        env[VAR] = "1"
    args = runtime.server_args(_model_path(key), dev["id"], runner.PORT, catalog.MIN_CTX, catalog.MODELS[key]["mtp"])
    rec = {"date": time.strftime("%Y-%m-%d"), **state, "rep": rep, "model": key, "build": build, "var": var,
           "gpu_before_pct": gpu_load(), "cpu_before_pct": cpu_load()}      # the CPU last: reading the GPU costs some
    start = time.time()
    proc = subprocess.Popen([str(exe), *args], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    runtime.kill_with_parent(proc)          # a run that is stopped must not leave a server on the port
    try:
        runner.wait_up(proc, url)
        rec["load_s"] = round(time.time() - start, 1)
        ask(url, "Warm up.", 160)
        speeds = [ask(url, p, 160)["predicted_per_second"] for p in
                  ("Write a short paragraph about the ocean and the moon.",
                   "Explain in a few sentences how a bicycle stays upright.")]
        rec["decode"] = round(sum(speeds) / len(speeds), 2)
        timings = ask(url, long_prompt(rep), 4)
        rec["prompt_tps"] = round(timings["prompt_per_second"], 1)
        rec["prompt_n"] = timings["prompt_n"]
        memory = runtime.process_memory(proc.pid)
        for name in ("vram_gb", "spill_gb"):
            rec[name] = None if memory[name] is None else round(memory[name], 2)
    except Exception as e:  # noqa: BLE001 - one failed load is a line in the results, the rest still run
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    return rec


def machine(exe: Path) -> tuple[dict, dict]:
    """(the device, what each line records about this PC)."""
    dev = runtime.best_device(runtime.devices(exe))
    return dev, {"gpu": dev["name"], "small_bar": tune.detect_small_bar(dev["name"]), "driver": report.driver()}


def show(rec: dict) -> str:
    return (f"rep {rec['rep']} {rec['model']:20} {rec['build']} var={int(rec['var'])}  decode {rec.get('decode')}  "
            f"prompt {rec.get('prompt_tps')}  spill {rec.get('spill_gb')}  CPU before {rec.get('cpu_before_pct')}%  "
            f"GPU before {rec.get('gpu_before_pct')}%  "
            f"{rec.get('error', '')}")


def run(rep: int, keys: list[str], builds: list[str], results: Path = RESULTS) -> None:
    exes = {b: server(b) for b in builds}
    dev, state = machine(exes[builds[0]])
    for key in keys:
        for build, var in order(builds, rep):
            rec = measure(exes[build], key, build, var, rep, dev, state)
            with open(results, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(show(rec), flush=True)
            time.sleep(2)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("run")
    one.add_argument("rep", type=int)
    one.add_argument("models", help="comma-separated catalog keys")
    one.add_argument("--builds", default=runtime.LLAMA_BUILD, help="comma-separated, e.g. b11476,b12171")
    sub.add_parser("summary")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.rep, a.models.split(","), a.builds.split(","))
        return
    print(f"{'ReBAR':6} {'model':20} {'build':7} var  n  decode tok/s  prompt tok/s  shared GB")
    for r in medians(RESULTS.read_text(encoding="utf-8").splitlines()):
        bar = {True: "off", False: "on", None: "?"}[r["small_bar"]]
        print(f"{bar:6} {r['model']:20} {r['build']:7} {r['var']}   {r['n']}  {r['decode']:12.1f}  "
              f"{r['prompt_tps']:12}  {r['spill_gb']:9.2f}")


if __name__ == "__main__":
    main()
