"""make-localllm-easier: one command, the best local AI your computer can run.

  localllm                  check this PC, pick the best model, download, start, open the chat page
  localllm doctor           what GPU/RAM you have and which model fits
  localllm list             every model we have measured
  localllm tune             measure the fastest llama.cpp settings for this PC once (kept only if >= 1.1x faster)
  localllm chat             chat in this terminal (starts the model if it isn't running)
  localllm route [--test P] routing config; compare one prompt local vs your cloud keys
  localllm serve [MODEL]    start an OpenAI-compatible server only (http://127.0.0.1:8080/v1)
  localllm eval             score a running server in English + your language (global and local exams)
  localllm report           your GPU, tuned settings and scores in one JSON + a prefilled issue to share them
  localllm savings          tokens answered locally this month (and $ at the prices you set)
  localllm bugreport        a zip to attach to a bug report (no keys, no user name)
  localllm connect TOOL     point hermes / opencode / claude-code / codex / aider / cline / obsidian at the local endpoint
  localllm import           reuse models Ollama / LM Studio / Jan already downloaded (dry run; --apply checks and reuses them)
  localllm launch TOOL      start localllm (profile max) + connect + the agent, undo the config when it exits
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from . import __version__, catalog, i18n, net, runtime


def _say(msg: str) -> None:
    print(f"[localllm] {msg}", flush=True)


class IncompleteDownload(Exception):
    """The server closed the connection before Content-Length bytes arrived (the .part file is kept)."""


class ChecksumError(Exception):
    """A downloaded file is not the one we measured: it was deleted, nothing was run from it."""


def _download(url: str, dest: Path, label: str, timeout: float = 60, sha256: str | None = None, progress=None) -> None:
    """Resumable download with a one-line progress bar and ETA. timeout is per connect/read: a stalled link raises.
    With sha256 the finished file must match it, else it is deleted and ChecksumError says so.
    progress(done_bytes, total_bytes, bytes_per_s) replaces the bar (background downloads, #116)."""
    from .downloads import eta
    import hashlib
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    h = hashlib.sha256()
    with net.urlopen(req, timeout=timeout) as r:
        done = done if r.status == 206 else 0           # a server that ignores Range sends the whole file again
        if done and sha256:
            with open(tmp, "rb") as f:                   # resumed: hash what is already on disk first
                while chunk := f.read(1 << 22):
                    h.update(chunk)
        total = done + int(r.headers.get("Content-Length") or 0)
        t0, got = time.time(), 0
        with open(tmp, "ab" if done else "wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk); got += len(chunk)
                if sha256:
                    h.update(chunk)
                rate = got / max(time.time() - t0, 1e-3)
                if progress:
                    progress(done + got, total, rate)
                elif total:
                    pct = 100 * (done + got) / total
                    left = eta((total - done - got) / rate if rate else None)
                    print(f"\r  {label}: {pct:5.1f}% of {total / 2**30:.1f} GB  ({rate / 2**20:.0f} MB/s"
                          f"{', ' + left + ' left' if left else ''})  ", end="", flush=True)
    if not progress:
        print()
    if total and done + got < total:                    # the link closed early: keep the .part to resume from
        raise IncompleteDownload(f"{label}: got {done + got} of {total} bytes")
    if sha256 and h.hexdigest() != sha256.lower():
        tmp.unlink()
        raise ChecksumError(f"{label}: SHA-256 is {h.hexdigest()}, expected {sha256}. The file was deleted; "
                            "run the command again to download it fresh. If it fails again, please open an issue.")
    tmp.replace(dest)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":                     # os.kill(pid, 0) would send Ctrl+C on Windows
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return code.value == 259                         # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _take_lock(dest: Path) -> Path | None:
    """One writer per model file across processes: <file>.part.lock holds the writer's pid. Returns the lock path if
    this process got it, None if a live process holds it (a lock left by a dead one is taken over)."""
    lock = dest.with_suffix(dest.suffix + ".part.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return lock
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if _pid_alive(pid) and pid != os.getpid():
                return None
            try:
                lock.unlink()                            # stale: its process is gone
            except OSError:
                return None
    return None


LOCK_POLL_S = 5.0


def _fetch(url: str, dest: Path, label: str, sha256: str | None, tries: int = 5, progress=None) -> None:
    """_download, resumed after a dropped connection (up to `tries` times); a checksum mismatch exits. If another
    localllm is already downloading this file, wait for it instead of writing the same .part."""
    lock = _take_lock(dest)
    if lock is None and not progress:
        _say(f"another localllm is already downloading {label}; waiting for it to finish ...")
    while lock is None:
        if dest.exists():
            return
        time.sleep(LOCK_POLL_S)
        lock = _take_lock(dest)
    try:
        if dest.exists():                                # finished by the other process while we waited
            return
        _fetch_locked(url, dest, label, sha256, tries, progress)
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def _fetch_locked(url: str, dest: Path, label: str, sha256: str | None, tries: int, progress) -> None:
    for attempt in range(1, tries + 1):
        try:
            _download(url, dest, label, sha256=sha256, progress=progress)
            return
        except ChecksumError as e:
            sys.exit(f"[localllm] {e}")
        except (IncompleteDownload, OSError, http.client.HTTPException) as e:   # URLError, timeouts, resets
            if attempt == tries:
                sys.exit(f"[localllm] download failed {tries} times ({e}); run the command again to resume it")
            if not progress:
                _say(f"connection dropped ({e}); resuming ({attempt}/{tries - 1}) ...")
            time.sleep(min(30, 2 ** attempt))


def _hf_url(m: dict, name: str) -> str:
    return f"https://huggingface.co/{m['repo']}/resolve/{m.get('rev', 'main')}/{name}"


ASSUME_YES = False   # --yes, or LOCALLLM_YES=1: never ask (scripts, installers)
CONSENTED: set[str] = set()      # models the person already agreed to download this run (asked once, up front)
NO_THINK: set[str] = set()       # models started with reasoning off (the first-run starter, #116)


def confirm(question: str) -> bool:
    """Ask before a big download when a person is at the terminal; scripts (no TTY) and --yes go ahead."""
    if ASSUME_YES or os.environ.get("LOCALLLM_YES") or not sys.stdin.isatty():
        return True
    try:
        return input(f"[localllm] {question} [Y/n] ").strip().lower() in ("", "y", "yes")
    except EOFError:
        return True


def _have_model(key: str) -> Path | None:
    """The model's file if it is on disk (LOCALLLM_MODELS folders first, then ~/.localllm/models, then another app's
    file that `localllm import --apply` verified and still matches), else None."""
    m = catalog.MODELS[key]
    for d in [*filter(None, os.environ.get("LOCALLLM_MODELS", "").split(os.pathsep)), runtime.HOME / "models"]:
        if (Path(d) / m["file"]).exists():
            return Path(d) / m["file"]
    from . import importer
    return importer.referenced(key)


def _fetch_model(key: str) -> Path:
    """Download a catalog model to ~/.localllm/models, checked against its SHA-256 (no question asked)."""
    m = catalog.MODELS[key]
    dest = runtime.HOME / "models" / m["file"]
    _fetch(_hf_url(m, m["file"]), dest, m["file"], m.get("sha256"))
    return dest


def _model_path(key: str) -> Path:
    m = catalog.MODELS[key]
    found = _have_model(key)
    if found:
        return found
    dest = runtime.HOME / "models" / m["file"]
    if not dest.exists():
        if key not in CONSENTED and not confirm(i18n.t("cli_confirm_download", key=key, gb=m["gb"], dir=dest.parent)):
            sys.exit("[localllm] nothing downloaded. `localllm list` shows the models; `--model KEY` picks another.")
        _say(f"downloading {key} ({m['gb']} GB, one time) ...")
        _fetch(_hf_url(m, m["file"]), dest, m["file"], m.get("sha256"))
    return dest


def _mmproj_path(key: str) -> Path | None:
    """The model's vision projector, downloaded on first use. Repos name it alike (mmproj-F16.gguf), so the local copy
    is prefixed with the repo name."""
    m = catalog.MODELS[key]
    if not m.get("mmproj"):
        return None
    name = f"{m['repo'].split('/')[-1]}-{m['mmproj']}"
    for d in filter(None, os.environ.get("LOCALLLM_MODELS", "").split(os.pathsep)):
        if (Path(d) / name).exists():
            return Path(d) / name
    dest = runtime.HOME / "models" / name
    if not dest.exists():
        _say(f"downloading the vision projector for {key} ({m['mmproj_gb']} GB, one time) ...")
        _fetch(_hf_url(m, m["mmproj"]), dest, name, m.get("mmproj_sha256"))
    return dest


def _machine():
    server = runtime.find_server()
    devs = runtime.devices(server)
    return server, devs, runtime.best_device(devs), runtime.ram_gb()


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _PoolProc:
    """Looks like a Popen to the commands: wait()/terminate() for a smart pool of lazy-loaded models."""
    def __init__(self, p, gw):
        self.pool, self.gateway = p, gw

    def wait(self):
        while True:
            time.sleep(3600)

    def terminate(self):
        self.pool.close()
        self.gateway.shutdown()


def _lan(host: str | None, api_key: str | None, require_local: bool = False) -> tuple[str, str | None, str]:
    """(bind address, API key, address to show). A non-loopback host, or --require-key-local, always gets a key:
    given, from LOCALLLM_API_KEY, or generated here and printed once."""
    from . import gateway
    host = host or "127.0.0.1"
    api_key = api_key or os.environ.get("LOCALLLM_API_KEY") or None
    if gateway.is_loopback(host) and not require_local:
        return host, api_key, "127.0.0.1"
    if not api_key:
        import secrets
        api_key = secrets.token_urlsafe(24)
        _say(f"API key for other devices (shown once, keep it secret): {api_key}")
    if gateway.is_loopback(host):
        return host, api_key, "127.0.0.1"
    shown = host
    if host in ("0.0.0.0", "::"):
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            try:
                sock.connect(("192.0.2.1", 9))        # no packet is sent: this only picks the LAN interface
                shown = sock.getsockname()[0]
            except OSError:
                shown = socket.gethostname()
    return host, api_key, shown


def _start(key: str | None, port: int, ctx: int | None, models: str | None = None, host: str | None = None,
           api_key: str | None = None, require_local: bool = False, idle_min: float | None = None,
           vision: bool = False, profile: str = "lean", ui: bool = False, qr_key: bool = False,
           swappable: bool = False, embeddings: bool = False):
    """ctx None = the profile's context (8k lean; what fits the GPU in max). ui: serve the chat workspace at /.
    qr_key: LAN mode's QR code carries the key too. embeddings: answer /v1/embeddings with multilingual-e5-small."""
    host, api_key, shown = _lan(host, api_key, require_local)
    trust = not require_local
    if shown != "127.0.0.1":
        _say(f"LAN mode: other devices use http://{shown}:{port} with the key; this PC needs none")
        _print_qr(f"http://{shown}:{port}/" + (f"?key={api_key}" if qr_key and api_key else ""), qr_key)
    server, _devs, dev, _ram = _machine()
    from .bench import system_language
    from . import taskclf
    ram_free = runtime.ram_available_gb()
    _update_notice(dev, ram_free)
    clf = taskclf.Classifier(server) if (models or embeddings) else None   # the router's e5 server, shared (#158)
    emb = clf.embeddings_url if embeddings else None
    if embeddings:
        _say(f"embeddings: POST /v1/embeddings answers with {taskclf.EMBED_MODEL} on the CPU (no VRAM, "
             f"~{taskclf.EMBED_RAM_GB:g} GB RAM est.); it starts on the first request")
    if models:
        if not dev:
            sys.exit("[localllm] --models needs a GPU")
        keys = catalog.auto_pool(dev["total_gb"], ram_free, profile) if models == "auto" else models.split(",")
        bad = [k for k in keys if k not in catalog.MODELS]
        if bad or not keys:
            sys.exit(f"[localllm] unknown or unfitting models: {bad or models}. See `localllm list`.")
        from . import gateway, pool
        first = catalog.pick(dev["total_gb"], system_language(), ram_free, candidates=keys)
        _say(f"smart routing between {', '.join(keys)}" + (f" ({profile} profile)" if models == "auto" else ""))
        ctxs = {k: ctx or catalog.context_for(k, dev["total_gb"], ram_free, profile) for k in keys}
        need = sum(catalog.MODELS[k]["gb"] + catalog.MODELS[k]["kv_kb_per_token"] * ctxs[k] / 2**20
                   + catalog.MODELS[k]["fixed_cache_gb"] + (catalog.MODELS[k].get("mmproj_gb", 0) if vision else 0)
                   for k in keys) + 1.0     # + ~1 GB driver/compute buffers
        resident = need <= dev["total_gb"]
        _say(f"all {len(keys)} models fit in VRAM together ({need:.1f} GB): no swaps" if resident else
             f"they need {need:.1f} GB together: one at a time, swapped only when another is clearly better")
        # clf: math/code/translate in any language; its server starts on the 1st message
        p = pool.Pool(keys, lambda k: _launch(k, server, dev, ctxs[k], ram_free, vision, profile), dev["total_gb"],
                      ram_free, first,
                      resident, files=None if resident else {k: _model_path(k) for k in keys}, classifier=clf,
                      idle_unload_s=pool.IDLE_UNLOAD_S if idle_min is None else idle_min * 60)
        return (_PoolProc(p, gateway.serve(p, host=host, port=port, model_name="localllm-auto", api_key=api_key,
                                            trust_loopback=trust, status=lambda: _status(p.proc, p.current),
                                            ui=_ui(keys, True, dev, ram_free) if ui else None,
                                            meter=_meter(), embeddings=emb)),
                f"http://127.0.0.1:{port}")
    key = key or (catalog.pick(dev["total_gb"], system_language(), ram_free) if dev else None)
    if not key:
        sys.exit("[localllm] no measured model fits this GPU yet (need >= 10 GB VRAM). See `localllm list`.")
    if swappable:                   # the first run's starter: it moves to the best model when that is downloaded (#128)
        from . import gateway, hotswap
        sw = hotswap.Switchable(key, lambda k: _launch(k, server, dev, ctx if k == key else None, ram_free, vision,
                                                         profile))
        gw = gateway.serve(sw, host=host, port=port, model_name=key, api_key=api_key, trust_loopback=trust,
                           status=lambda: _status(sw.proc, sw.key), ui=_ui([key], False, dev, ram_free) if ui else None,
                           meter=_meter(), embeddings=emb)
        return _PoolProc(sw, gw), f"http://127.0.0.1:{port}"
    proc, url = _launch(key, server, dev, ctx, ram_free, vision, profile)
    from . import gateway
    proc.gateway = gateway.serve(url, host=host, port=port, model_name=key, api_key=api_key,
                                  trust_loopback=trust, status=lambda: _status(proc, key),
                                  ui=_ui([key], False, dev, ram_free) if ui else None, meter=_meter(),
                                  embeddings=emb)
    return proc, f"http://127.0.0.1:{port}"


def _print_qr(url: str, with_key: bool = False) -> None:
    """A QR code of the LAN address for a phone camera (#122). The key stays out unless --qr-key."""
    if not sys.stdout.isatty():
        return
    from . import qr
    try:
        "█▀▄".encode(sys.stdout.encoding or "ascii")
        plain = False
    except (UnicodeEncodeError, LookupError):        # e.g. a Windows console on a legacy code page
        plain = True
    print(qr.terminal(qr.encode(url, "M"), plain=plain))
    _say("scan it with the phone's camera" + (" - this code contains the key: anyone who sees it can use this PC"
                                              if with_key else ", then type the key shown above"))


def _meter():
    from . import meter
    return meter.Meter()


def _ui(keys: list[str], choosable: bool, dev: dict | None = None, ram_free: float = 0.0) -> dict:
    from . import workspace
    from .bench import system_language
    store = workspace.Sessions()
    _say(f"chat workspace: chats are saved in {store.dir}")
    lang = system_language()
    downloads = workspace.Downloads(_fetch_model, lambda k: runtime.HOME / "models" / (catalog.MODELS[k]["file"] + ".part"))
    vram = dev["total_gb"] if dev else 0.0
    from . import docs
    return {"sessions": store, "catalog": workspace.catalog_info(keys, lang, choosable), "downloads": downloads,
            "models": lambda: workspace.browser_info(vram, ram_free, lang, keys, _have_model, downloads),
            "docs": docs.Library()}     # chat with your files (#113); the e5 server starts on the first file


def _status(proc, key: str | None) -> dict:
    """For GET /localllm/status: what the running llama-server uses right now."""
    from . import meter
    saved = meter.line(meter.Meter().month())
    from . import downloads
    st = downloads.state()
    dl = downloads.line(st)
    extra = {"download": dl, "download_state": st} if dl else {}   # text for `localllm chat`, state for the page
    if NOTICE[0]:
        extra["notice"] = NOTICE[0]                                   # update notice (#120)
    if proc is None:
        return {"loaded": False, "savings": saved, **extra}
    return {"loaded": True, "running": key, "spill_warn_gb": runtime.SPILL_WARN_GB, "savings": saved, **extra,
            **runtime.process_memory(proc.pid)}


NOTICE: list[str | None] = [None]     # the update notice shown in the chat page's status box


def _update_notice(dev: dict | None, ram_free: float) -> None:
    """Show the saved update notice, if any, and refresh it in the background (at most once a day; #120)."""
    from . import updates
    from .bench import system_language
    try:
        NOTICE[0] = updates.notice(dev["total_gb"] if dev else 0.0, system_language(), ram_free)
        if NOTICE[0]:
            _say(NOTICE[0] + "   (off: localllm updates off)")
        updates.fetch_in_background()
    except Exception:  # noqa: BLE001 - a notice must never stop localllm from starting
        pass


def cmd_updates(a) -> None:
    from . import updates
    if a.action == "check":
        if updates.enabled():
            updates.fetch(force=True)
        print(updates.notice() or ("no update notices are on" if not updates.enabled() else "up to date"))
        return
    print(updates.set_enabled(a.action == "on"))


def _warn_spill(pid: int) -> None:
    spill = runtime.gpu_spill_gb(pid)
    if spill and spill > runtime.SPILL_WARN_GB:
        _say(f"warning: {spill:.1f} GB of the model spilled from the GPU into system RAM - answers will be "
             "slower. Close other GPU-heavy apps or pick a smaller model (`localllm list`).")


def _launch(key: str, server, dev, ctx: int | None, ram_free: float, vision: bool = False,
            profile: str = "lean") -> tuple[subprocess.Popen, str]:
    """Start llama-server for `key` on a private port; return once it answers /health. The vision projector is loaded
    only with `vision`, so text-only use costs no extra VRAM or RAM."""
    ctx = ctx or catalog.context_for(key, dev["total_gb"] if dev else 0.0, ram_free, profile)
    cpu_moe = (catalog.cpu_moe_layers(key, dev["total_gb"], ram_free) or 0) if dev else 0
    if cpu_moe:
        _say(f"{key} doesn't fit the GPU whole: keeping the experts of {cpu_moe} layers in system RAM")
    model = _model_path(key)
    from . import tune
    tuned = tune.load().get(tune.machine_key(dev["name"] if dev else "cpu", catalog.MODELS[key]["file"], server))
    mtp = (tuned["mtp"] if tuned else catalog.MODELS[key]["mtp"]) if catalog.MODELS[key]["mtp"] else False
    inner = _free_port()   # llama-server listens privately; the gateway on `port` speaks OpenAI/Anthropic/Ollama/Gemini
    args = runtime.server_args(model, dev["id"] if dev else None, inner, ctx, mtp, cpu_moe=cpu_moe, profile=profile)
    if key in NO_THINK:          # first-run starter: answer right away instead of reasoning first (#116)
        args += ["--reasoning-budget", "0"]
    if profile == "max":
        _say(f"profile max: {ctx // 1000}k-token context, larger prompt cache in RAM")
    if vision:
        mmproj = _mmproj_path(key)
        if mmproj:
            args += ["--mmproj", str(mmproj)]
        else:
            _say(f"{key} has no vision projector: images will be refused")
    runtime.HOME.mkdir(parents=True, exist_ok=True)
    log = open(runtime.HOME / "llama-server.log", "ab")
    proc = subprocess.Popen([str(server), *args], env=runtime.server_env(tuned, catalog.MODELS[key].get("vk_fix", True)), stdout=log, stderr=subprocess.STDOUT)
    runtime.kill_with_parent(proc)       # Windows: if this process is killed outright, llama-server goes with it
    _say(f"loading {key} on {dev['name'] if dev else 'CPU'} ...")
    url = f"http://127.0.0.1:{inner}"
    for _ in range(3000):
        if proc.poll() is not None:
            sys.exit(f"[localllm] llama-server stopped (exit {proc.returncode}); log: {runtime.HOME / 'llama-server.log'}")
        try:
            if b'"ok"' in urllib.request.urlopen(url + "/health", timeout=2).read():
                threading.Thread(target=_warn_spill, args=(proc.pid,), daemon=True).start()   # ~1.5 s: off the path
                return proc, url
        except OSError:
            pass
        time.sleep(0.1)   # poll fast: every 100 ms counts in a model swap
    proc.kill()
    sys.exit("[localllm] model did not load within 5 minutes")


def first_run() -> bool:
    """No model downloaded yet (and none in LOCALLLM_MODELS): the first `localllm` shows doctor before anything big."""
    have = list((runtime.HOME / "models").glob("*.gguf")) if (runtime.HOME / "models").exists() else []
    if have or os.environ.get("LOCALLLM_MODELS"):
        return False
    from . import importer
    return not any(importer.referenced(k) for k in catalog.MODELS)


def _starter_plan(a) -> tuple[str | None, str | None]:
    """(model to start with, model to download behind it). On a first run whose best model isn't downloaded, start the
    small starter model so chat works in about a minute and fetch the best one in the background (#116)."""
    if a.model or getattr(a, "models", None) or os.environ.get("LOCALLLM_NO_STARTER"):
        return a.model, None
    from .bench import system_language
    _server, _devs, dev, _ram = _machine()
    if not dev:
        return None, None
    ram_free = runtime.ram_available_gb()
    best = catalog.pick(dev["total_gb"], system_language(), ram_free)
    if not best or _have_model(best):
        return best, None
    start = catalog.starter(dev["total_gb"], ram_free)
    if not start or start == best:
        return best, None
    return start, best


def _ask_first_run(start: str, later: str) -> str:
    """One question before a first run downloads anything: 'both', 'starter' or 'none'. --yes, LOCALLLM_YES and scripts
    (no terminal) mean both, like every other download."""
    s, b = catalog.MODELS[start], catalog.MODELS[later]
    if ASSUME_YES or os.environ.get("LOCALLLM_YES") or not sys.stdin.isatty():
        return "both"
    q = i18n.t("cli_first_run_ask", start=start, sgb=s["gb"], best=later, bgb=b["gb"]) + " [Y/n/s] "
    try:
        ans = input(f"[localllm] {q}").strip().lower()
    except EOFError:
        return "both"
    return "starter" if ans in ("s", "starter") else "none" if ans in ("n", "no") else "both"


def cmd_run(a) -> None:
    if first_run() and not a.model and sys.stdin.isatty():
        _say(i18n.t("cli_first_run"))
        cmd_doctor(a)
        print()
    key, later = _starter_plan(a)
    if later:
        choice = _ask_first_run(key, later)
        if choice == "none":
            sys.exit("[localllm] nothing downloaded. `localllm list` shows the models; `--model KEY` picks one.")
        CONSENTED.add(key)
        if choice == "starter":
            _say(i18n.t("cli_starter_only", start=key, best=later))
            later = None
        else:
            CONSENTED.add(later)
            NO_THINK.add(key)                  # quick first answers until the best model is in
            s, b = catalog.MODELS[key], catalog.MODELS[later]
            _say(f"starting with {key} ({s['gb']} GB) so you can chat in about a minute; {later} ({b['gb']} GB), the "
                 "best model for this PC, downloads in the background (`/status` in chat shows how far)")
    proc, url = _start(key, a.port, a.ctx, getattr(a, "models", None), a.host, a.api_key,
                       getattr(a, "require_key_local", False), idle_min=getattr(a, "idle_unload", None),
                       vision=getattr(a, "vision", False), profile=getattr(a, "profile", "lean"),
                       ui=getattr(a, "ui", True), qr_key=getattr(a, "qr_key", False), swappable=bool(later),
                       embeddings=getattr(a, "embeddings", False))
    _say(i18n.t("cli_ready", url=url) + f"   API: {url}/v1 (OpenAI), {url}/v1/messages (Anthropic), {url}/api (Ollama), "
         f"{url}/v1beta (Gemini)   Ctrl+C to stop")
    if later:
        sw = getattr(proc, "pool", None)          # the hot-switchable starter (#128), if _start made one
        _background(later, sw) if sw is not None else _background(later)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()


def _background(key: str, switchable=None):
    """Download `key` behind the running starter model. With `switchable` (hotswap.Switchable) the server moves to it
    as soon as it is in place, between answers (#128); without, say once that a restart switches."""
    from . import downloads
    m = catalog.MODELS[key]
    dest = runtime.HOME / "models" / m["file"]
    done = (lambda k: _switch_to(switchable, k)) if switchable is not None else \
        (lambda k: _say(f"{k} is downloaded - the best model for this PC. Press Ctrl+C and run `localllm` "
                        "again to switch to it."))
    return downloads.start(
        key, lambda progress: _fetch(_hf_url(m, m["file"]), dest, m["file"], m.get("sha256"), progress=progress),
        on_done=done)


def _switch_to(sw, key: str) -> dict:
    """The download is done: move the running server to `key` after the answer in progress, and say how it went."""
    from . import downloads
    downloads.mark(status="switching")
    _say(f"{key} is downloaded - switching to it after the answer in progress")
    r = sw.switch(key)
    if "error" in r:
        downloads.mark(status="switch_failed", error=r["error"])
        _say(f"{key} didn't start ({r['error']}); still on {r['from']} - restart localllm to try again")
    else:
        downloads.mark(status="switched", switch_s=r["seconds"])
        _say(f"now running {key}, the best model for this PC (switched in {r['seconds']:g} s)")
    return r


def cmd_chat(a) -> None:
    from . import chat
    url = a.url or f"http://127.0.0.1:{a.port}"
    if chat.server_alive(url):
        chat.repl(url)
        return
    if a.url:
        sys.exit(f"[localllm] nothing is answering at {a.url}")
    proc, url = _start(a.model, a.port, a.ctx, getattr(a, "models", None),
                       idle_min=getattr(a, "idle_unload", None), vision=getattr(a, "vision", False),
                       profile=getattr(a, "profile", "lean"))
    try:
        chat.repl(url, a.model or "")
    finally:
        proc.terminate()


def cmd_tune(a) -> None:
    from . import tune
    from .bench import system_language
    server, _devs, dev, _ram = _machine()
    if not dev:
        sys.exit("[localllm] no GPU found to tune")
    ram_free = runtime.ram_available_gb()
    key = a.model or catalog.pick(dev["total_gb"], system_language(), ram_free)
    model = _model_path(key)
    cpu_moe = catalog.cpu_moe_layers(key, dev["total_gb"], ram_free) or 0
    base = [a for a in runtime.server_args(model, dev["id"], 0, 4096, False, cpu_moe=cpu_moe) if True]
    i = base.index("--port"); del base[i:i + 2]
    _say(f"tuning {key} on {dev['name']} (a few minutes; each setting is kept only if it is >= 1.1x faster) ...")
    chosen = tune.run(server, model, dev["name"], base, bool(catalog.MODELS[key]["mtp"]), log=lambda s: _say("  " + s),
                      prefer_energy=getattr(a, "prefer_energy", False), model_file=catalog.MODELS[key]["file"])
    energy = f", {chosen['watts']:.0f} W GPU, {chosen['j_per_token']:.2f} J/token" if chosen.get("j_per_token") else ""
    _say(f"kept: env {chosen['env'] or 'none'}, MTP draft {chosen['mtp'] or 'off'} -> {chosen['tok_s']} tok/s{energy} "
         f"(saved to {tune.CACHE})")


def cmd_route(a) -> None:
    from . import chat, router
    cfg = router.load_config()
    if not a.test:
        print(f"config: {router.CONFIG}  (routing {'ON' if cfg.get('enabled') else 'OFF - everything stays local'})")
        print(f"cloud keys found: {', '.join(router.providers(cfg)) or 'none'}")
        print(router.__doc__.split("Example")[1] if "Example" in router.__doc__ else "")
        return
    url = f"http://127.0.0.1:{a.port}"
    proc = None
    if not chat.server_alive(url):
        proc, url = _start(None, a.port, None)
    try:
        for r in router.compare(a.test, url, cfg):
            if "error" in r:
                print(f"--- {r['target']}: error {r['error']}")
                continue
            cost = f", ${r['cost_usd']:.5f}" if r.get("cost_usd") is not None else (", free (local)" if r["target"] == "local" else "")
            print(f"--- {r['target']}: {r['seconds']} s, {r['tokens']} tokens{cost}\n{r['answer'][:600]}\n")
    finally:
        if proc:
            proc.terminate()


def cmd_serve(a) -> None:
    a.no_browser = True
    cmd_run(a)


ICON = {"fits": "OK  ", "low-bits": "WARN", "offload-moe": "SLOW", "offload-dense": "SLOW", "too-big": "NO  "}


def cmd_doctor(_a) -> None:
    from . import sizing
    from .bench import system_language
    server, devs, dev, ram = _machine()
    lang = system_language()
    gpu = dev["name"] if dev else "no GPU found"
    vram = dev["total_gb"] if dev else 0.0
    bw = sizing.bandwidth(gpu)
    print(f"GPU {gpu}  {vram:.1f} GB" + (f"  ({bw} GB/s)" if bw else "") + f"    RAM {ram:.0f} GB    language: {lang}")
    from .report import platform_label
    print(f"Tested: {platform_label(dev['name'] if dev else None)}")
    print("\nModel sizes for this PC (whole model on the GPU = fast):")
    for r in sizing.tiers(vram, ram, gpu):
        speed = f"~{r['tok_s']} tok/s (est.)" if r["tok_s"] else ""
        what = {"fits": f"{r['quant']} {r['gb']} GB  {speed}",
                "low-bits": f"only at {r['quant']} ({r['gb']} GB) - fits, but quality drops sharply below 3 bits",
                "offload-moe": f"{r['quant']} {r['gb']} GB with experts in RAM - works, ~10-25 tok/s",
                "offload-dense": f"{r['quant']} {r['gb']} GB with layers in RAM - very slow (< 5 tok/s)",
                "too-big": f"needs ~{r['gb']} GB - too big for this PC"}[r["status"]]
        print(f"  [{ICON[r['status']]}] {r['shape']:24} {what}")
    ram_avail = runtime.ram_available_gb()
    key = catalog.pick(vram, lang, ram_avail) if dev else None
    if not key:
        print("\n" + i18n.t("cli_none_fits"))
        return
    m = catalog.MODELS[key]
    cpu_moe = catalog.cpu_moe_layers(key, vram, ram_avail) or 0
    in_ram = cpu_moe * m["moe"]["expert_gb_per_layer"] if cpu_moe else 0.0
    ctx = sizing.context_tokens(vram, {**m, "gb": m["gb"] - in_ram})
    print("\n" + i18n.t("cli_best", key=key) + f"  ({m['note']})")
    stale = catalog.build_note(key, runtime.build_of(server))
    if stale:
        print(f"  note: {stale}")
    if catalog.below_floor(key):
        print(f"  note: {m['bpw']} bits per weight is below the quality floor ({catalog.QUALITY_FLOOR_BPW}) - it fits, but"
              " expect noticeably weaker answers, especially outside English")
    if cpu_moe:
        print(f"  doesn't fit the GPU whole: experts of {cpu_moe} of {m['moe']['layers']} layers ({in_ram:.1f} GB) stay in"
              " system RAM - works, but answers are slower than on a bigger card")
    print("What it can do here:")
    shown = [t for t in sorted(m["scores"]) if t.split("/")[0] in (lang, "en")]
    others = sorted({t.split("/")[0] for t in m["scores"]} - {lang, "en"})
    for test in shown:
        acc = m["scores"][test]
        tl, suite = test.split("/")
        kind = {"global": "translated world-knowledge exam", "math": "grade-school math word problems",
                "translate": "translation to/from English",
                "code": "predicting what Python code returns",
                "codegen": "writing code that passes tests",
                "summarize": "summarizing news articles",
                "vision": "questions about photos",
                "longctx": "finding facts in 8k-64k documents",
                "regional": "real local school/licence exams"}.get(
            suite, "real local school/licence exams")
        mark = "  <- your language" if tl == lang else ""
        unit = "chrF++ (0-100)" if suite in ("translate", "summarize") else "% correct"
        print(f"  {tl.upper():3} {kind:32} {acc:5.1f}{'' if unit[0] == '%' else ' '}{unit}{mark}")
    if others:
        print(f"  also measured in {', '.join(others)} (`localllm list`)")
    print(f"  holds ~{ctx // 1000}k tokens at once (~{ctx // sizing.TOKENS_PER_PAGE} pages of text) next to the model")
    ram_est = _ram_for(m, dev, ctx, cpu_moe, in_ram, ram, "lean")
    ram_free = max(0.0, ram_avail - ram_est["total_gb"])
    print(f"  uses ~{ram_est['total_gb']:.1f} GB of system RAM: ~{ram_est['embed_gb']:.1f} GB embeddings/CPU-mapped"
          f" + ~{ram_est['prompt_cache_gb']:.1f} GB prompt cache + ~{ram_est['checkpoints_gb']:.1f} GB ctx checkpoints"
          f" + ~{ram_est['host_gb']:.1f} GB host (est.)")
    print(f"  leaves ~{ram_free:.0f} GB of RAM free for other apps (est.)")
    from .taskclf import EMBED_MODEL, EMBED_RAM_GB
    print(f"  with --embeddings: + ~{EMBED_RAM_GB:g} GB RAM for {EMBED_MODEL} on the CPU, no VRAM (est.)")
    from .docs import index_size
    files, mb = index_size()
    have = f"{files} file{'s' * (files != 1)} indexed, {mb:.1f} MB" if files else "nothing indexed yet"
    print(f"  chat with your files (/attach): the same model, + ~{EMBED_RAM_GB:g} GB RAM if it isn't running yet, "
          f"+ the index of the files attached ({have}; ~/.localllm/docs)")
    same = bw == sizing.BANDWIDTH["rx 9070 xt"]
    est = m["tok_s_9070xt"] if same else (int(m["tok_s_9070xt"] * bw / 640) if bw else None)
    from . import tune
    tuned = tune.load().get(tune.machine_key(gpu, m["file"], server))
    if tuned:
        energy = f", ~{tuned['j_per_token']:.2f} J/token at ~{tuned['watts']:.0f} W GPU" if tuned.get("j_per_token") else ""
        print(f"  answers at ~{tuned['tok_s']:.0f} tok/s{energy} (measured here by `localllm tune`)")
    else:
        if est and not cpu_moe:
            print(f"  answers at ~{est} tok/s" + ("" if same else " (estimated from memory bandwidth)"))
        print("  speed settings not tuned for this PC yet: `localllm tune` measures them once (a few minutes)")
    max_ctx = catalog.context_for(key, vram, ram_avail, "max")
    max_ram = _ram_for(m, dev, max_ctx, cpu_moe, in_ram, ram, "max")["total_gb"]
    print("\nProfiles (--profile):")
    print(f"  lean (default)  {catalog.MIN_CTX // 1000:>3}k context  ~{ram_est['total_gb']:4.1f} GB RAM  least memory")
    print(f"  max             {round(max_ctx / 1000):>3}k context  ~{max_ram:4.1f} GB RAM  long documents, agent sessions")
    print(f"\nRun it: localllm        (llama.cpp: {server})")
    from .fix import defaults_line
    saved = defaults_line()
    if saved:
        print(saved)
    from . import meter
    used = meter.Meter().month()
    if used["requests"]:
        print(f"Local answers {meter.line(used)}")


def cmd_doctor_entry(a) -> None:
    """`localllm doctor [--fix] [--reset]`."""
    from . import fix
    if getattr(a, "reset", False):
        if fix.DEFAULTS.exists():
            fix.DEFAULTS.unlink()
            print(f"removed {fix.DEFAULTS}: localllm uses its own defaults again")
        else:
            print("no saved defaults to remove")
        return
    cmd_doctor(a)
    if getattr(a, "fix", False):
        print("\nChecking for first-run problems (--fix):")
        _doctor_fix(a)


def _doctor_fix(a) -> list:
    from . import chat, fix, tune
    from .bench import system_language
    server, devs, dev, ram = _machine()
    ram_free = runtime.ram_available_gb()
    key = catalog.pick(dev["total_gb"], system_language(), ram_free) if dev else None
    problems = [fix.check_gpu(devs, fix.vulkan_loader_present())]
    if dev:
        tuned = tune.load().get(tune.machine_key(dev["name"], catalog.MODELS[key]["file"], server)) if key else None
        problems.append(fix.check_small_bar(dev, tune.detect_small_bar(dev["name"]), bool(tuned)))
    port = getattr(a, "port", 8080)
    running = chat._get(f"http://127.0.0.1:{port}/localllm/status", timeout=3) is not None
    if not running:                                    # a running localllm already holds the VRAM it needs
        problems.append(fix.check_vram(dev, key, fix.vram_users()))
    if key:
        m = catalog.MODELS[key]
        cpu_moe = (catalog.cpu_moe_layers(key, dev["total_gb"], ram_free) or 0) if dev else 0
        in_ram = cpu_moe * m["moe"]["expert_gb_per_layer"] if cpu_moe else 0.0
        need = _ram_for(m, dev, catalog.MIN_CTX, cpu_moe, in_ram, ram, "lean")["total_gb"]
        problems.append(fix.check_ram(key, ram_free, need if not running else 0))
    free = fix.port_free(port)
    problems.append(fix.check_port(port, free, None if free else fix.port_owner(port), running))
    if running:
        problems.append(fix.check_garbled(fix.ask_running(port), None))
    problems = [p for p in problems if p]
    print(fix.report(problems))
    for p in problems:
        if not (p.apply or p.run):
            continue
        what = (f"save {', '.join(f'{k}={v}' for k, v in p.apply.items())} as your default"
                if p.apply else f"run `localllm {' '.join(p.run)}` now")
        if not (ASSUME_YES or _ask_yes(f"fix [{p.id}]: {what}?")):
            print(f"   not applied ([{p.id}])")
            continue
        if p.apply:
            print(f"saved to {fix.DEFAULTS}: {fix.save_defaults(p.apply, why=p.id)}  (`localllm doctor --reset` undoes it)")
        elif p.run == ["tune"]:
            cmd_tune(argparse.Namespace(model=None, prefer_energy=False))
    return problems


def _ask_yes(question: str) -> bool:
    """A fix runs only on an explicit yes typed by a person; unlike confirm(), no answer means no. Windows reports the NUL
    device as a terminal (isatty() is True for `< NUL` / `< /dev/null`), so what keeps those from consenting is that
    input() hits EOF there, and EOF or an empty answer is a no."""
    if not sys.stdin.isatty():
        return False
    try:
        return input(f"[localllm] {question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _ram_for(m: dict, dev, ctx: int, cpu_moe: int, in_ram: float, ram: float, profile: str) -> dict:
    """System-RAM estimate of one launch (doctor), experts kept in RAM included."""
    from . import sizing
    launch = runtime.server_args(Path(m["file"]), dev["id"] if dev else None, 8080, ctx, m["mtp"],
                                 ram_total_gb=ram, cpu_moe=cpu_moe, profile=profile)
    est = sizing.ram_estimate_gb(m, launch)
    est["total_gb"] = round(est["total_gb"] + in_ram, 1)
    return est


def cmd_list(_a) -> None:
    print(f"{'model':22} {'weights':>8} {'tok/s*':>7}  scores")
    for k, m in sorted(catalog.MODELS.items(), key=lambda kv: -catalog.score(kv[0])):
        sc = "  ".join(f"{t} {v:.1f}" for t, v in m["scores"].items())
        print(f"{k:22} {m['gb']:6.1f}GB {m['tok_s_9070xt']:7}  {sc}")
    builds = sorted({m.get("build") or "?" for m in catalog.MODELS.values()})
    print("* decode speed on an RX 9070 XT 16 GB.  scores: accuracy % from `localllm eval` (lang/suite)")
    print(f"  measured on llama.cpp {', '.join(builds)} (`localllm doctor` says if yours differs)")


BUG_FORM = "https://github.com/phonology024/make-localllm-easier/issues/new?template=bug.yml"


def cmd_bugreport(a) -> None:
    from . import bugreport
    files = bugreport.collect(lambda: cmd_doctor(a))
    _say("the bug report holds these files (API keys, tokens, your user name and home folder are taken out):")
    print(bugreport.summary(files))
    if a.show:
        for name, text in files.items():
            print(f"\n===== {name} =====\n{text}", end="")
    elif not a.yes:
        _say("see everything first: localllm bugreport --show")
    if not confirm("write the zip?"):
        sys.exit("[localllm] nothing written")
    out = bugreport.write(files)
    _say(f"wrote {out} - attach it to a bug report (nothing was sent): {BUG_FORM}")


def cmd_report(a) -> None:
    from . import report
    rep = report.collect()
    out = report.save(rep)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    url = report.issue_url(rep, out)
    _say(f"saved to {out} - no user names, paths or keys are in it")
    names = [n for n in rep.get("results", {}) if not n.startswith("_")]
    if names:
        _say(f"your eval run names go in as typed: {', '.join(names)} - check none of them names you before posting")
    _say(f"share it (you review everything before submitting): {url}")
    if getattr(a, "share", False):
        from . import share
        card, page = share.write(rep, out.parent)
        _say(f"share card: {card} (post it anywhere; it links to {page})")
        url = card.as_uri()
    if not a.no_browser:
        webbrowser.open(url)


def cmd_savings(a) -> None:
    from . import meter
    m = meter.Meter()
    if a.price:
        m.set_price(a.price[0], a.price[1], a.label or "")
        _say(f"prices saved: ${a.price[0]:g} in / ${a.price[1]:g} out per million tokens")
    print(meter.line(m.month()))
    print(f"(an estimate: tokens this PC answered x the prices you set; data in {m.path})")


def cmd_import(a) -> None:
    from . import importer
    if a.forget:
        n = importer.forget()
        print(f"removed {n} path reference(s); the other apps' files are untouched" if n else
              "no path references to remove")
        return
    found = importer.scan_ollama() + importer.scan_folders()
    if found:
        _say(f"found {len(found)} GGUF file(s) from other apps; checking them against the catalog "
             "(hashing only files the size of a catalog model) ...")
    rows = importer.plan(importer.match(found, say=lambda m: print(m, flush=True)))
    if a.apply:
        importer.apply(rows, say=lambda m: print(m, flush=True))
    print(importer.describe(rows, a.apply))


def cmd_connect(a) -> None:
    from . import connect
    path = Path(a.path) if a.path else None
    if a.undo:
        print(connect.undo(a.tool, path))
        return
    base = a.url.rstrip("/")
    print(connect.connect(a.tool, base, a.model_id or connect.model_id(base), path, a.dry_run))


def cmd_launch(a) -> None:
    from . import chat, launch
    sys.exit(launch.run(a.tool, a.port, a.keep, a.args, alive=chat.server_alive, say=_say,
                        start_server=lambda: _start(a.model, a.port, None, profile="max")))


def cmd_mcp(a) -> None:
    from . import mcp_server
    mcp_server.main(a.model, a.port, a.url)


def cmd_eval(a) -> None:
    from . import bench
    langs = a.langs.split(",") if a.langs else sorted({"en", bench.system_language()})
    _say(f"benchmarking {a.url} in: {', '.join(langs)}  (pick others with --langs ja,de,...)")
    bench.run(a.url, a.name, langs, a.limit, tuple(a.suites.split(",")))


UI_HELP = ("our chat workspace at / (on by default): saved chats (plain files in ~/.localllm/sessions), a model picker "
           "with --models, live VRAM/RAM; on the LAN it asks for the key. --no-ui serves llama-server's own page instead")
PROFILE_HELP = ("lean (default): least RAM and VRAM, 8k context. max: use what this PC has - a context that fills the "
                "GPU and a bigger prompt cache for agents (`localllm doctor` shows both)")
EMBED_HELP = ("also answer /v1/embeddings (OpenAI format) with multilingual-e5-small on the CPU, for Obsidian "
              "vault search and RAG; downloaded once, SHA-256 checked")
VISION_HELP = ("load the model's vision projector so apps can send images (+0.9-1.1 GB of VRAM; off by default so "
               "text-only use doesn't pay for it)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="localllm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--lang", choices=i18n.LANGS, help="language of the chat page and messages (default: the browser's, "
                    "then this PC's; also LOCALLLM_LANG)")
    ap.add_argument("--yes", "-y", action="store_true", help="don't ask before downloading a model (also LOCALLLM_YES=1)")
    ap.add_argument("--model", choices=list(catalog.MODELS), help="override the automatic pick")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, help="context length in tokens (default: 8192 in lean, what fits in max)")
    ap.add_argument("--profile", choices=runtime.PROFILES, default="lean", help=PROFILE_HELP)
    ap.add_argument("--no-browser", action="store_true")
    idle = {"type": float, "metavar": "MIN", "help": "with --models: stop the models after MIN minutes without a "
            "request (default 15, 0 = never); the next message loads them again"}
    ap.add_argument("--idle-unload", **idle)
    ap.add_argument("--models", metavar="auto|A,B", help="smart routing: pick the best of these models per message, "
                    "lazy-loading one at a time (auto = every model that fits this GPU)")
    lan = [(("--host",), {"help": "listen address; 0.0.0.0 (IPv4) or :: (IPv6 and IPv4) = other devices on your "
                                  "network (needs an API key)"}),
           (("--api-key",), {"help": "key other devices must send (default: $LOCALLLM_API_KEY, else one is "
                                     "generated and printed once)"}),
           (("--require-key-local",), {"action": "store_true",
                                       "help": "require the key from this PC too: use it behind a reverse proxy or "
                                               "tunnel (nginx, Caddy, cloudflared, ngrok) on this machine"}),
           (("--qr-key",), {"action": "store_true",
                            "help": "LAN mode: put the key in the printed QR code too (anyone who sees it can use "
                                    "this PC)"})]
    for flags, kw in lan:
        ap.add_argument(*flags, **kw)
    ap.add_argument("--vision", action="store_true", help=VISION_HELP)
    ap.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True, help=UI_HELP)
    ap.add_argument("--embeddings", action="store_true", help=EMBED_HELP)
    ap.set_defaults(fn=cmd_run)
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("doctor", help="what this PC can run; --fix finds and fixes first-run problems")
    d.add_argument("--fix", action="store_true",
                   help="check for the usual first-run failures (no GPU, ReBAR off, VRAM taken by other apps, low RAM, "
                        "port in use, garbled answers), explain each and apply the safe fixes you agree to")
    d.add_argument("--reset", action="store_true", help="remove the defaults saved by --fix")
    d.set_defaults(fn=cmd_doctor_entry)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    rp = sub.add_parser("report", help="your GPU, tuned settings and eval scores in one JSON, ready to share")
    rp.add_argument("--no-browser", action="store_true", help="only print the prefilled issue link")
    rp.add_argument("--share", action="store_true", help="also draw a card of your result (SVG) to post anywhere")
    rp.set_defaults(fn=cmd_report)
    bg = sub.add_parser("bugreport", help="doctor, versions, recent logs and settings in one zip, secrets taken out")
    bg.add_argument("--show", action="store_true", help="print every file before asking")
    bg.set_defaults(fn=cmd_bugreport)
    up = sub.add_parser("updates", help="update notices: on, off, or check now (two small requests a day when on)")
    up.add_argument("action", choices=["on", "off", "check"])
    up.set_defaults(fn=cmd_updates)
    t = sub.add_parser("tune", help="measure the fastest settings for this PC once and remember them")
    t.add_argument("model", nargs="?", choices=list(catalog.MODELS)); t.set_defaults(fn=cmd_tune)
    t.add_argument("--prefer-energy", action="store_true",
                   help="also keep a setting that saves > 15%% GPU energy per token at < 5%% speed loss")
    c = sub.add_parser("chat"); c.add_argument("model", nargs="?", choices=list(catalog.MODELS))
    c.add_argument("--url", help="chat with an already running OpenAI-compatible server instead")
    c.add_argument("--port", type=int, default=8080); c.add_argument("--ctx", type=int)
    c.add_argument("--profile", choices=runtime.PROFILES, default="lean", help=PROFILE_HELP)
    c.add_argument("--models", metavar="auto|A,B"); c.add_argument("--idle-unload", **idle)
    c.add_argument("--vision", action="store_true", help=VISION_HELP)
    c.set_defaults(fn=cmd_chat)
    r = sub.add_parser("route", help="show routing config, or --test a prompt local vs cloud")
    r.add_argument("--test", metavar="PROMPT"); r.add_argument("--port", type=int, default=8080)
    r.set_defaults(fn=cmd_route)
    s = sub.add_parser("serve"); s.add_argument("model", nargs="?", choices=list(catalog.MODELS))
    s.add_argument("--port", type=int, default=8080); s.add_argument("--ctx", type=int)
    s.add_argument("--profile", choices=runtime.PROFILES, default="lean", help=PROFILE_HELP)
    s.add_argument("--models", metavar="auto|A,B"); s.add_argument("--idle-unload", **idle)
    s.add_argument("--vision", action="store_true", help=VISION_HELP)
    s.add_argument("--ui", action=argparse.BooleanOptionalAction, default=True, help=UI_HELP)
    s.add_argument("--embeddings", action="store_true", help=EMBED_HELP)
    for flags, kw in lan:
        s.add_argument(*flags, **kw)
    s.set_defaults(fn=cmd_serve)
    sv = sub.add_parser("savings", help="tokens answered locally this month, and what they would have cost")
    sv.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"),
                    help="$ per million input and output tokens of the cloud model you would otherwise use")
    sv.add_argument("--label", help="name for those prices, e.g. the model")
    sv.set_defaults(fn=cmd_savings)
    im = sub.add_parser("import", help="reuse models Ollama, LM Studio or Jan already downloaded (hard links, no copy)")
    im.add_argument("--apply", action="store_true", help="check each file's SHA-256, then hard-link it (same drive) or "
                    "use it in place (other drive); default: only show what would happen")
    im.add_argument("--forget", action="store_true", help="stop using other apps' files in place (their files stay)")
    im.set_defaults(fn=cmd_import)
    cn = sub.add_parser("connect", help="point a coding agent at the local endpoint (the old config is backed up)")
    cn.add_argument("tool", choices=["hermes", "opencode", "claude-code", "codex", "aider", "cline", "obsidian"])
    cn.add_argument("--undo", action="store_true", help="put the old config back")
    cn.add_argument("--dry-run", action="store_true", help="print the new config, change nothing")
    cn.add_argument("--url", default="http://127.0.0.1:8080", help="the localllm endpoint")
    cn.add_argument("--model-id", help="model name to write (default: what the running server reports)")
    cn.add_argument("--path", help="write this file instead of the tool's usual one (e.g. a project config); for "
                                   "obsidian, the vault folder")
    cn.set_defaults(fn=cmd_connect)
    la = sub.add_parser("launch", help="start localllm (profile max), connect a coding agent, run it; undo on exit")
    la.add_argument("tool", choices=["opencode", "aider", "hermes", "claude-code", "codex"])
    la.add_argument("--keep", action="store_true", help="keep the tool pointed at localllm after it exits")
    la.add_argument("--port", type=int, default=8080)
    la.add_argument("--model", help="catalog model to start (default: the best for this PC)")
    la.set_defaults(fn=cmd_launch, args=[])     # arguments for the tool go after --, see parse_args
    mc = sub.add_parser("mcp", help="MCP server (stdio): Claude, Cursor, Codex... hand private or bulk work to this "
                                    "computer's model; needs `pip install \"make-localllm-easier[mcp]\"`")
    mc.add_argument("--model", choices=list(catalog.MODELS),
                    help="if no localllm is running, start this model (only if it is already downloaded; nothing is "
                         "ever downloaded from here)")
    mc.add_argument("--port", type=int, default=8080)
    mc.add_argument("--url", help="localllm server to use (default http://127.0.0.1:PORT, or $LOCALLLM_URL); a "
                                  "non-local address also needs LOCALLLM_MCP_ALLOW_REMOTE=1")
    mc.set_defaults(fn=cmd_mcp)
    e = sub.add_parser("eval"); e.add_argument("--url", default="http://127.0.0.1:8080")
    e.add_argument("--name", default="model"); e.add_argument("--limit", type=int, default=0)
    e.add_argument("--langs", help="comma-separated ISO codes, default: en + this PC's language")
    e.add_argument("--suites", default="global,regional",
                   help="global,regional (knowledge), math (MGSM), translate (FLORES, chrF++), code (CRUXEval), "
                        "codegen (EvalPlus, needs Docker), vision (MaXM image questions; the server needs a vision "
                        "projector), longctx (needles in 8k-64k documents; start the server with --profile max), "
                        "docqa (does /attach find the passage: retrieval only, CPU, --url unused), "
                        "summarize (LR-Sum news, chrF++ and ROUGE-L)")
    e.set_defaults(fn=cmd_eval)
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """build_parser().parse_args, except that for `launch` everything after `--` goes to the tool untouched."""
    argv = sys.argv[1:] if argv is None else list(argv)
    tool_args = []
    if "launch" in argv and "--" in argv:
        i = argv.index("--")
        argv, tool_args = argv[:i], argv[i + 1:]
    a = build_parser().parse_args(argv)
    if getattr(a, "fn", None) is cmd_launch:
        a.args = tool_args
    return a


def main() -> None:
    a = parse_args()
    from . import fix
    argv = sys.argv[1:]
    if getattr(a, "fn", None) is cmd_launch and "--" in argv:
        argv = argv[:argv.index("--")]            # flags after `--` belong to the launched tool
    given = {f.lstrip("-").split("=")[0] for f in argv if f.startswith("--")}
    fix.apply_defaults(a, given)              # defaults saved by `doctor --fix`; typed flags win
    global ASSUME_YES
    ASSUME_YES = a.yes
    if getattr(a, "lang", None):
        os.environ["LOCALLLM_LANG"] = a.lang          # read by i18n.ui_lang, also in the chat page's server
    if a.fn is cmd_serve:
        a.model = a.model or None
    a.fn(a)


if __name__ == "__main__":
    main()
