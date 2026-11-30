"""Models we have measured end to end. `scores` = accuracy (%) from `localllm eval` keyed "lang/suite" (see bench.py).
gb = weights in GiB; kv_kb_per_token = KV cache per token at q8 (from the GGUF attention layout).
Speeds: llama-server decode tok/s on an RX 9070 XT 16 GB (Windows, Vulkan) with the tuned launch in runtime.py.
mmproj = the vision projector in the same repo (loaded only with --vision), mmproj_gb its size.
rev pins the repo commit the files are downloaded from; sha256 / mmproj_sha256 are checked after every download.
build = the llama.cpp build the scores and speeds hold for (#95). The first knowledge scores (global/regional,
2026-10-07) ran on an earlier, unrecorded build; re-run on b11476 (tools/runner_rebaseline.json, 2026-10-14) every one
of the 36 came out within 1.6 points (the 95% margin is 3.7-5.6), so the published numbers stand.
Add a model only after measuring it with `localllm eval`."""

MODELS = {
    "qwen3.8-27b-q3": {
        "repo": "unsloth/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-UD-Q3_K_XL.gguf", "gb": 12.2,
        "rev": "4ca720788d1e01f1bff70c033e0d0028fd02e502", "sha256": "8c2a45ff85e7674ca185ec8eb6cdeab0e617ed9d8018caed0b64380eb2a67a5e", "bpw": 3.8, "qat": False, "build": "b11476",
        "kv_kb_per_token": 34.8, "fixed_cache_gb": 0.15, "checkpoint_gb": 0.15, "max_ctx": 262144, "tok_s_9070xt": 50, "mtp": True, "vk_fix": True,
        "mmproj": "mmproj-F16.gguf", "mmproj_gb": 0.86,
        "mmproj_sha256": "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e",
        "cpu_mapped_gb": 0.51,  # measured: ~521 MiB of the 12.2 GiB model stays CPU-mapped (large 248k vocab)
        "scores": {"en/global": 81.5, "zh/global": 76.2, "zh/regional": 74.7, "es/global": 80.2, "es/regional": 76.8, "hi/global": 69.0, "hi/regional": 74.3, "ar/global": 70.8, "ar/regional": 71.2, "ja/global": 73.5, "ja/regional": 87.6, "th/regional": 67.1,
                   "en/math": 94.4, "th/math": 87.2, "zh/math": 84.4,
                   "th/translate": 54.1, "zh/translate": 49.1, "ja/translate": 46.4, "hi/translate": 58.1, "ar/translate": 59.0},
        "note": "dense 27B; built-in MTP head drafts 2 tokens",
    },
    "gemma4-26b-a4b-qat": {
        "repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "file": "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gb": 13.3,
        "rev": "7b92b5b28818151e8669af2e45e88d6086f490dd", "sha256": "a7c5bc715f5ff8e99a3e8901ce7d2b42b402c669bf24f7c5250747633d0f5891", "bpw": 4.2, "qat": True, "build": "b11476",
        "kv_kb_per_token": 10.9, "fixed_cache_gb": 0.11, "checkpoint_gb": 0.11, "max_ctx": 262144, "tok_s_9070xt": 90, "mtp": False, "vk_fix": False,
        "mmproj": "mmproj-F16.gguf", "mmproj_gb": 1.11,
        "mmproj_sha256": "d00f211a7d4f7fb19bd9b75d8e9342eccffb5920b08fd9562167560fdfcc5dd1",
        "moe": {"layers": 30, "expert_gb_per_layer": 0.4},  # from the GGUF: 11.96 GiB of experts over 30 layers
        "tok_s_offload": {8: 45, 13: 36, 18: 31},          # measured: layers' experts in RAM -> decode tok/s
        "scores": {"en/global": 82.2, "zh/global": 73.5, "zh/regional": 66.5, "es/global": 74.5, "es/regional": 75.2, "hi/global": 69.5, "hi/regional": 71.0, "ar/global": 71.5, "ar/regional": 73.6, "ja/global": 74.5, "ja/regional": 81.9, "th/regional": 65.7,
                   "en/math": 96.8, "th/math": 89.6, "zh/math": 88.8,
                   "th/translate": 55.6, "zh/translate": 47.7, "ja/translate": 48.0, "hi/translate": 62.8, "ar/translate": 61.9},
        "note": "MoE with ~4B active params: fastest",
    },
    "qwen3.8-27b-iq2": {
        "repo": "unsloth/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-UD-IQ2_S.gguf", "gb": 7.8,
        "rev": "4ca720788d1e01f1bff70c033e0d0028fd02e502", "sha256": "7897d2c5a5cee46aef50895141b2c8a0803c1185f3d03c4fda4cd137a7ad77fe", "bpw": 2.5, "qat": False, "build": "b11476",
        "kv_kb_per_token": 34.8, "fixed_cache_gb": 0.15, "checkpoint_gb": 0.15, "max_ctx": 262144, "tok_s_9070xt": 40, "mtp": False, "vk_fix": True,
        "mmproj": "mmproj-F16.gguf", "mmproj_gb": 0.86,
        "mmproj_sha256": "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e",
        "scores": {"en/global": 74.2, "zh/global": 67.8, "zh/regional": 67.8, "es/global": 70.8, "es/regional": 69.2, "hi/global": 56.2, "hi/regional": 55.5, "ar/global": 60.8, "ar/regional": 57.2, "ja/global": 65.8, "ja/regional": 77.9, "th/regional": 54.2},
        "note": "for 10-12 GB cards only: 2-bit costs 8-13 points, most in Hindi, Arabic, Thai",
    },
    "qwen3.5-9b-q4": {  # #38 measurements, tools/runner_lab_small.json
        "repo": 'unsloth/Qwen3.5-9B-GGUF',
        "file": 'Qwen3.5-9B-UD-Q4_K_XL.gguf',
        "gb": 5.6,
        "rev": '3885219b6810b007914f3a7950a8d1b469d598a5',
        "sha256": '6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293',
        "bpw": 5.3,
        "qat": False,
        "build": 'b11476',
        "kv_kb_per_token": 17.0,
        "fixed_cache_gb": 0.1,
        "checkpoint_gb": 0.1,
        "max_ctx": 262144,
        "tok_s_9070xt": 42,
        "mtp": False,
        "vk_fix": True,
        "mmproj": 'mmproj-F16.gguf',
        "mmproj_gb": 0.86,
        "mmproj_sha256": 'f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f',
        "scores": {'ar/global': 65.8, 'ar/regional': 66.4, 'ar/translate': 57.5, 'en/global': 80.5, 'en/math': 93.6, 'es/global': 76.0, 'es/math': 90.0, 'es/regional': 73.2, 'es/translate': 56.5, 'hi/global': 61.0, 'hi/regional': 70.2, 'hi/translate': 56.9, 'ja/global': 68.0, 'ja/math': 81.6, 'ja/regional': 82.3, 'ja/translate': 44.8, 'th/math': 83.2, 'th/regional': 61.1, 'th/translate': 52.1, 'zh/global': 74.5, 'zh/math': 84.4, 'zh/regional': 73.5, 'zh/translate': 46.6},
        "note": 'dense 9B (hybrid attention, like Qwen3.8): for 8-12 GB cards',
    },
    "gemma4-e4b-q4": {  # #38 measurements, tools/runner_lab_small.json
        "repo": 'unsloth/gemma-4-E4B-it-GGUF',
        "file": 'gemma-4-E4B-it-UD-Q4_K_XL.gguf',
        "gb": 4.8,
        "rev": 'bfc15c382204943c3a8fff0c750b94ae2364d7a3',
        "sha256": '3cf61de12daa015ee0f7b68e7b7c541405bf220e1e942bad8b47cab827d7df80',
        "bpw": 5.5,
        "qat": False,
        "build": 'b11476',
        "kv_kb_per_token": 14.9,
        "fixed_cache_gb": 0.02,
        "checkpoint_gb": 0.02,
        "max_ctx": 131072,
        "tok_s_9070xt": 105,
        "mtp": False,
        "vk_fix": False,
        "cpu_mapped_gb": 2.5,
        "mmproj": 'mmproj-F16.gguf',
        "mmproj_gb": 0.92,
        "mmproj_sha256": 'ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51',
        "scores": {'ar/global': 62.5, 'ar/regional': 66.0, 'ar/translate': 60.8, 'en/global': 71.5, 'en/math': 92.4, 'es/global': 66.2, 'es/math': 88.8, 'es/regional': 70.8, 'es/translate': 55.6, 'hi/global': 57.8, 'hi/regional': 71.0, 'hi/translate': 60.9, 'ja/global': 60.8, 'ja/math': 76.4, 'ja/regional': 69.5, 'ja/translate': 46.7, 'th/math': 87.6, 'th/regional': 52.9, 'th/translate': 54.8, 'zh/global': 63.5, 'zh/math': 83.6, 'zh/regional': 53.9, 'zh/translate': 45.8},
        "note": '~4B effective; per-layer embeddings (~2.5 GB) stay in system RAM by design: for 6 GB cards',
    },
    "qwen3.5-4b-q4": {  # #38 measurements, tools/runner_lab_small.json
        "repo": 'unsloth/Qwen3.5-4B-GGUF',
        "file": 'Qwen3.5-4B-UD-Q4_K_XL.gguf',
        "gb": 2.7,
        "rev": 'e87f176479d0855a907a41277aca2f8ee7a09523',
        "sha256": 'b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7',
        "bpw": 5.8,
        "qat": False,
        "build": 'b11476',
        "kv_kb_per_token": 17.0,
        "fixed_cache_gb": 0.06,
        "checkpoint_gb": 0.06,
        "max_ctx": 262144,
        "tok_s_9070xt": 78,
        "mtp": False,
        "vk_fix": True,
        "starter": True,
        "mmproj": 'mmproj-F16.gguf',
        "mmproj_gb": 0.63,
        "mmproj_sha256": 'cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864',
        "scores": {'ar/global': 63.0, 'ar/regional': 61.6, 'ar/translate': 55.4, 'en/global': 75.5, 'en/math': 91.6, 'es/global': 70.5, 'es/math': 88.8, 'es/regional': 70.0, 'es/translate': 55.1, 'hi/global': 54.2, 'hi/regional': 61.2, 'hi/translate': 53.4, 'ja/global': 65.5, 'ja/math': 76.8, 'ja/regional': 70.7, 'ja/translate': 43.7, 'th/math': 81.2, 'th/regional': 51.2, 'th/translate': 51.1, 'zh/global': 69.0, 'zh/math': 84.4, 'zh/regional': 69.0, 'zh/translate': 45.4},
        "note": 'dense 4B: the first-run starter (chat in about a minute) and for 4-6 GB cards',
    },
}


def starter(vram_gb: float, ram_free_gb: float = 0.0) -> str | None:
    """The first-run model (#116): the smallest catalog model marked "starter" that runs whole on this GPU, so chat
    works about a minute after the start while the best model downloads. None when no starter fits."""
    ok = [k for k, m in MODELS.items() if m.get("starter") and cpu_moe_layers(k, vram_gb, ram_free_gb) == 0]
    return min(ok, key=lambda k: MODELS[k]["gb"]) if ok else None


def build_note(key: str, running: str | None) -> str | None:
    """A warning when this PC runs a different llama.cpp build than the model's numbers were measured on, else None."""
    from .runtime import build_number
    have, ran = build_number(running), build_number(MODELS[key].get("build"))
    if have is None or ran is None or have == ran:
        return None
    return (f"its scores and speeds were measured on llama.cpp {MODELS[key]['build']}; this PC runs {running} "
            f"({'newer' if have > ran else 'older'}) - they may differ a little")


TASK_SUITES = {"general": ("global", "regional"), "math": ("math",), "translate": ("translate",), "code": ("code",),
               "summarize": ("summarize",)}


def score(key: str, lang: str | None = None, task: str = "general") -> float:
    """Mean accuracy over the user's language tests for this task if we have them, else over every language."""
    suites = TASK_SUITES.get(task, TASK_SUITES["general"])
    s = {k: v for k, v in MODELS[key]["scores"].items() if k.split("/")[1] in suites}
    if not s and task != "general":
        return score(key, lang)
    mine = [v for k, v in s.items() if lang and k.startswith(lang + "/")]
    pool = mine or list(s.values())
    return sum(pool) / len(pool) if pool else 0.0


MIN_CTX = 8192   # a model only "fits" if it also leaves room for an 8k-token conversation


def fits(key: str, vram_gb: float) -> bool:
    from .sizing import context_tokens
    return context_tokens(vram_gb, MODELS[key]) >= MIN_CTX


def min_vram_gb() -> float:
    """The smallest card any catalog model runs on whole, with an 8k context (est., same arithmetic as fits())."""
    import math
    from .sizing import DESKTOP_GB, OVERHEAD_GB
    need = min(DESKTOP_GB + OVERHEAD_GB + m["gb"] + m.get("fixed_cache_gb", 0) + MIN_CTX * m["kv_kb_per_token"] / 2**20
               for m in MODELS.values())
    return math.ceil(need * 10) / 10


def cpu_moe_layers(key: str, vram_gb: float, ram_free_gb: float) -> int | None:
    """MoE models that don't fit the card whole: how many layers' experts to keep in RAM (llama.cpp --n-cpu-moe)
    so the rest plus an 8k context fit on the GPU. 0 = fits whole; None = not possible on this PC."""
    from .sizing import context_tokens
    m = MODELS[key]
    if fits(key, vram_gb):
        return 0
    if "moe" not in m:
        return None
    per = m["moe"]["expert_gb_per_layer"]
    for n in range(1, m["moe"]["layers"] + 1):
        if n * per > 0.7 * ram_free_gb:
            return None
        if context_tokens(vram_gb, {**m, "gb": m["gb"] - n * per}) >= MIN_CTX:
            return n
    return None


MAX_PROFILE_CTX = 131072   # the `max` profile's context: what fits next to the model, up to this


def context_for(key: str, vram_gb: float, ram_free_gb: float, profile: str = "lean") -> int:
    """Context the launch asks for: 8k in `lean`; in `max` whatever fits the GPU next to the weights left on it (the
    experts kept in RAM free VRAM for it), in steps of 1024, up to MAX_PROFILE_CTX and the model's own limit."""
    if profile != "max":
        return MIN_CTX
    from .sizing import context_tokens
    m = MODELS[key]
    in_ram = (cpu_moe_layers(key, vram_gb, ram_free_gb) or 0) * m.get("moe", {}).get("expert_gb_per_layer", 0)
    fit = context_tokens(vram_gb, {**m, "gb": m["gb"] - in_ram}) // 1024 * 1024
    return max(MIN_CTX, min(fit, MAX_PROFILE_CTX))


QUALITY_FLOOR_BPW = 2.7   # below ~UD-Q2_K_XL-class quants accuracy falls off a cliff (non-English most: -13 pts at 2.5 bpw)


def below_floor(key: str) -> bool:
    """Post-training quants below the floor; vendor QAT checkpoints are trained for their bit-width and exempt."""
    m = MODELS[key]
    return m.get("bpw", 99) < QUALITY_FLOOR_BPW and not m.get("qat")


TIE_POINTS = 2.0   # accuracy gaps this small are inside the benchmark's margin: prefer the faster model


OFFLOAD_SPEED = 0.5   # placeholder share of full-GPU speed with experts in RAM; replaced by measurements per model


def speed(key: str, vram_gb: float, ram_free_gb: float = 0.0) -> float:
    """Expected decode tok/s on this card: measured speed, scaled down when experts have to stay in RAM."""
    m = MODELS[key]
    n = cpu_moe_layers(key, vram_gb, ram_free_gb) or 0
    if not n:
        return m["tok_s_9070xt"]
    measured = m.get("tok_s_offload", {})          # {layers in RAM: tok/s} measured on the reference card
    if measured:
        nearest = min(measured, key=lambda k: abs(int(k) - n))
        return measured[nearest]
    return m["tok_s_9070xt"] * OFFLOAD_SPEED


def auto_pool(vram_gb: float, ram_free_gb: float, profile: str = "lean") -> list[str]:
    """The models `--models auto` routes between (#112), above the quality floor either way.
    lean: only models that fit the GPU whole - every swap stays fast and RAM stays small.
    max:  also MoE models that run with some experts in system RAM: one model is loaded at a time, so each one gets the
          whole GPU and the free RAM, and the router can reach the bigger models when they score better."""
    def ok(k: str) -> bool:
        n = cpu_moe_layers(k, vram_gb, ram_free_gb)
        return n is not None and (n == 0 or profile == "max") and not below_floor(k)
    return [k for k in MODELS if ok(k)]


def pick(vram_gb: float, lang: str | None = None, ram_free_gb: float = 0.0, candidates=None,
         task: str = "general") -> str | None:
    """Most accurate model (for `lang` when measured) that runs on this PC - whole on the GPU, or a MoE with some
    experts in RAM - with an 8k context; near-ties go to the faster one."""
    ok = [k for k in (candidates or MODELS) if cpu_moe_layers(k, vram_gb, ram_free_gb) is not None]
    if not ok:
        return None
    best = max(score(k, lang, task) for k in ok)
    near = [k for k in ok if score(k, lang, task) >= best - TIE_POINTS]
    # on a tie, a vendor QAT checkpoint beats a post-training quant of similar accuracy, then the faster one wins
    return max(near, key=lambda k: (bool(MODELS[k].get("qat")), speed(k, vram_gb, ram_free_gb)))
