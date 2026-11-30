# Roadmap

**North star: the most capability per GB of memory.** Two profiles make the trade-off explicit (#90):
- **`lean`** (the default): the least CPU, system RAM and GPU memory, and the smallest model files that keep measured
  quality - beating other launchers on footprint, not just convenience.
- **`max`** (opt-in): use every GB the PC has for capability - MoE experts in system RAM, bigger context, long agent
  sessions, the 100B+ routes of 0.9.
Where no published work answers a question, we run the experiment ourselves and publish the numbers.

Stretch goal: a 120B-class MoE that runs like our 27B (better measured quality at the same class of speed and
VRAM <= 16 GB, with the RAM it needs stated honestly) - to our knowledge no one ships this yet (#82, #83). Reaching the
27B's *lean* footprint is probably out of reach (about 1.6-1.9 bits per parameter after pruning); we measure to find out.

Every release ships a before/after number measured on real hardware (one headline figure + a bar chart, e.g.
"3x less RAM on the same chat"), so an upgrade is visible at a glance.

Guiding principle (borrowed from how the Elysia web framework cut memory): **don't load, don't copy, don't run what
isn't used** - skip unused model parts, share instead of duplicating caches, and specialise the launch per machine once.

## Priorities (December 2026)
Rule: at most **10 open issues**, each with a clear next step, and at most **3 measurement items in flight** (one test
PC, one maintainer). Research and measurement ideas live in
[Discussions → Ideas](https://github.com/phonology024/make-localllm-easier/discussions/categories/ideas) until someone
takes one on. Nothing here is a promise of dates.

**Now (the open issues)**
1. (#182) README: what hardware it actually needs
2. (#181) Qwen telemetry: what is actually true
3. (#111) `localllm doctor --fix`: each first-run failure reproduced on real hardware
4. (#110) `localllm import`: tested on a real Ollama + LM Studio install
5. (#106) Submit the winget manifest and Homebrew formula
6. (#174) connect: Cline live check, Codex on Windows with its own sandbox
7. (#178) Chat with files: Arabic PDF word order (bidi)
8. (#115) Voice input, and (#180) whisper-cli built in our own release workflow
9. (#184) Keep this list focused

**Parked in Discussions** (each issue was closed as "not planned" with a link to its discussion; content unchanged)
- Measurements on our PC: KV cache incl. TurboQuant (#49, [D211](https://github.com/phonology024/make-localllm-easier/discussions/211)), long-context numbers (#93, [D200](https://github.com/phonology024/make-localllm-easier/discussions/200)), agent workload (#77, [D207](https://github.com/phonology024/make-localllm-easier/discussions/207)),
  `--vision` memory (#64, [D209](https://github.com/phonology024/make-localllm-easier/discussions/209)), summarize scores (#114, [D196](https://github.com/phonology024/make-localllm-easier/discussions/196)), code routing (#65, [D208](https://github.com/phonology024/make-localllm-easier/discussions/208)), draft-model decoding (#50, [D210](https://github.com/phonology024/make-localllm-easier/discussions/210))
- Big models on a small card (0.9): ~120B MoE (#82, [D206](https://github.com/phonology024/make-localllm-easier/discussions/206)), REAP pruning (#83, [D205](https://github.com/phonology024/make-localllm-easier/discussions/205)), SSD expert streaming (#84, [D204](https://github.com/phonology024/make-localllm-easier/discussions/204)),
  test-time compute (#85, [D203](https://github.com/phonology024/make-localllm-easier/discussions/203)), mixture-of-agents (#87, [D202](https://github.com/phonology024/make-localllm-easier/discussions/202))
- Agents: harness (#88, [D201](https://github.com/phonology024/make-localllm-easier/discussions/201)), head-to-head benchmark (#96, [D199](https://github.com/phonology024/make-localllm-easier/discussions/199)), cost saver (#97, [D198](https://github.com/phonology024/make-localllm-easier/discussions/198))
- Compression: 2-bit formats (#25, [D218](https://github.com/phonology024/make-localllm-easier/discussions/218)), LoRA distillation (#26, [D217](https://github.com/phonology024/make-localllm-easier/discussions/217)), vocabulary trimming (#27, [D216](https://github.com/phonology024/make-localllm-easier/discussions/216)), lossless watch-list (#71, [D195](https://github.com/phonology024/make-localllm-easier/discussions/195))
- Speed and switching: faster load (#10, [D220](https://github.com/phonology024/make-localllm-easier/discussions/220)), sub-second switching (#32, [D214](https://github.com/phonology024/make-localllm-easier/discussions/214)), specialist pool (#29, [D215](https://github.com/phonology024/make-localllm-easier/discussions/215))
- Hardware we don't have and community data: NVIDIA graph opt (#19, [D219](https://github.com/phonology024/make-localllm-easier/discussions/219)), Apple Silicon (#41, [D212](https://github.com/phonology024/make-localllm-easier/discussions/212)), test lab (#101, [D197](https://github.com/phonology024/make-localllm-easier/discussions/197)),
  human-written routing set (#40, [D213](https://github.com/phonology024/make-localllm-easier/discussions/213))

**Done and closed:** codegen scores (#62, #170), swap prefetch (#63), dense 70B at 2 bit - negative result (#86),
llmfit/Odysseus comparison and its follow-up list (#164)

## 1.0 - release 1: a promise, trust, reach (milestone "1.0")
1.0 is not "everything done"; it is "this part is stable, safe and provable". Research items stay in 1.x.

**In 1.0**
- Promise: (#98) stability contract and deprecation policy for the CLI, API, report schema, catalog and config
- Trust: (#92) verified downloads, (#79) live footprint/spill status, (#80) docs can't drift from real output, (#95) llama.cpp upgrade process
- Easy: (#46) install without Python, (#90) lean/max profiles (flag + `doctor` shows both)
- Reach: (#75) `localllm connect` (incl. Hermes), (#73, #74) leaderboard data and website, (#81) README GIF
- Honest platform matrix: (#99) tested by maintainers vs community-tested vs untested; Windows + AMD is the tested one today
- Housekeeping: (#100) decide the copyright holder in LICENSE

**Release gate (proposed)**: no known bug that loses data or stops a normal run; 30 days without a breaking change to the
stable surface; `localllm report` results from people outside the project on hardware we don't own (minimum set from the
first month of #94); one before/after headline number (RAM 4x, `tune` 2.5x already measured).

**1.1** agents: (#97) cost saver under Hermes/OpenCode/Aider, (#96) head-to-head benchmark. **1.2** (#82) the 120B-class
measurement and whatever it supports; harness, chat workspace and Obsidian plugin follow the measurements.

## Test lab
Hardware we don't own is the bottleneck for measurements. Cheapest first: a crowdsourced lab via `localllm report`, then a
small cloud-rental matrix for NVIDIA and Apple Silicon (about $200-300, #101). Cloud has little consumer Radeon or Intel,
so those come from community reports. The rented-machine run is one script, `tools/cloud_lab.sh` (install, doctor, tune,
eval, report); its rows are marked `cloud:<provider>` on the leaderboard. Renting is the maintainer's call.

## 0.1 - one command (released)
- `localllm`: detect GPU/RAM, pick the most accurate measured model for your language, download, start a tuned
  llama-server, open the chat page
- `localllm doctor`: which model sizes this GPU suits, speed estimates, how much text the chosen model holds
- `localllm eval`: Global-MMLU-Lite (23 languages) + INCLUDE (44 countries) + ThaiExam, logprob scoring
- Tuned launch: small-BAR fix, MTP drafting for Qwen3.8, single-slot unified KV, `-fit off`

## 0.2 - use less system RAM (released)
Result: 4x less RAM over a 30-turn chat (Qwen3.8 9.30 -> 2.37 GB, gemma-4 9.24 -> 2.21 GB), same speed, ~15% less CPU.
Evidence: llama-server defaults (`--cache-ram 8192` MiB prompt cache, `--ctx-checkpoints 32` per slot) took one Gemma 4
user from 0.7 GB to 18 GB of RAM and out-of-memory in three generations; with 0-1 checkpoints it stayed at 0.4-1.5 GB
(llama.cpp #21690, PR #16391).

- [x] `localllm chat`: terminal chat with streaming, history, /save, /think, Ctrl+C to stop (tested on gemma-4, 85-88 tok/s)
- [x] Measure RAM over a long chat, defaults vs tuned, Qwen3.8 + gemma-4 (#1)
- [x] Low-RAM profile by default for one user: `-np 1`, `--ctx-checkpoints` 0-4 (0-1 for hybrid/Gemma 4),
      `--cache-ram` 0-1024 sized from installed RAM; check the speed cost (#2)
- [x] KV cache `q8_0` by default (half the KV memory, ~0.05% perplexity); `q4_0` K only as an opt-in after measuring
      per language
- [x] Load mode: read weights straight into place (measured: mmap kept the whole file resident, 13.5 vs 6.1 GB even with experts in RAM)
- [x] Two-tier MoE estimate (VRAM + RAM) that warns when RAM is short - llama.cpp `--fit` assumes RAM is unlimited;
      choose `--n-cpu-moe` from free RAM (#4)
- [x] `doctor`: RAM the model will use and what stays free; max context that fits on the GPU (#3)
- [x] Don't load unused parts: skip the vision projector without images, skip the MTP head when not drafting
- [x] Measure and minimise CPU use: idle and busy llama-server CPU, thread count, busy-waiting (#33)
- [x] Detect Windows "shared GPU memory" spill (VRAM silently overflowing into RAM) and say so

## 0.3 - work with the cloud providers' APIs (released)
Result: one endpoint verified with the official OpenAI, Anthropic and Ollama SDKs + Gemini REST (streaming included), routing off by default.
Evidence: llama-server already serves Anthropic `/v1/messages` (tools, vision, thinking) next to OpenAI
`/v1/chat/completions`; Ollama >= 0.14 does too; LiteLLM routes/falls back across providers; RouteLLM's router keeps 95%
of GPT-4 quality while sending only 26% of requests to it.

- [x] One local endpoint: pass OpenAI and Anthropic APIs straight through to llama-server; thin shims for Ollama
      `/api/*` and Gemini `generateContent` (#5)
- [x] Hybrid routing, local first: forward to the user's own cloud key when the prompt is too long, needs a tool/model
      the PC can't run, or the local model is busy; cost and privacy shown before sending; keys in the OS keychain (#6)
- [x] Quality-aware routing: thresholds calibrated from *our measured per-language scores* (e.g. send hard Thai or math
      to the cloud when the local quant is below the quality floor) - nobody routes by language today
- [x] `localllm route --test`: same prompt local vs cloud - answer, latency, cost (#7)

## 0.4 - squeeze the GPU (released)
Result: `localllm tune` took Qwen3.8-27B from 21.7 to 55 tok/s on the same RX 9070 XT (2.5x); gemma-4 runs 124-128 tok/s with the per-model default.
Evidence: ReBAR-off fix 1.7x on RX 9070 XT (ours) and 2.7x on RX 7900 XTX (#27097); MTP +40% on RDNA4 (ours), 1.86x on
RTX 3090, but slower on Apple Metal; CUDA fusion + `GGML_CUDA_GRAPH_OPT=1` +17-42% on RTX 4090/5090; Vulkan vs ROCm
winner on RDNA4 differs between decode and prefill.

- [x] `localllm tune`: measure candidate settings with real llama-server runs, keep only >= 1.1x wins, cache per GPU +
      model + llama.cpp build (#8). Multi-backend sweep waits for a machine with more than one backend
- [x] Detect a small host-visible heap (Resizable BAR off) and set the Vulkan fix automatically, confirmed by A/B
- [ ] `GGML_CUDA_GRAPH_OPT=1` on single-GPU NVIDIA - implemented in `tune`, needs an NVIDIA owner to measure (#19)
- [x] MTP only where it measures faster: A/B draft length 2/3/5 per GPU, keep it on above 1.1x
- [ ] Pick the backend by workload: prefill-heavy (documents/RAG) vs decode-heavy (chat)
- [x] DeltaNet recurrent-state copy overhead: it was the host-visible memory, fixed by the small-BAR fix (state ops 8.2 -> 0.9 ms per token) (#9)
- [ ] Faster load: 16 MiB upload staging buffers (1.2 s faster on a 12 GB model) - patch ready on a fork, to be proposed upstream by the maintainer; `-fit off` already skips the dry-run (#10)
- [x] Before/after speed table per GPU in the release notes (#11)

## 0.5 - compression research (0.5.0 released; research items stay open)
Evidence: across 55 languages, 2-bit hurts non-Latin and low-resource languages most (Bengali -16 COMET vs ~-2 for
Japanese/French); language-specific imatrix helps only at 2-bit (~+3) and not at 4-bit (+-0.2) - matching our Thai null
result at 3.5 bpw. Below ~3 bits the weights are effectively restructured, so calibration alone can't fix it (ParetoQ).

- [x] Quality floor: never recommend below UD-Q2_K_XL-class quants; warn below it
- [x] Rank vendor QAT checkpoints (e.g. Gemma QAT) above post-training quants of the same model
- [x] Per-language metric: KL divergence / top-1 agreement vs a reference model, not English perplexity
      (`tools/kld_per_language.py`; Q3_K_XL vs UD-IQ2_S table in the README)
- [ ] Sensitivity-aware recipes: measure KLD per tensor, emit `--tensor-type` overrides, keep embeddings/output higher
      for non-Latin scripts
- [x] Mixed multilingual chat-format imatrix (EN+TH+HI+AR+code+math) vs EN-only vs single-language, at 2-bit
      (result: helps only when re-quantizing from Q8; built from BF16 it lost to Unsloth's UD-IQ2_S in 3 of 4 languages)
- [ ] Better 2-bit formats on the multilingual set: IQ2_KT / IQ2_KL (ik_llama.cpp) and EXL3 ~2.5 bpw
- [ ] LoRA self-distillation of a 2-bit 27B from its Q8 teacher (no one has measured this per language yet)
- [ ] Vocabulary trimming per language for GGUF (no tool existed): smaller embedding/output and faster output layer,
      most useful on 1-4B models. `tools/trim_vocab.py` done (#27, #36): Thai + English keeps 60-70% of the
      vocabulary with identical tokenization and the same top-1 next token at 100% of positions on Qwen3-0.6B,
      Qwen3.5-2B and Gemma 4 E2B; files 8-22% smaller, decode +8-12% on CPU. Next: GPU speed/VRAM and benchmark
      accuracy on the catalog models, then a `localllm` option
- [ ] KV cache at 2-3 bit with rotation (TurboQuant `turbo2/turbo3`, in llama.cpp forks, ~4x smaller KV reported): KLD per
      language + long agent-style context vs `q8_0`, ship as opt-in only if the quality floor holds (#49)
- [ ] Distillation recovery for 2-3 bit quants (QAD with an Q8/BF16 teacher, mixed multilingual set), small model first;
      ParetoQ says below 3 bit the weights change, so this is where calibration stops helping (#26)
- [ ] Watch-list, blocked on llama.cpp support: QTIP / lattice vector quantization at 2 bit, lossless BF16 weight
      compression (DFloat11/ZipNN/MPEG NNC, mostly a download-size win) (#71); QTIP is tracked in #25
- [ ] Publish every measured quant with its per-language scores on Hugging Face

## 0.6 - smart router: the right local model for each message (Laya-style)
Idea from the maintainer's Laya router (Local Router Chat): a small, fast classifier reads each message and sends it to
the model that is best *for that request* - fast MoE for everyday chat, the stronger dense model for Chinese/Japanese or
hard reasoning, the user's cloud key only when nothing local is good enough. Unlike generic routers, ours decides from
**measured per-language/per-task scores** in the catalog. Prior evidence: a few-shot LLM router picked correctly on 47/48
Thai/Thai-English requests vs 20/48 for rules, but took ~2.3 s per message; RouteLLM keeps 95% of GPT-4 quality with 26%
strong-model calls.

- [x] Router latency budget < 50 ms: script + keyword language/task detection, microseconds, never the 27B model
      (an embedding router stays an option if rules prove too coarse)
- [ ] Two models resident at once (depends on 0.5 compression: e.g. a fast and a strong model that both fit in 16 GB),
      so routing never waits for a 5-6 s model swap; fall back to "stay on the current model" when a swap would be needed
- [ ] **Sub-second model switching** (research, our own experiments where nothing is published): the measured 2.7 s for a
      12 GB model is only ~4.5 GB/s, far below PCIe 5.0 x16 and page-cache read speed, so the loader is the bottleneck.
      Try in order: (1) specialists as LoRA adapters on one shared base, hot-swapped per request (milliseconds; extract
      LoRAs from same-base fine-tunes via SVD when none exist); (2) keep weights pinned in RAM in GPU-ready form and
      upload in large multi-threaded transfers (target < 1 s for 12 GB); (3) swap models inside one long-lived
      llama-server instead of restarting the process; (4) smaller files from 0.5. Measure each, upstream what works.
- [x] Lazy-load mode (like the maintainer's Creative Core) for PCs that can't hold two models: load a specialist on
      demand, unload when idle. Switch per *task phase*, not per message (hysteresis), keep recently used weights in the
      OS page cache when RAM allows (swap ~2.7 s upload vs ~4.3-6 s cold on a 12 GB model, measured), prefetch the
      likely next model into RAM while the current one answers, tell the user "switching to the code model (~4 s)" with a
      stay-here option. `localllm` picks resident-pair vs lazy-load from the PC's VRAM/RAM. Look at llama-swap first.
- [x] Routing table generated from catalog scores per language/task + measured tok/s, overridable per app (`--models`)
- [x] Lazy-load vs resident pair chosen from VRAM (`--models auto`); measured swap 8.6 s alternating (page cache can't
      hold both on 32 GB RAM), 4.1 s warm with 16 MiB upload buffers; WDDM VRAM oversubscription made both models 4-5x
      slower (rejected)
- [ ] Benchmark: answer quality and end-to-end latency vs a single model, on the multilingual suite + a routing test set
      (Thai/Thai-English set from the Laya research, extended to other languages); ship only if both improve.
      Status: on 16 GB only zh/es gain >= 3 pts and each swap costs 4-9 s, so routing stays opt-in, not the default
- [ ] Specialist pool for local-first routing: slots for code, math/reasoning, vision, embeddings (RAG + the router
      itself), speech-to-text (babelscribe), translation. A specialist joins the catalog only if it beats the generalist on
      its task by more than the benchmark margin (~5 points), fits next to the main model (or swaps fast), and isn't poor
      in the user's language (otherwise the generalist talks to the user and hands only the task to the specialist)
- [ ] `localllm eval` task suites beyond multiple choice: code (HumanEval+/LiveCodeBench-style), math (GSM8K/MATH-500),
      vision QA, translation - needed to measure specialists honestly. Done: math (MGSM, 11 languages, `--suites math`),
      vision (MaXM, 7 languages incl. Thai, `--suites vision`, with `--vision` image input in all four APIs),
      translation (FLORES-101, 101 languages, chrF++ identical to sacreBLEU, `--suites translate`)
- [x] Show which model answered and why (`X-Localllm-Model`, shown in `localllm chat`); override with `--model`

## 0.7 - a local chat workspace and agent hookup (idea from OpenCode's `opencode serve`)
Idea: OpenCode's `serve` opens a session-based web UI (session list, model picker, settings, server password) on top of
whatever models it is given. Ours should be that, but fully local: your GPU, your files, nothing leaves the PC. Plain
llama-server's chat page has none of the session, model-switching or LAN-login pieces, and coding agents (OpenCode,
Claude Code, Codex, Aider, Cline) are the heaviest users of a local endpoint, so they are also the best RAM/context test.

- [x] (#76) `localllm serve --ui`: browser chat workspace on the same port as the API - saved sessions (stored locally, plain
      files), a model picker fed by the catalog and the router (`X-Localllm-Model` shown per answer), per-model speed and
      RAM readout from `doctor`, no cloud assets or telemetry
- [x] LAN login for the UI: one-time password printed in the terminal (like `opencode serve`), reuse the existing LAN-mode
      API key, still refuses to listen on the network without it
- [x] (#75) `localllm connect <tool>` (opencode, claude-code, codex, aider, cline, hermes): write the tool's config to point at the
      local endpoint with the chosen model, back up the old config, `--undo` to restore; recipes in `docs/apis.md`
- [ ] (#77) Measure agent workloads, not just chat: RAM and tok/s over a 30-turn tool-calling session with a 20k+ token
      context, defaults vs our tuned profile (same method as the 0.2 chat test)
- [x] README: the RAM-over-30-turns bar chart at the top (`docs/img/ram-30-turns.png`)
- [ ] (#81) README: a short terminal GIF at the top (`tools/record_demo.py` records it from a real run; needs the model downloaded once)

## 0.8 - reach and trust: be the local-LLM chooser that tells the truth
Positioning: Ollama, LM Studio and plain llama.cpp users complain about silent defaults - small context, many slots eating
RAM, a model spilling out of VRAM and getting slow with no message. Our edge is not the launcher code (easy to copy) but
the **measured data**: per language, per GPU, with footprint numbers. Niche we already own: AMD/Intel via Vulkan on
Windows, and Thai/SEA languages. The bottleneck today is reach (3 stars), not features.

- [x] (#73) Leaderboard data: turn `localllm report` JSONs (already exist) into one validated public dataset
- [x] (#74) Website on GitHub Pages (<https://phonology024.github.io/make-localllm-easier/>, built from `site/` by `.github/workflows/pages.yml`): per-language / per-GPU leaderboard + landing pages for the README FAQ questions,
      `sitemap.xml`, Search Console (same recipe as babelscribe)
- [x] (#79) Live footprint/spill status: `/status` in chat (UI part waits for #76)
- [x] (#80) CI check so README samples and headline numbers can't drift from real output (the doctor sample was stale)
- [ ] (#29) Local voice -> text -> LLM pipeline with babelscribe, Thai first (speech slot of the specialist pool): one VRAM budget for both
- [x] (#90) Two profiles: `lean` (default) and `max` (`--profile`, both shown by `doctor`)
- [x] (#91) Measurement runner: a queue of benchmark jobs that runs overnight (`tools/runner.py`; first batch #49 to run)
- [x] (#92) Verify downloads: checksum llama.cpp builds and model files
- [ ] (#93) Long-context quality suite per language (needle / RULER-style): `--suites longctx` done (en, th, hi, ar, zh, ja, es;
      8k/32k/64k, one and three needles); catalog numbers wait for the run in `tools/runner_longctx.json`
- [x] (#94) Success metrics for this section: stars, PyPI downloads, reports received
- [x] (#95) llama.cpp upgrade process: `tools/smoke_build.py` before bumping, `doctor` flags scores from another build ([docs/upgrading-llama-cpp.md](docs/upgrading-llama-cpp.md)); re-run of the 10-07 knowledge scores queued in `tools/runner_rebaseline.json`
- [x] (#46) One-click install for people without Python: executables + AppImage built on every tag, winget manifest and Homebrew formula generated ([packaging/README.md](packaging/README.md)); submitting to winget-pkgs and the tap is the maintainer's step
- Not doing: a full desktop GUI against LM Studio; widening the core focus (AMD/Intel Vulkan on Windows, Thai/SEA) - other hardware comes from community reports via #73; chasing 2-bit/QTIP/NNC formats before the measurements (#49, #26, #25, #71) say
  they help; widening to every backend and language - the niche is the point

## 0.9 - big models on a small card (research)
Goal: the quality of a 70B-300B model on 16 GB of VRAM (our PC: 16 GB + 32 GB RAM), or small models that together get
there. Honest starting point: weights cost bytes, so quantization alone cannot do it without losing quality (a dense 70B
is ~14 GB only at 1.58 bit). The levers, with sources and arithmetic, are in [docs/research-big-models.md](docs/research-big-models.md):
MoE expert offload, expert pruning + quantization, SSD expert streaming, test-time compute, and a harness. KV-cache
compression (#49) stacks with all of them because long context is where the KV cache runs out of memory.

- [ ] (#82) Measure a ~120B MoE with `--n-cpu-moe` and the expert cache on 16 GB VRAM + 32 GB RAM: the real floor
- [ ] (#83) REAP expert pruning + 3-4 bit so a 100-235B MoE fits 48 GB, scored per language (pruning can drop a language)
- [ ] (#84) SSD expert streaming with predictive prefetch for 235B-300B-class MoE (least mature, only route to 300B here)
- [ ] (#85) Small model + best-of-N / vote / verifier on checkable tasks vs the big model, accuracy against wall time
- [ ] (#86) Reality check: dense 70B at 1.58-2 bit, per language (expected negative, publish it)
- [ ] (#87) Mixture-of-agents / debate with small models (a 2026 study found no win at equal compute; measure, expect null)
- [ ] (#97) **Cost saver for agents**: local-first routing under Hermes/OpenCode/Aider with a savings meter, own API key only; done so far: savings meter (`localllm savings`, `/status`, `--ui`, `doctor`) with prompt-cache reuse and the Hermes recipe (Anthropic's stance on subscription logins in third-party tools kept changing in 2026 - billed as extra usage, unclear terms, account risk - so users have a reason to want a cheaper, safer route) - the faster route to reach
- [ ] (#96) **Goal: beat Hermes Agent on local models** - public head-to-head (Hermes vs OpenCode vs Aider vs ours, same model, pass/fail fixed in advance); we win on performance per GB, not breadth
- [ ] (#88) Harness: measure Hermes Agent / OpenCode / Aider on our local models, and an Anthropic-style planner/generator/evaluator loop with ablations (which part pays off on a small model); own loop only for what they lack
- [ ] (#89) Obsidian (confirmed plan): `localllm connect obsidian` first (existing plugins) - done for Copilot for Obsidian; own plugin only if needed
- Optional add-ons never change the base install; what each costs you is in [docs/addons.md](docs/addons.md)

## Later
- Shared prefix cache (block/radix, like vLLM/SGLang) instead of per-slot prompt copies - needs llama.cpp work
- More measured GPUs: `localllm eval` results from contributors feed the catalog
- Writing-quality evaluation (not just multiple choice)

Research behind this roadmap, with sources and numbers (Thai): [docs/research-th.md](docs/research-th.md).
