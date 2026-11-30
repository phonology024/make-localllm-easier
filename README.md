# make-localllm-easier — run the best local LLM your GPU can handle, in one command
<!-- mcp-name: io.github.phonology024/make-localllm-easier -->

[![PyPI](https://img.shields.io/pypi/v/make-localllm-easier)](https://pypi.org/project/make-localllm-easier/)
[![tests](https://github.com/phonology024/make-localllm-easier/actions/workflows/tests.yml/badge.svg)](https://github.com/phonology024/make-localllm-easier/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Read this in: English | [தமிழ்](docs/README.ta.md)

**`localllm` checks your GPU, picks the most accurate AI model that fits it *in your language*, downloads it and starts
a private chat. Offline and free.**

![localllm doctor, then a streamed answer at 122 tok/s, recorded on an RX 9070 XT](docs/img/demo.gif)

<sub>Recorded from a real run with `tools/record_demo.py`: the text is the commands' own output and the answer streams at the speed llama-server produced it.</sub>

## Install

```
pip install make-localllm-easier
localllm
```

That's it: the first run shows what your PC can run and asks before it downloads the model. No Python? Download the
single `localllm` file for Windows, macOS or Linux (or the AppImage) from the [latest release](https://github.com/phonology024/make-localllm-easier/releases/latest) and run it
from a terminal; `SHA256SUMS` there lets you check it. winget and Homebrew follow
([packaging/README.md](packaging/README.md)).

Or ask your coding agent (Claude Code, Cursor, Codex): paste
`Install localllm: https://raw.githubusercontent.com/phonology024/make-localllm-easier/main/docs/install-for-agents.md`.
It checks your PC first without changing anything, and asks before each install or download
([what it may and may not do](docs/install-for-agents.md)).

## Will it run on my PC?

You need a GPU with **6 GB of VRAM** or more (the smallest model needs ~4.6 GB, *est.*) and **16 GB of RAM** (8 GB is
untested). 32 GB of RAM is our test PC, not a requirement: while you chat, localllm uses about
[2.2-2.4 GB of RAM](#less-ram-same-speed).

| GPU memory | RAM | what `localllm` starts (English) | speed on our RX 9070 XT |
|---|---|---|---|
| 16 GB | 16 GB | gemma-4-26B-A4B, all on the GPU | [90 tok/s](localllm/catalog.py) |
| 12 GB | 16 GB | gemma-4-26B-A4B, some experts in RAM | [45 tok/s](docs/how-it-works.md#less-ram-than-running-llamacpp-yourself-02) |
| 8 GB | 32 GB | gemma-4-26B-A4B, more experts in RAM | [31 tok/s](docs/how-it-works.md#less-ram-than-running-llamacpp-yourself-02) |
| 8 GB | 16 GB | Qwen3.5-9B | [42 tok/s](docs/benchmarks.md#smaller-cards-and-cpu-only-pcs-38) |
| 6 GB | 16 GB | Qwen3.5-4B | [78 tok/s](docs/benchmarks.md#smaller-cards-and-cpu-only-pcs-38) |
| none | 16 GB | nothing by itself; `localllm doctor --fix` can set Qwen3.5-4B on the CPU | [12.8 tok/s](docs/benchmarks.md#smaller-cards-and-cpu-only-pcs-38) (20-thread CPU) |

The speeds were measured on our 16 GB card with the experts in RAM the smaller cards need. Most 6-12 GB cards have
less memory bandwidth, so expect them to be slower (*est.*: in proportion to bandwidth). The RAM column assumes about
half of it is free. Your language can change the pick: on 16 GB, Chinese, Japanese and Spanish get Qwen3.8-27B; on
8-12 GB, Chinese gets Qwen3.5-9B; on 8 GB with 16 GB RAM, Hindi and Arabic get gemma-4-E4B. `localllm doctor` reads
your card, your free RAM and your language and shows what you get.

## The commands you'll use

```
localllm            # pick, download and start the best model, open the chat page
localllm chat       # chat in the terminal, any language
localllm doctor     # what this GPU can run: model sizes, speed, RAM
localllm serve      # no browser: the API (OpenAI, Anthropic, Ollama and Gemini formats) and the chat page at http://127.0.0.1:8080
```

More: `localllm list` (every measured model), `localllm connect hermes` (point an agent or Obsidian at it),
`localllm eval` (score any server in your language). All commands: `localllm --help`.

**Chat with your files.** In `localllm chat` type `/attach report.pdf` (or a folder); in the chat page, drop a file on
the chat. Each answer comes from the passages that match your question and lists them as sources (file and page),
all on this PC. PDF, DOCX, TXT and MD.

[![localllm MCP server](https://mcprush.com/badge/localllm-mcp/card.svg)](https://mcprush.com/to/localllm-mcp?ref=badge)

**Use it from Claude, Cursor or Codex.** `localllm mcp` is an [MCP](https://modelcontextprotocol.io) server: the app
hands private or bulk work (translate, summarize, ask) to the model on your PC, and the text never leaves it. One line
per app in [docs/mcp.md](docs/mcp.md).

## Why it's different

- **It picks for your GPU.** It reads your card and RAM and only offers models that fit and run fast on them.
- **Measured in your language.** Models are ranked by real exam scores in Thai, Hindi, Arabic, Japanese and 20+ more
  languages, not by English benchmarks alone.
- **Uses less RAM.** llama.cpp tuned op by op: about 4x less system RAM than its defaults, same speed (below).
- **Private.** Your chats never leave your PC, there is no account and no telemetry ([Privacy](#privacy)).

## Less RAM, same speed

Same 30-turn chat on our test PC (RX 9070 XT, 32 GB RAM; not a requirement):

| model | llama.cpp defaults | `localllm` | speed |
|---|---|---|---|
| Qwen3.8-27B Q3 | 9.30 GB RAM | **2.37 GB** | 35.2 tok/s both |
| gemma-4-26B-A4B QAT | 9.24 GB RAM | **2.21 GB** | ~85 tok/s both |

## Privacy

Chats, files and settings stay on your PC. localllm only goes online to download llama.cpp and models (each checked
against a pinned SHA-256) and for update notices ("localllm 0.8 is out", "a better model for Thai now fits your PC"):
two small requests a day to the project website, nothing about you is sent, and nothing is installed. Turn them off
with `localllm updates off` or `LOCALLLM_NO_UPDATE_CHECK=1`. Cloud routing with your own key is off unless you turn it
on.

## Learn more

[Website and leaderboard](https://phonology024.github.io/make-localllm-easier/) ·
[FAQ](docs/faq.md) ·
[How it works](docs/how-it-works.md) (doctor output, routing, RAM, where it's tested) ·
[APIs and agents](docs/apis.md) ·
[Benchmarks](docs/benchmarks.md) ·
[Research](docs/research.md) ·
[Roadmap](ROADMAP.md) ·
[Stability](docs/stability.md) ·
[Contributing](CONTRIBUTING.md)

Have a GPU we haven't measured? `localllm tune`, `localllm eval --langs en,<yours>`, then `localllm report` opens a
prefilled issue (no names, paths or keys) that adds it to the leaderboard.

## License

MIT. Models keep their own licenses; benchmark data keeps its own (Apache-2.0). The chat page's font is
[Poppins](https://github.com/itfoundry/Poppins) by the Poppins Project Authors, SIL Open Font License 1.1
([localllm/fonts/OFL.txt](localllm/fonts/OFL.txt)).
