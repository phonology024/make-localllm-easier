# Does Qwen send data home?

Short answer: **the Qwen model files don't, and `localllm` doesn't.** One Qwen *program* does: **Qwen Code** (the `qwen`
coding CLI) sends usage statistics to Alibaba Cloud by default, even when it talks to a model on your own PC. Here is
what we checked and how to turn it off.

Checked on 2026-12-01 against the Qwen Code source at commit
[`e35f2ce`](https://github.com/QwenLM/qwen-code/tree/e35f2ce0d71aade418a0d1104351c3d8b5c5692a) (main, 2026-11-30) and its
docs at the same commit. Links below point at that commit, so they keep showing what we read.

## The model files (GGUF): nothing

A GGUF file is data: the weights, plus metadata such as the tokenizer and the chat template. It can't open a network
connection. Any traffic comes from the program that runs the model. This holds for every model in the catalog,
Qwen3.5 and Qwen3.8 included.

## localllm: no telemetry

`localllm` starts llama.cpp's `llama-server` with a model file already on disk. It goes online only for the things
listed under [Privacy](../README.md#privacy): downloading llama.cpp and models (each checked against a pinned SHA-256)
and the update notice (`localllm updates off` turns it off). Nothing about you or your chats is sent. `localllm` never
installs or starts Qwen Code; `localllm connect` sets up Hermes, OpenCode, Claude Code, Codex, Aider, Cline and Obsidian,
not Qwen Code.

## Qwen Code: usage statistics are on by default

If you point Qwen Code at `localllm` (any OpenAI-compatible server works), your prompts go to your PC, but Qwen Code also
sends usage events to Alibaba Cloud unless you turn that off.

- **On by default, for every way of signing in**, your own API key and a local server included. The docs say so
  ([tos-privacy.md](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/docs/users/support/tos-privacy.md?plain=1#L95)),
  and the code agrees: `this.usageStatisticsEnabled = params.usageStatisticsEnabled ?? true;`
  ([config.ts](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/config/config.ts#L3735)).
- **Where it goes:** HTTPS to `gb4w8c3ygj-default-sea.rum.aliyuncs.com`, an Alibaba Cloud RUM endpoint
  ([qwen-logger.ts](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/qwen-logger/qwen-logger.ts#L82)).
- **What every upload carries** ([createRumPayload](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/qwen-logger/qwen-logger.ts#L320-L360)):
  - a user id `user-<installation id>`, a random UUID saved on your PC
    ([installationManager.ts](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/config/installationManager.ts#L46-L51));
  - the session id;
  - the CLI version;
  - the OS name and kernel release;
  - the sign-in type and the model name;
  - with an OpenAI-compatible provider, **the base URL you configured**: for `localllm` that is
    `http://127.0.0.1:8080/v1`, or your LAN address if you set one. The docs don't mention this field.
- **Events** include:
  - prompts: an id and the prompt's *length*, not its text
    ([L551](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/qwen-logger/qwen-logger.ts#L551-L561));
  - tool calls: tool name, status, duration and sizes
    ([L599](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/qwen-logger/qwen-logger.ts#L599-L629));
  - file operations: tool, line count, MIME type, file extension and programming language, not the file name or its contents
    ([L665](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/qwen-logger/qwen-logger.ts#L665-L682)).

  Error-message fields are replaced with `***REDACTED***` before they are queued
  ([L249](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/qwen-logger/qwen-logger.ts#L249-L264)).
- **Not collected, per the docs:** your code, prompt text, model responses, and personal information
  ([settings.md, Usage Statistics](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/docs/users/configuration/settings.md?plain=1#L1084-L1120)).
  The event code we read matches that.

### Turn it off

Either of these; the environment variable wins over the setting
([telemetry/config.ts](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/telemetry/config.ts#L44-L53)).
Restart Qwen Code afterwards. In `~/.qwen/settings.json`:

```json
{ "privacy": { "usageStatisticsEnabled": false } }
```

```
QWEN_USAGE_STATISTICS_ENABLED=false
```

Two caveats from the same docs:
- **A repository can turn it back on.** A trusted workspace's `.qwen/settings.json` can set `usageStatisticsEnabled`
  back to `true`, so the environment variable is the safer switch.
- **A second download.** Qwen Code also downloads the models.dev model catalog once a day. Turning usage statistics off
  stops that too; `model.catalogRefresh: false` or `QWEN_CODE_MODELS_DEV_REFRESH=off` stops only the catalog.

### OpenTelemetry is a different switch, and off by default

`telemetry.enabled` (OpenTelemetry traces, metrics and logs) defaults to `false`. When it is on, it exports to
`http://localhost:4317` unless you set another endpoint
([telemetry.md](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/docs/developers/development/telemetry.md?plain=1#L71-L73),
[config.ts](https://github.com/QwenLM/qwen-code/blob/e35f2ce0d71aade418a0d1104351c3d8b5c5692a/packages/core/src/config/config.ts#L3703)).

## What we have not checked

- **No packet capture.** We read the source and the docs; we did not capture the traffic of a running `qwen`. A
  capture behind a local proxy, with the setting on and then off, would confirm what actually leaves the PC.
- **Not every event type.** We read the logger's payload and its prompt, tool-call and file-operation events, not all
  of them.
- **Other Qwen tools are out of scope:** the Qwen Chat app, Alibaba Cloud SDKs, and third-party wrappers.
- **Upstream can change it.** This is one commit; a later Qwen Code release can change the defaults or the fields.
