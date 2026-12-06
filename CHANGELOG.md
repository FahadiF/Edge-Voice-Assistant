# Changelog

Notable changes to Edge Voice Assistant. The format follows
[Keep a Changelog](https://keepachangelog.com/); versioning follows SemVer from the
first release onward.

## [Unreleased]

- Fix offline loading after pinned Hugging Face model prefetch by recording the local default revision after integrity verification.

- Add `eva open <page>` to launch the native desktop window directly on models, voices, settings, or diagnostics.

### 🔌 Provider abstraction (M7.4, ADR-029)

- **The LLM port is transport-neutral.** `LLMEngine` now covers generation only
  (`stream`/`count_tokens`); the local-weights lifecycle (`load`/`unload`/`device`) moved to
  a separate `LocalWeights` protocol that `LlamaCppLLM` implements alongside it. Two new
  helpers, `is_local()`/`engine_device()`, are the one sanctioned way any caller decides
  whether an engine has a local lifecycle or reads its device — a remote provider reports
  `"remote"` rather than raising `AttributeError` or being silently skipped.
- **New: a local OpenAI-compatible provider** (`eva.llm.openai_compat`) covering Ollama, LM
  Studio, vLLM, and any server exposing an OpenAI-shaped streaming `/chat/completions`
  endpoint. Local-only this milestone — the constructor rejects a non-loopback `base_url`
  outright; a genuinely remote endpoint is M7.5 (Online Mode) territory. Classified as
  loopback IPC (like the desktop client and service supervisor), not egress, so it needed no
  change to the Batch 6 offline-invariant boundary — only a fifth entry in its
  import-direction allowlist.
- **Nested provider settings.** `LLMSettings` gains `providers` (fixed-key: `local`,
  `openai_compatible` — deliberately not a `dict`, so the schema-driven Settings page
  renders it with zero frontend change) and `chain` (fallback order, schema-only this batch —
  `engine` remains the sole active-provider selector; wiring real chain-walking would have
  required moving `Assistant.preload()`'s pinned GPU-ownership load order, which no approved
  decision authorized). `engine`/`model` stay exactly where they were; only the local-runtime
  knobs (`context_length`, `gpu_layers`, `threads`, `batch_size`) moved, under
  `providers.local`. Settings schema `v5 → v6`.
- **Secret references, never values.** New `eva.core.secrets`: a provider's `api_key_ref` is
  an opaque reference string, resolved only inside the adapter's request path — settings,
  diagnostics, and exports hold only the reference, so there is nothing for those surfaces to
  leak. `EnvSecretStore` (base install, `EVA_SECRET_<REF>` environment variables) ships by
  default; `KeyringSecretStore` needs the new optional `pip install -e ".[secrets]"` extra
  and imports `keyring` lazily so the base install is unaffected.
- **A latent settings-migration bug was found and fixed before it could ship**, discovered
  during pre-implementation review: `_migrate_raw`'s transforms were gated on one top-level
  "below current version" check, so bumping `SETTINGS_SCHEMA_VERSION` would have made an
  already-migrated v5 document re-run every v1–v5 transform — silently overwriting a v5
  user's deliberately-set `max_tokens`, `sentence_max_chars`, or `tts.voice` back to their old
  defaults. Each transform is now gated on the version it migrates *from* individually; a
  regression test pins the fix.
- New ADR-029 records the full decision set (port split, settings shape, transport
  classification, secrets, fallback scope, migration policy); amends ADR-002, ADR-013,
  ADR-015.

### 🔒 Offline guarantee

- **"Runs fully offline" is now a tested property, not a convention.** New
  `tests/test_offline_invariant.py` blocks every non-loopback socket `connect()` and runs a
  full simulated conversation (ASR → LLM → sentence chunking → TTS → playback) under it,
  asserting zero outbound attempts. A companion test injects an engine that phones home
  mid-turn and asserts the guard catches it, so the invariant cannot pass vacuously.
  Blocking at the socket layer rather than mocking an HTTP client means it catches egress
  from *any* stack — urllib, `huggingface_hub`, or a future provider SDK.
- **One controlled egress point.** New `eva.core.net` is the only module in the codebase
  that opens an outbound connection; `eva.models.manager` routes its direct-URL model
  downloads through `net.open_url()` and no longer imports `urllib` at all. An
  import-direction test pins `urllib.request` to exactly four modules — the boundary plus
  the three **loopback** clients — and rejects any second HTTP stack
  (`requests`/`httpx`/`aiohttp`) appearing in `src/`.
- **Loopback IPC is explicitly not egress.** The desktop shell (`eva.desktop.client`), the
  server supervisor (`eva.service`, behind `eva start`/`stop`/`restart`), and `eva status`
  all speak HTTP to `127.0.0.1` and keep calling `urllib.request` directly by design — a
  naive "no outbound sockets" rule would have broken all three. `eva.core.net.is_loopback_host()`
  is the single definition of that distinction, shared by production code and the test
  fixture so the two cannot drift. Explicit regression tests cover each client, including
  that `0.0.0.0` resolves to loopback and that the *same* code paths aimed off-machine are
  denied — proving the exemption is about the destination, not the module.

### 📊 Benchmarking (M8)

- **Benchmark reporting.** `eva bench --report PATH [--format json|md|html]` now writes one
  aggregated report across all rounds, instead of only printing each round separately.
  New `eva.benchmark.report` turns any `Sequence[TurnMetrics]` into a canonical
  `BenchmarkReport` model, and JSON/Markdown/HTML are projections *of that model* — so
  the three formats cannot disagree about what a run measured. Reported per stage:
  p50/p95/min/max for ASR, memory retrieval, context composition, TTFT, LLM generation,
  first-sentence synthesis, TTFA, total turn, and LLM tokens/s, plus peak RAM/VRAM/CPU/GPU
  and memory scan-cap saturation (the M1(a) metric that decides whether the deferred ANN
  index is ever needed).
- **The reporting layer collects nothing.** Every figure comes from telemetry that already
  existed: `MetricsCollector.turns` for a live session, or `PipelineBenchmark` rounds
  re-projected through the new `PipelineReport.as_turn_metrics()`. The aggregator takes
  `Sequence[TurnMetrics]` and cannot tell which source produced it, so live-session and
  synthetic runs render through one code path. `PipelineReport.llm_ms` is now an ordinary
  field — it was always measured, just unreachable except as a `StageTiming` string.
- **Honest gaps.** A stage whose samples are all zero renders as *"not measured"* rather
  than `0 ms`: a synthetic run never calls `ContextBuilder`, so retrieval/context genuinely
  did not run, and "instant" would be the wrong reading. The WER section is present but
  always empty, stating that it needs the recorded fixture corpus rather than reporting a
  synthetic figure. HTML reports are self-contained (inline CSS/SVG, no scripts, no
  external references — asserted by test) so they open with no network.
- `Environment`/`_environment()` moved from `eva.audio.capture_probe` to a shared
  `eva.core.provenance` (`capture_environment()`, `git_state()`, `package_version()`).
  Two unrelated callers now need the same git/version/GPU facts, and provenance was never
  audio-specific — the same class of misplacement as review finding M3. Field set
  unchanged, so `eva capture-test`'s JSON keeps its exact shape.

### 📚 Documentation

- `docs/development/INSTALLATION.md` now states outright that macOS is unsupported,
  rather than only implying it by listing Windows and Linux install paths. `README.md`
  already carried the explicit exclusion; a reader landing on the installation guide
  directly had to infer it. No change to the supported matrix itself — Windows 10/11
  and Linux, as decided and documented since 2026-07-26.

### 🔧 Developer Experience

- `TurnMetrics` now carries `retrieval_ms`, `context_ms`, `retrieval_score_top1`, and
  `retrieval_scan_count` per turn, plus an optional `resources` sample — previously,
  retrieval/context timing existed only as `Orchestrator.last_retrieval_ms`/
  `last_retrieval_score_top1`, mutable "latest value" properties that a later turn's
  diagnostics read could misattribute to the wrong turn. Those two properties are now
  thin reads of the latest historical `TurnMetrics` record instead, so M8's benchmark
  harness can reconstruct per-stage timing across a session's whole history, not just
  the most recent turn. `NumpyMemoryRetriever` gains `last_scan_count` (not part of the
  `MemoryRetriever` port), the M1(a) visibility metric for the deferred M1(b) ANN-index
  decision. The resource sample reuses whatever the diagnostics sampler last measured
  (`eva.metrics.diagnostics.last_sampled_resources()`) rather than sampling
  synchronously at turn end, which would have put an `nvidia-smi` subprocess spawn on
  the hot path — measured marginal cost of the new fields: ~2 us/turn. No settings
  schema change, no new endpoint; `ResourceUsage` moved from `eva.metrics.diagnostics`
  to `eva.metrics.turn` (re-exported from its old location) to avoid a circular import
  now that `TurnMetrics` carries one.
- The web UI's REST-facing TypeScript types (`web/src/api/types.generated.ts`) are now
  generated from the backend's OpenAPI schema (`npm run generate:types`) instead of
  hand-transcribed, closing a class of drift that had already caused two silent gaps
  (`tts.lazy_load` missing for two milestones; `ChatMessage.tool_calls`/`call_id` absent
  from the mirror since Batch 2). WebSocket event payloads and the two schema-less dict
  responses (`ModelCard`, `MemoryExport`) remain hand-maintained in
  `web/src/api/manual/`, since neither has an OpenAPI representation to generate from.
- Several backend response models (`MemoryTurn`, `ResourceUsage`, `UserProfile`) now
  declare `json_schema_serialization_defaults_required=True`, so fields that are always
  present once served (but optional for in-process construction) are correctly marked
  required in `/openapi.json` — matching the actual wire contract without adding
  parallel response-only model classes.
- `RuntimeSnapshot.state` is now typed as a precise `Literal["idle", "listening",
  "thinking", "speaking"]` instead of a bare `str`, so the pipeline state enum is
  generatable rather than needing a hand-maintained frontend override.

## [v0.7.0-alpha.1] — 2026-07-29

### ✨ Highlights

#### 🎨 Visual Identity & UI
- Introduced a new visual identity for EVA featuring the Kinetic E-Wave logo and standalone application favicon.
- Refined the application shell and dashboard with a modernized layout, cleaner surfaces, and local-first privacy status indicators.
- Replaced emoji actions with consistent application icons throughout the interface.
- Redesigned the About surface to clearly present version details, project information, developer links, and acknowledgements.
- Improved the accessibility and presentation of loading states, status indicators, and reduced-motion compliance.

#### 🔒 Privacy & Data Safety
- Added `eva memory cleanup` to safely prune expired memory records and improve retention behavior.
- Implemented double-submit protection on all destructive actions (like conversation and memory record deletions) to prevent accidental duplicate confirmations.

#### 🧰 Tools & Capabilities Foundation
- Introduced the core architectural contracts and domain models required for future EVA tools.
- Added neutral representations for tool calls, execution results, and data sources.
- Established shared tool registration infrastructure.
- Prepared the generation contracts to handle future tool-call outcomes seamlessly.

> **Note:** Runtime tool execution, online web search, external API provider integrations, and multimodal attachments are **NOT** active in this release. They remain future capabilities.

#### 🖥️ Application & Runtime
- Synchronized frontend and backend version metadata.

### 2026-07-28 — Generation limits, truncation honesty, and trailing display reveal

A voice request for a single-file HTML page was cut off three times in a row and
then described by EVA as "complete and ready to run". All three attempts stopped at
byte-identical text, which is what proved a deterministic cap rather than
cancellation or transport.

**Fixed — `finish_reason` was discarded.** `llamacpp.stream()` read the token delta
and ignored the reason llama.cpp reports on the final chunk, so a reply truncated at
the ceiling was indistinguishable from a finished one. The port now returns a
`FinishReason` (`stop` / `length` / `abort` / `error`) as the generator's return
value; `LlmFinished` carries it, the assistant turn is persisted with
`metadata={"finish_reason": "length"}` (no schema migration — `MemoryTurn.metadata`
already existed), and the Context Builder replays such a turn with a one-line factual
note. Asked "is the code complete?" after a real truncation, EVA now answers *"No,
the code I provided is incomplete because it got cut off in the middle of the CSS
styles."*

**Changed — `conversation.max_tokens` 512 → 2048**, with a v3 → v4 settings migration
(`save_settings` writes every field, so existing installs carry 512 explicitly and
would keep truncating). Benchmarked on the reference platform:

| cap | short question | artifact |
|---|---|---|
| 512 | 7 tok, `stop`, 374 ms | 512 tok, **length**, no `</html>` |
| 1024 | 7 tok, `stop`, 371 ms | 1024 tok, **length**, no `</html>` |
| **2048** | 7 tok, `stop`, **374 ms** | **1964 tok, `stop`, complete** |

The cap is a ceiling, not a reservation: short answers are byte-identical and
equally fast at every setting. A hand-tuned value is left alone by the migration.

**Added — a real token budget for conversation history.** `max_history_turns` bounds
the turn *count*, not their size; a few 2000-token artifacts could push an 8192-token
window into overflow, which corrupts or drops the system prompt. `ContextBuilder`
now takes a `token_counter` (wired to llama.cpp's own tokenizer, chars/4 fallback)
and admits turns **newest first** against context − generation allowance − system
prompt − current utterance − template overhead − safety margin. Memory and summary
composition is untouched. Measured across five consecutive ~2000-token artifact
turns: prompts peaked at 5439 of a 6144 ceiling and the budget dropped 2 then 6 of
the oldest turns — no overflow.

**Fixed — trailing display-only content stayed hidden.** `spokenChars` only advances
on `TtsSentenceStarted`, and a code fence emitted after the last spoken sentence
never gets a marker, so it was invisible for 13 seconds until the turn ended.
`LlmFinished` now carries `speakable_end` — the offset after which nothing is ever
spoken — computed with the same chunker and filter the speak worker used. The web
store reveals that tail once the cursor reaches it. ADR-028 is unweakened: unspoken
*prose* is still held back, because the revealed region is by definition never
spoken.

**Changed — the spoken style now permits an explicitly requested artifact.** It read
"no markdown … no tables unless the user explicitly asks", which did not cover code
fences: over voice the model *described* a page in 62 tokens instead of writing it.
It now says to give a one-sentence summary and then the whole thing, since the block
is shown rather than read. Measured after: 1824 tokens, `stop`, complete `</html>`,
an 11-word spoken preamble, and no code in the speech stream.

Deferred, recorded in `docs/BACKLOG.md`: exact mid-generation continuation (A9 — after
a truncation "continue" regenerates the artifact rather than resuming mid-stream) and
the first-chunk length finding (A8).

Unchanged: ASR, barge-in, streaming, text/audio synchronization, typed-chat markdown
and tables, and fenced code remaining excluded from TTS. Steady-state benchmark ASR
788/791 ms, LLM first sentence 142/389 ms, TTS first chunk 1382/4364 ms.


### 2026-07-27 — Conversational quality: runtime awareness, honesty, voice-first replies

Prompt composition only (ADR-021 Amendment 4). No architecture change; the
`ContextBuilder` gains one optional constructor argument and one optional `build()`
parameter, both defaulting to the previous behaviour.

**Fixed — EVA guessed where it was running.** The prompt carried model *names* and the
hardware the machine *contains*, but never the device each component executes on.
Asked "are you using my GPU?" in five phrasings it gave five different answers, three
wrong — including "your RTX 3060 is free to do what it wants" while the LLM and ASR
were both on CUDA. `ContextBuilder` now takes a `runtime_devices` callable (wired in
`build_assistant` to the live `.device` attributes, the same state diagnostics
publishes) and folds it into the technical block. Evaluated per turn, because
components report `unloaded` until they load. Devices are spelled the way users ask —
"the GPU (CUDA)", not "cuda" — because a 4B model did not reliably connect the two.

**Fixed — invented world facts.** The honesty rule covered personal details only, so a
weather question produced "it's likely warm and sunny in many parts of Europe",
inferred from the timezone in EVA's own facts block. The rule now names the volatile
categories and the three observed failure modes: estimating, inferring from date or
location, and handing the question back to the user.

**Added — delivery-aware style.** `build(spoken=...)` selects one of two style blocks;
the orchestrator passes `spoken=text is None`. Spoken turns get prose, one to three
sentences, no markdown or tables, no on-screen phrasing, and a follow-up question only
when the answer is needed. Typed composer turns keep markdown, tables and fenced code.
The style block sits *after* the persona so a persona can set tone without overriding
the channel's limits.

**Changed** — the Amendment 3 clause "lists, tables, structured data … you can and
should produce" is narrowed to "never refuse on the grounds of not being that kind of
tool: anything expressible in words, you can produce". It was written to stop
"I am not a spreadsheet" refusals (M5.2 §3) and that intent is preserved and still
tested; the encouragement to emit tables aloud is not.

**Measured** — twelve probes, real prompt, real model, before → after:

| | before | after |
|---|---|---|
| runtime questions correct | 2/5 | **5/5** |
| reply length, mean / max | 55 / 145 words | **24 / 75 words** |
| replies ending in a question | 12/12 | **3/12** |
| weather / standings | invented | "I don't know…" in 6 and 12 words |

Cost: +173 system-prompt tokens; `LLM (first sentence ready)` 135 → 148 ms, within
run-to-run noise. ASR, TTS and full-generation timings unchanged.

### 2026-07-27 — Fix engine restart leaving every model resident in VRAM

**Symptom** After stopping and restarting the engine in the same process, the whole
pipeline slowed ~30×. `SpeechFinished` → `FinalTranscript` went from ~300 ms to
12.7–12.9 s, and final-ASR → TTS from 1.03 s to 32.0 s. A cold start was always fast;
only restarts were affected. No error, no device fallback — `eva.log` reported
`loaded (cuda, int8, offline)` in both cases.

**Root cause** `Assistant.stop()` stopped the orchestrator, audio, and memory but
never unloaded a model, and `ServerState.stop_engine()` only dropped its reference.
The adapters sit in reference cycles, so refcounting frees nothing and the weights
survive until a full `gc.collect()`. Measured on the reference platform:

```
engine #1 loaded                4541 / 6144 MB
after stop() + drop reference   4541 / 6144 MB   <- released 0 MB
after explicit gc.collect()       97 / 6144 MB
```

The next engine therefore loaded on top of the previous one: **9082 MB requested on a
6144 MB card**. Windows' WDDM driver does not fail that allocation — it silently pages
GPU memory to system RAM, which slows every GPU stage by roughly 30× while still
reporting CUDA. That is why both ASR *and* the LLM degraded together, and why a
partial transcription scheduled every 1.216 s started being skipped.

**Fixed** `Assistant.stop()` now calls a new `unload_models()` that nulls each
adapter's model, dropping the weights by refcount even while the adapter itself is
still cycle-trapped. Teardown stays exception-proof (ADR-026): a component that fails
to unload is logged and the rest still release.

**Verified** — same process, engine #1 → stop → engine #2, with 14 real recordings:

| | VRAM at load | after `stop()` | ASR mean / max |
|---|---|---|---|
| engine #1 (cold) | 4541 MB | 105 MB | 324 ms / 873 ms |
| engine #2 (restart) | **4549 MB** | 105 MB | **281 ms / 306 ms** |

Peak on restart is now 4549 MB rather than 9082 MB, and post-restart ASR is
indistinguishable from cold. LLM (449 ms, first sentence 135 ms) and TTS (first chunk
1200 ms, RTF 0.56) unchanged.

### 2026-07-27 — Fix multi-second ASR stalls (Whisper temperature fallback)

**Symptom** `SpeechFinished` → `FinalTranscript` took 13–14 s on some turns, while
`transcribe()` measured 243–327 ms in isolation and LLM/TTS looked normal.

**Root cause** Whisper's temperature fallback. When the first greedy pass trips
`compression_ratio_threshold` or `log_prob_threshold`, faster-whisper re-decodes the
entire utterance at temperature 0.2, 0.4, 0.6, 0.8, 1.0 — up to six full decodes.
Short far-field utterances trip those thresholds routinely. Measured across 14 real
recordings, the worst cases were **4835 ms (large-v3-turbo)** and **3670 ms (small)**
against a ~280 ms baseline, and the retries emitted hallucinated text rather than
recovering the utterance. Because a partial and a final transcription share one
`WhisperModel` and CTranslate2 serializes them, a pathological pair stacks — which is
how one turn reached 13–14 s.

Long-standing (the ladder was always Whisper's default); switching `asr.model` to
`large-v3-turbo` for the M0 trial made it visible, since each fallback decode costs
2–4× more on turbo.

**Fixed — `temperature=0.0`** in the faster-whisper adapter: one greedy pass, no
ladder. A late wrong transcript is worse than a fast one in a conversational loop.

**Fixed — `_asr_prompt()` no longer injects a generic domain hint.** It appended
"This is a conversation with Edge Voice Assistant about the event log, settings, and
diagnostics." to *every* transcription, so it never returned `None` as its own
docstring promised. The hint biased the decoder toward words nobody said, which is
what tripped the thresholds — and on one recording it was echoed back verbatim **as
the transcript**. The stated-name bias is kept; it is specific and short.

**Measured after the fix** (14 real recordings, through EVA's adapter, CUDA):

| | before (mean / worst) | after (mean / worst) |
|---|---|---|
| `small` | 456 ms / 3670 ms | **215 ms / 424 ms** |
| `large-v3-turbo` | 767 ms / 4835 ms | **281 ms / 302 ms** |

LLM (455–677 ms, 66–69 tok/s) and TTS (first chunk 1260–3795 ms, RTF 0.49–0.61) are
unchanged. Barge-in, streaming, and cancellation suites pass.

### 2026-07-27 — Fix voice selection and the engine-managed model lifecycle

Two release blockers, both long-standing.

**Fixed — a selected voice was ignored; EVA always spoke as `af_heart`**
`effective_voice()` passed the user's setting as the *fallback* argument to
`LanguageProfile.voice_for()`, which returns the language's registered voice first.
English registers `{"kokoro": "af_heart"}`, so `af_heart` won unconditionally and
`settings.tts.voice` was unreachable — the Voices page saved a choice that nothing
read. The adjacent `effective_asr_language()` had it the right way round
(`settings.asr.language or language.asr_language`), which is now the shape of both.

`tts.voice` becomes `str | None` (**settings schema v3**), because the old default
`"af_heart"` could not be told apart from a deliberate choice — and that distinction
is what lets a Spanish conversation default to `ef_dora` while still honouring a user
who explicitly picks `af_heart`. The v2 → v3 migration rewrites the stale default to
`None` and leaves every other value alone, which is behaviour-preserving in all cases.

`GET /voices` now marks the resolved voice (`VoiceInfo.active`) rather than leaving
each client to re-implement resolution; `eva diagnose`, `eva voices list`, `eva serve`
and the Dashboard all report the voice actually in use. Kokoro falls back to
`af_heart` with a logged warning when a configured voice is missing from the model,
instead of failing the turn.

**Fixed — engine-managed models could never be installed, detected, or removed**
`is_installed()` looked under `<models_dir>/<kind>/<model_id>/`, a directory the ASR
engine never writes to; it downloads into a Hugging Face cache at
`<models_dir>/<kind>/models--<org>--<repo>/`. Every Whisper model therefore reported
"not installed" forever — the Models page showed "Speech Recognition — 0/4 installed"
with a model demonstrably running — and because the Download button was gated on
`managed_by === "manager"`, there was no way to install one either. `large-v3-turbo`
was catalogued but unreachable from the UI.

The manager now reads and writes that layout: install detection requires a snapshot
holding both `config.json` and weights (an interrupted download leaves the tree
behind, so existence alone proves nothing), `download()` prefetches through
`huggingface_hub` with byte-level progress on the event bus, `remove()` clears the
cache, and `disk_usage_mb()` measures blobs so hard-linked snapshots are not
double-counted. Verified against the real cache: turbo 1546 MB, `small` 463 MB.

**Fixed — no download could ever start from the API**
`POST /models/{id}/download` was a sync handler, so FastAPI ran it in a worker thread
where `asyncio.create_task` has no running loop. It is now `async`. This affected
manager-managed models too and was never covered by a test.

Also: the active model can no longer be removed from the Models page (deleting
weights the engine has open fails at the filesystem level on Windows), and catalog
notes no longer say "downloads on first use" now that installing is explicit.

### 2026-07-26 — ASR catalog: add large-v3-turbo, correct unsupported metadata

Catalog and documentation only. **No tier default changed** — turbo is selectable,
not assigned. Defaults wait on the benchmark recorded in `docs/BACKLOG.md`.

**Fixed — duplicated tier→model mapping had already drifted**
`HardwareProfile` carried its own `llm_model`/`asr_model`/`asr_device`/`tts_engine`
copies alongside the real selection in `ModelPreset.tiers`. They disagreed:
`eva diagnose` told a 12 GB user their recommended ASR was `distil-large-v3` on
`cuda`, while applying the default preset actually gave `small` on `auto`. The
profile now carries tier identity only (`id`, `display_name`, `description`,
`min_vram_mb`) and `eva diagnose` derives models from the balanced preset, so the
two cannot diverge again. The fields had exactly one consumer — that printout — and
the test reading them was a strict subset of `test_presets_and_persistence`.

**Added — `faster-whisper/large-v3-turbo`**
Multilingual, `vram_mb=1200` (measured 1106–1121 MiB resident beside the 4B LLM),
1.6 GB download. Selectable from the Models page and `eva models use`; not a default.

**Added — `ModelInfo.hf_repo` / `hf_revision`**
Upstream provenance for engine-managed weights. **Informational only** — the adapter
still passes the model alias, which faster-whisper resolves through its own internal
map, so these do not yet control downloads. Recorded now because that map is an
engine implementation detail, and `large-v3-turbo` resolves to a *third-party*
repository (`mobiuslabsgmbh`) unlike the first-party `Systran` entries. Revisions are
pinned only where verified against a real local download; a guessed revision would
look authoritative while being fiction. M1b makes them binding.

**Corrected — `distil-large-v3` claimed a hardware tier nobody measured**
Its guidance read "High-accuracy English ASR for **12 GB+ GPUs**". That figure was
never verified, and the *larger* turbo (~809M vs ~756M parameters) measured 1121 MiB
on a 6 GB card — so the gate was unsupported. Guidance is now "English only"; the
model stays catalogued as a legitimate English-only option. Its `vram_mb`/`ram_mb`
estimates are deliberately **left unchanged** rather than replaced with a fresh
guess — measuring them is a backlog item.

`small` keeps "Recommended for most users": it is still the default, so the label is
still true.

**Documentation**
- **ADR-003 gains a "Model Selection History" section** — the original decision, why
  turbo was absent (never evaluated, not rejected), why it is being introduced, the
  measurements gathered, and what still needs benchmarking. Future model changes stay
  traceable.
- `docs/BACKLOG.md` — new ASR section (A1–A5), including the 12 GB benchmark comparing
  `large-v3`, `large-v3-turbo`, and any newer production-ready multilingual model.
- README and ARCHITECTURE model tables; README limitation reworded now that a better
  ASR option exists but is not yet default.

**Tests** — 860 total. Turbo catalogued correctly; no ASR entry may claim a GPU tier in
its guidance text; every engine-managed model records an upstream repo; tier→model
resolution goes through the presets.

### 2026-07-26 — M7 UX polish: CLI consistency and the Models page

Presentation and developer-experience only. No `ModelManager` lifecycle, verification,
acquisition, or `ModelState` work — those remain M1.

**Added — `eva desktop`**
The GUI now launches the same way as everything else. `eva desktop` delegates to
`eva.desktop.main`, the exact function the `eva-desktop` script entry point calls, so
there is one launch implementation and it cannot fork. `eva-desktop` continues to work.
Two tests pin the delegation and exit-code propagation.

**Added — model recommendations as catalog data**
`ModelInfo.recommendation` ("Recommended for most users", "Best accuracy · English only",
…) carried through `describe()` to every client. Catalog data rather than UI conditionals,
so a new model ships its own guidance and every picker shows the same text.

**Fixed — the Models page could not show an active model for two of the five kinds**
`POST /models/{id}/activate` supports llm, asr, tts, vad and embedding, but `describe()`
only ever looked at `settings.<kind>.model`. Embeddings are configured under
`memory.embedding_model`, and `vad` stores an *engine* id rather than a model id — so
neither could ever display as active. Both are now detected, with a test asserting all
five kinds resolve.

**Fixed — `types.ts` had drifted from the backend**
`TTSSettings.lazy_load` had been missing since M5.5. Found by the new drift guard on its
first run.

**Added — automated TypeScript drift guard** (`tests/test_web_types_sync.py`)
The hand-maintained API mirror (ADR-023) has gone stale twice; TypeScript cannot detect a
field the server sends but the interface omits, so the UI silently ignores it. The guard
compares every settings section, the settings root, and `ModelCard` against the real
backend shapes — for `ModelCard` that means an actual `describe()` response, since it
returns a plain dict with no schema of its own. Includes a test that the guard itself
still fails when it should. Generating the types from OpenAPI would remove the
duplication entirely and is recorded in the backlog.

**Improved — Models page readability**
- Filled status badges (`ACTIVE` blue · `INSTALLED` yellow · `AVAILABLE` grey) replacing
  outline chips that were routinely missed. `READY` (green) and `CORRUPTED` (red) are
  defined in the stylesheet but deliberately unused until verification lands in M1 —
  showing a green "ready" for a model never confirmed to load would repeat the exact
  failure this page already had.
- "Not installed" → "Available": action-oriented, and leaves M1's lifecycle vocabulary
  free.
- Actionable fit warnings — "Requires ~7.0 GB VRAM / Detected GPU: 6.0 GB" from real
  hardware detection — replacing a `may not fit` chip whose detail was hover-only. The
  block is suppressed entirely rather than inventing figures when detection is
  unavailable.
- Download buttons state the size from catalog metadata: `Download (1.6 GB)`.
- Cards sorted active → installed → available, group headings show `1/4 installed`, and
  the detected hardware is stated once at the top.
- Models whose files EVA does not own now say who does ("bundled with EVA", "managed by
  its engine") instead of silently omitting controls, which read as broken.

**Added — `docs/BACKLOG.md`**
Unscheduled ideas with rationale, so they stop living in conversation. Seeded with the
Models-page UX ideas (search, filters, collapsible sections, tooltips, comparison,
per-model benchmarks, hardware-aware recommendations), the `eva <page>` CLI navigation
idea and its collision with existing subcommand groups, and seven engineering items
including OpenAPI type generation.

### 2026-07-26 — Documentation Refresh milestone

A documentation-only milestone, run before further implementation so the repository
describes itself accurately. No production code, behavior, or architecture changed.

**Created**
- **`CONTRIBUTING.md`** — contribution process, the five architecture rules, how to add
  an adapter (the common case), performance-change expectations, and an explicit list of
  what gets pushed back on (network calls outside the downloader, vendor branching in
  core, telemetry, toolchain-requiring dependencies).
- **`docs/DEVELOPMENT.md`** — the developer guide. Referenced by `.pre-commit-config.yaml`
  and CHANGELOG since M5 but **missing from the repository**; contributors following that
  pointer hit nothing. Covers environment setup, the quality gate, codebase orientation
  ("where the interesting logic lives"), testing approach, debugging tools, settings
  changes, and the release process.
- **`docs/TROUBLESHOOTING.md`** — symptom → cause → fix, organized by subsystem. Captures
  the diagnostic knowledge accumulated across M7: OS-muted microphone, cuBLAS/CUDA
  registration, silent first-load ASR downloads, far-field recognition quality, and the
  known install-detection reporting bug.
- **`docs/adr/README.md`** — index for 28 ADRs, by subsystem and chronologically. Also
  records, for the first time, the **known gaps between ADRs and implementation**
  (ADR-011 plugin capability wiring absent; ADR-025 permissions partly aspirational) and
  the six planned ADRs (029–034).

**Rewritten**
- **`README.md`** — restructured as the entry point for users, contributors, and
  visitors. The milestone-by-milestone "Completed milestones" list is replaced by
  capabilities (that section was structured to rot). Adds a **Limitations** section —
  previously absent — stating the CPU-bound TTS, ASR accuracy bound, unimplemented
  permission-gated capabilities, unwired summarization, MME latency, and alpha status.
  Adds measured performance numbers, a contributor quality gate, and honest macOS/ROCm
  status. Preserves the thesis-repository link and open-source acknowledgements.

**Corrected — documentation that described unimplemented behavior**
- `ARCHITECTURE.md` claimed a `tools/` package (**does not exist**), a `piper` TTS adapter
  (**does not exist**), `Tool`/`AudioDevice` ports (`Tool` does not exist), adaptive
  endpointing (**not implemented** — endpointing is a fixed 800 ms window), `desktop.py`
  (now a package), Qwen3-4B (actually Qwen3.5-4B), and "mypy strict on core/ports"
  (strict on everything).
- `ARCHITECTURE.md` §4 latency budget claimed "target ≤ 1.2 s, measured ~2.0 s". Replaced
  with the M7 measurements: **~3.5 s**, decomposed, with the two dominant causes named.
- New `ARCHITECTURE.md` §10 **Known architectural gaps** — seven gaps between design and
  implementation, each with its consequence, plus the note that offline-by-construction
  is currently enforced by convention rather than by test.

**Updated**
- `ROADMAP.md` — resolved a duplicate-`M7`-heading collision introduced during the M7.1
  restructure; added the approved milestone order (Documentation → M7.2 → M7.3 → M8 →
  M7.4 → M7.5 → M9) with the rationale for performance preceding provider/online work;
  documented M7.2's completed investigation and approved implementation sequence, and the
  M7.3/M7.4/M7.5 scopes; renumbered packaging to M9; added "documentation is production
  work" to the standing rules.
- `INSTALLATION.md` — replaced the placeholder clone URL with the real one, removed the
  troubleshooting duplication in favour of a pointer to the new guide, cross-referenced
  DEVELOPMENT.md.
- `MANUAL_TESTING.md` — stale title (`M4 – M5.5`, actually covers through M7.1) replaced;
  added a **by-subsystem index** and a pre-release minimum set. Sections remain in
  historical order, documented as deliberate, with completed-milestone sections retained
  as regression records.

### 2026-07-26 — M7.1: speech-synchronized text display (ADR-028)

The assistant used to write its whole answer on screen and then read it back:
the user finished reading before the voice was a third of the way through, so
the voice carried no information and the conversation felt mechanical. This was
recorded earlier as a perception artifact of fast text streaming — it was not.
It was the literal behavior of the display layer, which appended every
`LlmToken` to the live bubble (and printed every token to the console) while
audio waited on synthesis.

Fixed by changing **display policy only**. One generation, one synthesis pass;
nothing delayed, nothing generated twice. The spoken pipeline stays the source
of truth and the UI now reveals content when it is actually spoken.

**Added — playback markers (`PlaybackQueue`, ADR-028 §1)**
`enqueue()` accepts an opaque `marker` bound to the next frame the queue
appends; the queue hands it to `on_marker` when the audio callback pulls that
frame. Why the audio clock and not "sentence queued": the playback queue
deliberately holds a large synthesized lead (measured 2.1 s → 9.9 s across one
reply — the mechanism that keeps sentence N sounding while N+1 synthesizes,
ADR-018), so revealing on enqueue would still run ahead by the entire buffer
depth. The invariant is strong — **a fired marker means the user heard it** — so
audio a barge-in cuts off announces nothing, including audio that would only
begin sounding inside the 40 ms fade-out. Frame handling is otherwise
unchanged, so barge-in timing is untouched.

**Added — `TtsSentenceStarted(epoch, index, text)` event**
Published from the playback clock when a sentence starts coming out of the
speaker. `text` is the raw segment (Markdown intact — the speech filter serves
the TTS engine, not the reader, ADR-024) so it matches the token stream a
client already holds. `index` is 1-based over *all* segments and its gaps are
real: a segment the speech filter drops entirely (a fenced code block) is never
announced and never renumbered, so a client revealing up to the next announced
index shows the code block in place instead of leaving a hole.

**Added — `ui.sync_text_to_speech` (default on)**
Both display surfaces now reveal each sentence as it starts being spoken:
- **Web UI** — the store tracks the full streamed text *and* how much has been
  spoken; `Conversation.tsx` picks. The cursor is a character offset into the
  raw stream rather than a concatenation of announced sentences, so formatting
  (newlines, lists, fences) is preserved byte for byte. The "thinking" dots now
  last until there is something to *show*, which is the requested rhythm: brief
  think, then speech and text together.
- **`eva run`** — the same policy in a new `ConsoleRenderer`, which also holds
  the per-turn metrics line until the turn ends (`LlmFinished` arrives *before*
  the last sentence is spoken, so it used to print mid-reply).

Off restores exact pre-M7.1 behavior on both surfaces. If audio never plays
(TTS unavailable, no output device), nothing is announced and the full reply
still appears when the turn finishes — text is never lost, only delayed.

**Deliberate asymmetry:** on a barge-in the *live* view stops at what was heard,
while the archived transcript, memory, and export keep the full generated reply
marked interrupted. Storage stays canonical (ADR-024); the live view stays
honest about what was spoken.

**Tests — 808 total (18 new)**
`test_playback.py` covers the mechanism where it lives: a marker enqueued while
earlier audio is still playing must stay silent until the clock reaches it,
markers survive a partial-tail boundary, cut-off audio fires nothing, indices
stay aligned after a flush, a stranded marker is discarded, and a raising
handler never breaks playback. `test_orchestrator.py` covers announcement order,
raw-vs-spoken text, the reserved index of an unspoken segment, and silence after
cancellation. `test_voice_loop.py` covers both console policies, including the
no-audio fallback and per-turn state isolation. `store.test.ts` covers the
reveal cursor, the stale-epoch drop, and the not-found fallback.

**Not touched (M7.1 scope):** ASR, barge-in detection, prompt engineering,
memory, the TTS engine, and the desktop shell.

### 2026-07-22 — Conversation-experience investigation: end-to-end pipeline trace

Instrumented the whole turn pipeline and measured it end-to-end before changing
anything, per the request.

**Added — opt-in conversation trace (`EVA_CONVERSATION_TRACE=1`)**
The orchestrator now logs a `CVTRACE` line at every streaming hand-off —
first token, each sentence available, TTS synth start, first PCM, synth done,
and the live playback-queue depth — all on one turn-relative clock. Off by
default (zero cost); a reusable instrument for exactly this kind of latency
question. A captured full-turn trace is in `MANUAL_TESTING.md`.

**Measured findings (a 7-sentence reply, mic muted, GPU un-throttled this run)**
- TTFT (first token) = 1653 ms; of that, memory retrieval was only **32 ms** —
  the rest is LLM prefill.
- TTFA (first audio) = 3574 ms = TTFT (1653) + first-clause generation (280) +
  first-clause synthesis (1633). Both large parts are model compute.
- Orchestration hand-offs are ~**3 ms** (sentence-available→synth-start, and
  synth-done→next-dequeue). The playback buffer **grows** 2.1 s → 9.9 s across
  the reply — i.e. **no queue starvation, no artificial inter-sentence gaps,
  no unnecessary waiting in the pipeline**. The LLM produced all seven
  sentences within ~1.8 s while sentence 1 was still synthesizing.
- Per-sentence Kokoro (CPU) synthesis is 1.6–4.0 s, scaling with length; the
  synth curve has a ~600 ms fixed floor (14-char chunk still ≈ 724 ms).

**Conclusion (Issues 1 & 2 — natural streaming / inter-sentence pauses)**
The streaming architecture is already correct and efficient: it generates,
displays, synthesizes, and plays concurrently with millisecond hand-offs. The
"writes everything then speaks" feel is the inherent mismatch of text streaming
to the UI ~10× faster than CPU TTS can synthesize speech; the "long pause
before speaking" is real model compute (LLM prefill + first-clause synth), and
inter-sentence pauses appear only when the LLM is GPU-throttled enough to
starve the buffer (the intermittent power-state issue documented earlier). An
aggressive first-chunk word-split was measured (~600 ms TTFA saving) but
**not adopted** — the ~600 ms synth floor means the tiny first fragment can
finish before the next chunk is ready, trading the lower TTFA for a micro-gap.
No orchestration change is warranted; closing the gap to a cloud-grade realtime
feel is a models/hardware question (GPU TTS, faster LLM) — recorded as M7
performance work, plus an optional UX item to pace the on-screen text to speech
so display and voice stay in step (ROADMAP).

**Verified — Issue 4 (identity consistency) is fixed** (real conversations):
name stated → consistently used across five turns incl. unrelated ones ("Got
it, Fahad" → "Your name is Fahad" → "Yes, Fahad"), no contradiction. The
earlier contradiction was the pre-fix build. (Cross-session recall after a
`clear` still surfaces the name from long-term memory — the intended memory
design; deterministic profile-nickname persistence remains the ROADMAP
follow-up for full cross-session consistency.)

**Status — Issues 3 & 5**
- ASR (3): the `initial_prompt` proper-noun biasing (previous entry) is in
  place and measured. The real-mic common-word substitutions
  ("write random three lines"→"right random freelance", "Bangla"→"bungalow")
  do not reproduce on synthesizable audio and greedy-vs-beam made no measured
  difference — an acoustic/model-capacity issue for the M7 ASR-accuracy pass
  with real recorded fixtures (not blindly changed here).
- Barge-in (5): deterministic components measured (VAD inference 0.33 ms,
  playback fade a constant 40 ms, `barge_in_confirm_ms` 200 ms debounce) and
  all detection/stop code is byte-identical to the pre-M6 baseline. Real
  multi-interruption latency stats need a live mic — protocol added to
  `MANUAL_TESTING.md` (run with the trace on and read
  `last_barge_in_latency_ms`).

### 2026-07-21 — M6.2 validation fixes: export filter, identity consistency, ASR bias

Three issues from Windows validation.

**Fixed — desktop Event Log export crashed ("… is not a valid file filter")**
`DesktopBridge.save_text_file` passed a file-type filter whose description
contained a `/` ("Text/log files (*.txt;*.log)"). pywebview's filter grammar
validates the description against `[\w ]+` (words and spaces only), so
`create_file_dialog` raised `ValueError` before the dialog opened. Corrected to
"Log files (*.txt;*.log)"; extracted to `_SAVE_FILE_TYPES` with a test that
validates it against pywebview's own `parse_file_type` (skipped when the extra
is absent), so an invalid filter fails in CI, not on a user's machine.

**Fixed — assistant contradicted itself about the user's name**
Root-caused by measurement (a context-assembly probe at increasing history
depth). The name reaches the prompt via three paths with different lifetimes:
an authoritative system-prompt line **only if a profile nickname is set**; the
`recent_turns` window (bounded by `max_history_turns`, default 20); and
query-dependent memory retrieval. Findings:
- The name is **never** auto-persisted to the profile (nickname is set only via
  `eva profile` / the Users UI).
- Auto-summarization is defined (`summarize_after_turns` setting, `LLMSummarizer`)
  but **never wired into the conversation loop** — it runs only from the CLI /
  a REST endpoint — so no summary carries the name past the recent window
  during a live session.
- Result: once the naming turn scrolls out of the last 20 turns, the model
  "knows" the name for name-related questions (retrieval matches) but not for
  unrelated ones (retrieval misses) — the exact within-session contradiction.

  Fix: the orchestrator captures an explicitly-stated name
  (`identity.extract_stated_name`, conservative — clear self-naming phrases
  only, with a false-positive block-list) into a **session fact**, which the
  ContextBuilder injects into the always-present system prompt every subsequent
  turn (a session-stated name takes precedence over a stored nickname). This is
  deterministic within the session and safe (no permanent/global profile write;
  reset when the active conversation changes). A prompt directive was also added
  so the assistant says it doesn't have a personal detail rather than guessing,
  and doesn't contradict something already established. Measured: with capture,
  the name is present for an unrelated query 60 turns deep; without it, absent.

**Fixed / investigated — ASR word substitutions**
Measured via a TTS→ASR round-trip on the reported words, not guessed:
- **Decoding params:** greedy (`beam_size=1`) vs `beam_size=5` made **no
  difference** on synthesizable audio (clean or white-noise) — so beam size is
  not the cause and was left at 1 (raising it would cost ~2× latency for no
  measured gain). The reported common-word errors (paper→table, log→love)
  reproduce only under real-mic acoustics this environment can't synthesize;
  materially improving those is a model/compute-type question for M7's
  benchmarking pass with real audio fixtures (documented, not guessed at here).
- **Proper nouns** are the one reproducible weak spot even on clean audio
  ("Fahad"→"Fahed"), and a Whisper `initial_prompt` biasing the decoder with
  the name **reliably fixes it** — with **zero** spurious injection of unspoken
  words (measured on control phrases). The ASR port gained an optional `prompt`;
  the orchestrator builds it from the session-stated name plus a short app-jargon
  hint ("event log", "settings", "diagnostics"), so once the user says their
  name, later transcriptions spell it consistently. This composes with the
  identity fix (same captured name) and costs no latency.

**Added (tests)**
- `tests/test_identity.py` — name extraction (positives + false-positive
  rejection).
- `tests/test_context_builder.py::TestSessionName` — session-name injection and
  precedence over profile nickname.
- `tests/test_orchestrator.py` — stated name persists across the session; the
  ASR bias prompt carries the name once captured.
- `tests/test_desktop.py` — the save-file filter validates against pywebview's
  own parser.

### 2026-07-21 — M6.2 polish: native desktop export; barge-in measured (no regression)

**Added — native Save-As for the desktop Event Log export**
In the browser, "Export .txt/.log" uses the normal download flow (the browser
owns the location). On the desktop shell that flow was unclear — a WebView2
blob download gives no visible confirmation of where (or whether) the file was
written. The shell now exposes a tiny native bridge (`DesktopBridge`,
`window.pywebview.api.save_text_file`) that opens a **native Save-As dialog**
and returns the chosen path; the UI then toasts **"Event log saved to
<path>"**. This is the only native capability the web UI reaches for — it
stays an HTTP/WS client of the engine (ADR-007) otherwise, and feature-detects
`window.pywebview` so the same bundle still downloads normally in a browser.
The bridge reports cancelled / error outcomes explicitly, so an export never
fails silently — the user always knows where the log went (or that it didn't).

**Investigated — barge-in responsiveness (measured; no code regression)**
Manual testing suggested barge-in felt slightly worse. Measured, per the
requested sequence, rather than guessed:
- **All barge-in code is byte-identical to the pre-M6 baseline** (`git diff`
  vs `1b16a8e`): `audio/playback.py`, `audio/segmenter.py`, `audio/capture.py`,
  `audio/duplex.py`, and every `vad/*.py` are unchanged, and the orchestrator's
  `_cancel_turn` / `_measure_barge_in_latency` cancellation path is unchanged.
  The only orchestrator change is the M6 `speak_worker` silence-trim, which
  does not touch the stop path.
- **Component measurements:** Silero VAD inference (the *detection* step)
  p50 = 0.33 ms / p95 = 0.41 ms; playback fade-to-silent (the *interrupt* step)
  a constant **40 ms** independent of queued-audio depth (measured at 0.5s,
  2s, 8s, 15s queued) — so the trim's change to buffer depth provably cannot
  affect barge-in stop latency.
- **Conclusion:** no measurable regression. The perceived difference is most
  consistent with the environmental GPU/CPU load already documented (which
  affects overall responsiveness), not the barge-in path.

**Fixed (hardening)**
- `speak_worker`'s post-loop "last chunk" `say()` (added with the M6 silence-
  trim) now checks `is_stale(epoch)` before enqueuing, restoring the baseline
  invariant that a barge-in never lets a held chunk reach playback after
  `stop_speaking()` flushed it. An empirical probe (rapid double barge-in +
  concurrent `interrupt()`, 10-point timing sweep) found **0** such enqueues
  today — the `CancelledError` beats the post-loop path — so this is
  defense-in-depth against a future refactor reopening the window, not a fix
  for an observed failure.

**Added (tests)**
- `web/src/components/saveFile.test.ts` — `saveTextFile` native-bridge path
  (saved/cancelled/error) and browser fallback.
- `web/src/pages/Diagnostics.test.tsx` — export via the native dialog toasts
  the saved path.
- `tests/test_desktop.py::TestDesktopBridge` — the bridge writes to the chosen
  path, and reports cancelled / not-ready / write-error without raising across
  the JS boundary.

### 2026-07-21 — Investigated: possible TTS cleanup race on rapid barge-in

Follow-up from the streaming-pipeline investigation (below): running two
`KokoroTTS.synthesize_stream()` calls concurrently was measured to crash
(shared, non-thread-safe phonemizer state). This raised a follow-up question:
could `_cancel_turn`'s old-turn cleanup and a new turn's TTS call ever
overlap on a rapid barge-in, given `_drive_stream`'s close path does
`with contextlib.suppress(BaseException): await asyncio.wrap_future(close_future)`?

**Conclusion: not reachable — verified by code tracing and reproduction, not
just reasoning.**
- Code tracing: `Orchestrator.run()`'s event-dispatch loop is strictly
  sequential (`await self._dispatch(event)` fully completes, including any
  nested `await self._cancel_turn(...)`, before the next queued event is even
  looked at) — so two barge-ins can never have overlapping `_cancel_turn`
  calls. `_cancel_turn` also clears `self._turn_task` to `None`
  *synchronously*, before its first `await`, so the API's `interrupt()` (a
  second, independent entry point into `_cancel_turn` on the same event
  loop) sees "nothing to cancel" if it overlaps rather than double-cancelling.
  `task.cancel()` is called at most once per genuine cancellation (the only
  call site in the file), so asyncio's cancellation propagates cleanly through
  every nested `finally`/`aclose()` in one pass — including the
  `wrap_future(close_future)` await — without being re-interrupted mid-unwind.
- Reproduction: added a `SlowCleanupTTS` test fake shaped like Kokoro's timing
  profile (real per-chunk delay; a `finally` block that takes real wall-clock
  time to close, simulating phonemizer/session teardown) and drove it through
  rapid double barge-in *and* a genuinely-concurrently-scheduled API
  `interrupt()` call, across two close-delay values (150ms, 500ms) — 4
  adversarial configurations, 0 overlaps detected in every run.
- No evidence in `MANUAL_TESTING.md` or its barge-in stress checklist (§16.4)
  of a related intermittent glitch ever being observed.

**Added**
- `tests/test_orchestrator.py::TestTtsCleanupSerialization` — permanent
  regression guard using the new `SlowCleanupTTS` fake, so a future change to
  the cancellation sequencing that reopens this window would be caught.

No code fix needed — the investigation's own ask ("small and surgical if the
race is confirmed") does not apply, since the race did not confirm.

### 2026-07-21 — M6 polish: status-indicator flicker fixed; streaming pipeline investigated; Event Log tooling

Four items from a Windows validation pass, all measured before any change.

**Fixed — status indicator "blinks rapidly"**
Root-caused via live browser instrumentation (`getComputedStyle` sampling on
`.status-dot`), not guessed: the global `prefers-reduced-motion` CSS override
in `theme/tokens.css` set only `animation-duration: 0.01ms !important`, which
does **not** stop an `infinite` animation — it makes it loop ~100,000
times/second, which renders as rapid, erratic flicker instead of "no motion".
Confirmed active in the test environment (`animation-duration` measured at
`1e-05s` with `animation-iteration-count` still `infinite`) independent of
EVA's own `ui.reduced_motion` setting (which was `false`), meaning any user
with OS-level "reduce motion" enabled hit this. Fixed to `animation: none
!important`, which genuinely stops the animation (verified: duration `0s`,
iteration-count `1` after the fix, rebuilt and reloaded). This has been in the
CSS since the first commit — a latent bug, not a new regression, that only
manifests under reduced-motion.

**Investigated — "generate → wait → speak" / inter-sentence pauses**
Measured with real instrumentation against the running engine (per-sentence
timing logs) and standalone Kokoro benchmarks:
- The orchestrator's pipelining is already correct: LLM generation, sentence
  chunking, and TTS synthesis run concurrently (three asyncio tasks), and the
  playback queue's buffered lead *grows* throughout a reply (measured
  4.36s → 13.19s of buffered audio across a 6-sentence turn) — confirming
  sentence N keeps sounding while N+1 synthesizes, no queueing bug.
- The dominant real cost is Kokoro's per-sentence synthesis time: ~2.5-3.2s
  for a typical 70-95 char sentence, scaling roughly linearly with text length
  (measured 73→3023ms, 89→3098ms, 461→15501ms chars→ms) — CPU-bound inference
  time, not a fixed per-call overhead (ruling out "coalesce sentences" as a
  free win), and inherent to Kokoro's deliberately CPU-only design (ADR-004,
  ADR-012, ADR-018 — keeps torch out of the product).
- Tested whether prefetching sentence N+1's synthesis while N is still being
  computed (true parallelism) would help: **it crashes.** Two concurrent
  `synthesize_stream()` calls on the same `KokoroTTS` instance corrupt the
  shared phonemizer state (`RuntimeError: number of lines in input and output
  must be equal`). This is not a missed optimization — the sequential design
  is a correctness requirement given Kokoro's current thread-safety, so it was
  not implemented. See `spawn_task` follow-up on a related barge-in cleanup
  race this surfaced.
- One genuine, safe win was implemented (below); the rest is inherent
  CPU-inference latency, environmentally bound like the earlier LLM
  GPU-throttling finding, not a code defect.

**Changed**
- `speak_worker` now trims Kokoro's measured ~40-100ms of genuine leading/
  trailing silence per sentence boundary (`eva.audio.frames.trim_edge_silence`,
  bounded — only real silence is ever cut, capped well under the measured
  amount so real speech is never at risk). The turn's very first sentence also
  gets its leading edge trimmed (shaves the initial before-any-speech wait);
  later sentences keep their natural lead-in, preserving the between-sentence
  pause as normal prosody.

**Added — Event Log tooling (Diagnostics page)**
The event log could not be copied or exported. Added: **Copy all** (clipboard),
**Export .txt** / **Export .log** (file download), **Clear log** — all backed
by a plain `formatEventLog()` text formatter. Individual rows were already
selectable (no `user-select` restriction existed); the missing piece was these
explicit actions.

**Added (tests)**
- `tests/test_audio_frames_trim.py` — bounded silence-trim contract (9 cases).
- `web/src/theme/tokens.reduced-motion.test.ts` — regression guard against the
  broken `animation-duration`-only reduced-motion pattern (imports the CSS
  source via Vite's `?raw`, so it needed `test.css: true` in `vite.config.ts`
  and a standard `vite-env.d.ts` — vitest otherwise stubs CSS imports,
  including `?raw` ones, to an empty string).
- `web/src/pages/Diagnostics.test.tsx` — event-log formatting + Copy/Export/
  Clear toolbar behavior.
- Orchestrator's existing test suite re-verified green against the
  `speak_worker` restructuring (25 tests, no changes needed — the trim is
  purely additive to the chunk-emission path).

**Recorded**
- `ROADMAP.md`: the sentence-streaming architecture is confirmed already
  correct; Kokoro's CPU-bound speed and non-thread-safety are documented as
  known constraints for any future TTS work.

### 2026-07-21 — M6.2 fix: minimize-to-tray no longer stalls the assistant

Windows validation found the assistant felt unresponsive while minimized to the
tray, with a delay after restore. Investigated by measurement (a headless
pywebview + FastAPI/uvicorn probe driving the real minimize→hide→restore
sequence and logging WebSocket liveness on a timeline), not by guessing.

**Findings (measured)**
- The engine was never the problem: it runs in a separate process (ADR-007) with
  Python-side audio and a non-blocking, drop-oldest event bus, so a slow/hidden
  client cannot stall it.
- The WebSocket stays connected while hidden and `onmessage` fires at full rate.
- The actual bottleneck is **Chromium backgrounding the hidden renderer**: the
  probe showed a 250 ms `setInterval` collapse from 4/s to ~1/s once the window
  is minimized (and WebView2 freezes the page entirely on prolonged hiding →
  dropped WS → reconnect delay on restore).

**Fixed**
- The desktop shell now sets `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS` with
  `--disable-background-timer-throttling --disable-renderer-backgrounding
  --disable-backgrounding-occluded-windows` before the window is created
  (Windows-only; preserves any user-set value). The same probe confirmed timers
  then hold full rate while minimized — so minimize-to-tray keeps the engine,
  streaming, and WebSocket live, and restore is instant ("hidden only").
- Web client: on `visibilitychange` → visible, the WebSocket force-reconnects
  immediately (backoff reset) if it isn't open — belt-and-suspenders for very
  long hides or the plain-browser (`eva serve --open`) case where the WebView2
  flag doesn't apply.

**Added**
- Shell tests for the env-var helper (Windows-only, user-override preserved,
  idempotent) and web tests for the visibility-triggered reconnect;
  `MANUAL_TESTING.md §18.2` gains a "stays live while minimized" check.

**Notes**
- Recorded three deferred UX items surfaced during validation in `ROADMAP.md`
  (speak-while-generating, inter-sentence gap reduction, event-log
  copy/export) — not implemented now.

### 2026-07-21 — M6.2 fix: restore-from-tray & tray-icon activation

Manual Windows validation found the window could be hidden to the tray but not
brought back. Root causes were **measured** against pywebview 6.2.1 (winforms)
and pystray 0.19.5 with a headless probe, not guessed:

**Fixed**
- **Restore from tray now works.** A window hidden while minimized is at
  `Visible=False, WindowState=Minimized`; `Form.Show()` re-applies the last
  *shown* state, so the previous `restore()`→`show()` order was clobbered back
  to `Minimized` — the window became visible-but-minimized and never appeared.
  `WindowController.show()` now uses the verified `show()` → `restore()` →
  `show()` sequence (make visible, un-minimize, re-activate for focus). The
  cross-thread call was never the problem: pywebview self-marshals window ops
  onto the GUI thread via `Control.Invoke`.
- **Left-clicking the tray icon restores the window.** pystray only fires a
  menu item on plain activation if it is the `default`; none was set, so
  left-click did nothing. `TrayMenuItem` gained a `default` flag and the restore
  item carries it.
- **Renamed tray "Open" → "Restore Window"** (clearer intent; also the
  left-click default action).

**Changed**
- Streaming caret blink is now a smooth `1.2s ease-in-out` fade (was a hard
  `steps(1)` on/off that read as a harsh, too-fast flicker while tokens stream,
  notably in WebView2); honors `prefers-reduced-motion`.

**Added**
- Unit tests lock the `show()`→`restore()`→`show()` call order and the single
  `default` restore item (both fake-platform and real-pystray legs);
  `MANUAL_TESTING.md §18.2/18.3` now cover left-click activation and
  "restored normal and focused, not visible-but-minimized".

### 2026-07-21 — Performance investigation: LLM offload made observable

A post-M6 report of a "slower pipeline" was investigated by measuring each
stage. Root cause was **not** an EVA code regression:

- The engine pipeline code is byte-identical between "Finalized M5" and M6
  (only `metrics/turn.py` counters, `metrics/diagnostics.py`, and the additive
  `DesktopSettings` section changed — none on the per-turn hot path).
- Per-stage timing showed ASR/VAD/TTFT/TTS-first/playback all at M5.7 levels;
  only LLM token-generation throughput was low (~5 tok/s), and it was low
  *equally* under both the M5.7 and M6 runtimes on the reference laptop.
- A cuBLAS/CUDA-runtime version-mismatch hypothesis was tested by pinning the
  runtime to the `cu124`-matched build and re-measuring — throughput was
  unchanged, ruling it out. The GPU is genuinely engaged (>80% util); the
  remaining gap is the laptop GPU's power/clock state, which EVA code does not
  control.

The investigation was slow because GPU-offload reality was invisible.

**Changed**
- `LlamaCppLLM` now takes a `verbose` flag, threaded from `developer.debug`.
  When debug is on, llama.cpp prints its load report — including the actual
  "offloaded N/M layers to GPU" line — so whether offload really happened is a
  one-line `eva logs` check instead of a guess. Quiet by default (preserves the
  M5.7 clean-output behavior).
- The LLM load log now states plainly that `device=cuda` reflects the *build's*
  offload capability, not proof that layers were offloaded, and points to
  `developer.debug` for the real count.

**Added**
- `tests/test_llm_registry.py`: the factory threads engine settings and
  `developer.debug` → `verbose` through to the adapter (headless — no native
  runtime needed).

### 2026-07-12 — M6.2 fix: window lifecycle (close/minimize to tray) & label

Manual Windows validation found three M6.2 features that never worked — the
shell only *saved* state on close; it never intercepted the window lifecycle
or read the relevant `DesktopSettings`.

**Fixed**
- **Close to Tray** and **Minimize to Tray** now work. New `WindowController`
  (`eva/desktop/window.py`) handles pywebview's lifecycle events: the
  synchronous `closing` handler returns `False` to veto the X-button close and
  hides the window to the tray (when `close_to_tray` is set and a tray exists);
  the `minimized` handler hides to the tray when `minimize_to_tray` is set.
  Tray **Quit** sets a quitting flag so it always exits — close-to-tray never
  traps it. **Start Minimized** creates the window `hidden=True` (only with a
  tray to hide into). Bringing the window back does `restore()` + `show()` so a
  minimized-then-hidden window returns correctly.
- Settings category displayed as lowercase **"desktop"** → now **"Desktop"**
  (added to the UI's `SECTION_LABELS`).

**Added**
- 20 headless `WindowController` tests (close/minimize-to-tray on/off and with/
  without a tray, tray-quit-vs-close, show/restore/settings navigation,
  start-hidden decision) — the exact logic whose absence caused the bug —
  plus shell wiring/graceful-degradation tests. `MANUAL_TESTING.md §18.3`
  covers the full window-lifecycle + desktop-settings checklist on Windows.

**Notes**
- The tray must exist for hide-to-tray to make sense; all three behaviors are
  no-ops without a tray (the window keeps normal OS behavior), so the desktop
  remains usable window-only.

### 2026-07-12 — M6.2 fix: tray crashed on launch (pystray arg-count)

**Fixed** — `eva-desktop` crashed at tray construction with
`ValueError: <function …lambda…>` and the tray never appeared. pystray's
`MenuItem._assert_action` rejects any action callable whose `co_argcount`
exceeds 2, and **default parameters count** toward that total: the menu
handler `lambda _icon, _item, a=action: a()` had three parameters. The
`a=action` default was a needless late-binding guard (`_menu_item` is called
once per entry, not inside a loop). Handlers are now plain two-parameter
closures (`lambda _icon, _item: action()`), and the callable menu-text is a
one-parameter closure to match pystray's `text(item)` contract. Verified on
Windows: construction, menu rendering, click dispatch, and a full
start→update→stop tray cycle all succeed.

**Added** — `tests/test_desktop_tray_pystray.py`: integration tests that build
the **real** pystray Icon/menu via a new display-independent
`PystrayDesktopPlatform.build_icon` seam and invoke every menu action. Gated
with `pytest.importorskip("pystray")` (skip on base CI, run wherever the
`[desktop]` extra is installed) — this exercises the adapter layer the
fake-based unit tests deliberately bypass, and would have caught this bug.

### 2026-07-12 — M6.2: System tray (ADR-027)

Second phase of M6. The desktop app gains a native system tray as its
background control surface — a thin UI layer, no engine logic.

**Added**
- `DesktopPlatform` port (`eva/desktop/platform.py`) with a `pystray`+`pillow`
  adapter (`PystrayDesktopPlatform`, lazily imported, runtime-drawn status
  icons — no binary assets) and a `create_platform()` factory that returns
  `None` when the desktop extra is absent (window runs tray-less, graceful
  degradation).
- `TrayController` (`eva/desktop/tray.py`) — pure logic mapping
  `SupervisorStatus` → tray icon + status text and a menu (Open · Hide · live
  "Engine: <status>" · Settings · Quit) whose clicks route to shell callbacks
  (window show/hide, navigate to Settings, graceful quit). Holds no engine
  logic; drives the engine only via the existing supervisor/API.
- `ServerSupervisor.on_status_change` — fires on state transitions only, so
  the tray reflects server state **pushed, not polled** (the supervisor's
  existing health loop is the sole checker).
- `[desktop]` extra now includes `pystray` (LGPL-3.0 — optional, dynamically
  imported, replaceable; see ADR-027) and `pillow`.
- ADR-027 amended (tray realization); 12 new headless tests
  (TrayController state-mapping / menu / click-dispatch against a
  `FakeDesktopPlatform`; supervisor status-change callback) and a
  `MANUAL_TESTING.md` §18 native-tray checklist.

**Notes**
- The pystray adapter and live tray rendering are validated by the manual
  checklist (no interactive desktop session in CI). Global hotkeys,
  notifications, wizard, autostart, single-instance, and the installer remain
  later M6 phases.

### 2026-07-12 — M6.1: Desktop server supervision & window state (ADR-027)

First phase of M6 (native desktop). No engine features — the desktop shell
becomes a proper client that supervises the backend instead of hosting it.

**Changed**
- `src/eva/desktop.py` promoted to a `src/eva/desktop/` package (it now spans
  supervision, window state, and the client boundary). The `eva-desktop`
  entry point is unchanged (`eva.desktop:main` re-exports the shell's `main`).
- The desktop shell no longer hosts the server in-thread. It runs the same
  `eva serve` as a **separate process** and talks to it only over HTTP/WS
  (ADR-007), reusing every `eva.service` primitive — no lifecycle logic is
  duplicated.

**Added**
- `ServerSupervisor` — **attach-or-spawn** (attaches to an already-running
  `eva start` server and leaves it alone; otherwise spawns, owns, and stops it
  gracefully on quit) with health-polling and **bounded exponential-backoff
  restart** for an owned server that crashes. A consecutive-failure cap turns a
  crash-on-boot server into a reported `FAILED` state instead of an infinite
  restart loop (extends ADR-026's recovery model to the server-process layer).
- `DesktopState` — remembers window size/position and the last-open route
  across launches (`desktop_state.json`, forgiving load like `SetupState`).
- `DesktopClient` — the single tested HTTP boundary the shell uses to drive the
  engine (auto-start on launch → `POST /engine/start`); grown by later phases.
- `DesktopSettings` schema section (`close_to_tray`, `minimize_to_tray`,
  `start_minimized`, `start_with_os`, `auto_start_engine`,
  `notifications_enabled`, `hotkey_enabled`, `hotkey_binding`, `hotkey_mode`).
  Rendered automatically by the schema-driven Settings UI; `auto_start_engine`
  is wired now, the tray/hotkey/notification/autostart fields activate in
  M6.2–M6.5. `ui.theme` is reused (not duplicated).
- **ADR-027** (native desktop shell) and 27 new headless tests (supervisor
  attach/spawn/backoff/stop with a fake service + clock; window-state
  round-trip; client action-mapping; shell wiring against a fake webview).

**Notes**
- Live tray/hotkey/window chrome and the installer arrive in later M6 phases;
  window-maximized restore is best-effort (pywebview exposes no portable
  geometry-on-close), to be covered by the M6 manual-test checklist.

### 2026-07-12 — Architecture cleanup

A structural pass, no features. **Fixed** a slow memory leak:
`MetricsCollector` accumulated one `TurnMetrics` per turn in an unbounded
list for the whole process lifetime — a real growth path for the
long-running sessions EVA targets (ADR-020). Per-turn samples are now kept
in a bounded deque (last 1000) while lifetime totals moved to counters, so
diagnostics and the CLI summary stay accurate past the window. Also aligned
the `pyproject.toml` license metadata with the project's actual Apache-2.0
license and added `[project.urls]` (found during the OSS-readiness review).

### 2026-07-12 — M5.7: Final UX & Windows polish

The last polish pass before M6: the microphone control does something real,
the background server behaves like a native Windows app (no flashing
consoles, no scary shutdown logs), and a fully-installed EVA no longer
touches the network at startup.

**Fixed**
- **Flashing console windows** on `eva start`: `sample_resources()` runs
  `nvidia-smi` on every diagnostics snapshot, and from a detached
  (console-less) server each call made Windows allocate — and flash — a
  console window. All external probes now go through
  `eva.core.proc.no_window_kwargs()` (`CREATE_NO_WINDOW` on Windows).
- **Faster-whisper hit Hugging Face on every startup**: even with the model
  cached, huggingface_hub makes a HEAD request per file to check for updates
  unless told the files are local. The adapter now attempts a fully-offline
  load first and only permits the network when the model isn't cached yet —
  a fully-installed EVA starts with zero network calls (verified: the load
  log gains an "offline" marker and the preceding HF request disappears).
- **`eva serve` shutdown was noisy and slow with the web UI open**: an open
  WebSocket blocks in `queue.get()`, so uvicorn's graceful pass timed out
  and logged `ERROR: Cancel N running task(s), timeout graceful shutdown
  exceeded` after a multi-second wait. `EventBus.close()` now pushes a
  `STREAM_CLOSED` sentinel to every subscriber, and a `uvicorn.Server`
  subclass calls it at the *start* of shutdown — WS handlers return
  immediately. Shutdown with 3 sockets held open went from ~7.8 s (with the
  error) to ~1.9 s, clean.
- **Abrupt WebSocket drops logged stack traces**: a closed browser tab
  surfaces as `ConnectionResetError` / WinError 10054 on the next send. That
  is a normal disconnect and is now debug-logged, never a traceback.

**Added**
- **Functional microphone button**: the Composer mic button is now a real
  mute/unmute toggle when the engine is running with microphone permission
  (🎙 ↔ 🔇). Muting drops captured-speech events at the orchestrator door —
  the assistant stops listening while typed chat and playback keep working,
  and the audio device stays open so echo cancellation is unaffected. When
  microphone permission is off the button is disabled with a tooltip
  pointing to Settings (honest, not a no-op). New `POST
  /api/v1/conversation/microphone`, `MicrophoneMuted` event, and
  `microphone_available` / `microphone_muted` fields on the runtime
  snapshot; interrupting a reply lives solely on the ⏹ Stop button now.
- `eva.core.proc` — a tiny shared home for the no-console-window subprocess
  kwargs.

**Changed**
- README and `docs/INSTALLATION.md` now split running the server into two
  clearly-labelled workflows: **Development** (`eva serve` → Ctrl+C) and
  **Background/production** (`eva start` / `stop` / `restart` / `status`).

### 2026-07-12 — M5.6: Final hardening, UX & production readiness

The last M5 milestone: everything M5 promised now behaves like a finished
product — conversations can be continued, shutdown is bounded and clean,
downloads are integrity-verified, and the remaining trust boundaries are
closed. No new capabilities; M6 (desktop) starts from here.

**Fixed**
- `eva serve` Ctrl+C no longer hangs while a web UI tab is open: uvicorn
  ran with an unbounded graceful-shutdown wait, and the UI keeps a
  WebSocket connected for its whole lifetime — shutdown now runs with
  `timeout_graceful_shutdown=5`, so exit is bounded (≤ ~5 s worst case,
  immediate when idle) and always traceback-free.
- Microphone permission OFF wedged every typed turn in the "speaking"
  state forever: audio startup was skipped entirely, so nothing drained
  the playback queue. Mic-off now opens a playback-ONLY stream (the input
  device is never touched — the permission means what it says) and typed
  conversations speak normally (`DuplexAudioStream.start(playback_only=)`).
- Non-English TTS pronunciation: the conversation language was never
  passed to Kokoro, so every reply was phonemized as US English — Spanish
  text through an English G2P is why it sounded wrong. The TTS port now
  carries `language`, and the Kokoro adapter maps it to the matching
  espeak phonemizer voice (`es`, `de`, `fi`, `sv`, …).
- Models page layout: buttons and long model ids overflowed their cards
  (grid items default to `min-width:auto`); cards now clamp and wrap
  (`min-width: 0`, `overflow-wrap`, wrapping action rows) — applied
  systemically to all `.grid-2`/`.grid-3` children.
- Stale documentation: model-catalog count corrected to 10 (was "9" in two
  places), an unedited thinking-aloud sentence removed from `HANDOFF.md`,
  milestone naming aligned (M4.5), and `ARCHITECTURE.md`'s ≤1.2 s
  first-audio target now carries the measured ~2.0 s reality and the M7
  lever (WASAPI).

**Added**
- **Continue a conversation** (ChatGPT-style): `POST
  /api/v1/conversation/resume` switches the engine back to any stored
  conversation — same id, context, summary, and title; the next message
  continues it. The Memory page's conversation list gains a primary
  "Continue" button that reopens the conversation on the Conversation
  page. New `MemoryStore.get_conversation()` port method.
- **Graceful process shutdown**: `POST /api/v1/system/shutdown` stops the
  engine then exits uvicorn via a registered hook. `eva stop` uses it
  first and only falls back to terminating the process — on Windows,
  terminate is a hard `TerminateProcess` with zero cleanup, so the API
  call is the only genuinely graceful stop for a background server.
- **Download integrity verification**: `ModelFile` carries the publisher's
  exact `size_bytes` and (where the publisher exposes one — all Hugging
  Face LFS files) `sha256`. Downloads are verified after completion; a
  checksum or size mismatch discards the file and fails loudly. The
  pre-M5.6 hole where a response without `Content-Length` skipped
  verification entirely is closed.
- **WebSocket origin policy** (`eva.server.security`): CORS middleware
  does not apply to WebSocket handshakes, so `/api/v1/ws` validated
  nothing — any website could have read live transcripts. Browser origins
  are now checked against the same localhost-only policy (foreign origins
  rejected with close code 1008; header-less non-browser clients still
  connect).
- **Time-to-first-audio cuts**: Kokoro warm-up synthesis at load (moves
  onnxruntime's first-inference kernel initialization out of the first
  reply, and it runs on the preload worker in parallel with the LLM load —
  free in wall-clock); the sentence chunker's FIRST segment may now end at
  a clause break (comma/semicolon/colon), so "Sure, let me check that."
  starts speaking after "Sure," while the rest synthesizes
  (`first_sentence_min_chars` default 6 → 4 so short openers qualify).
- SQLite thread-safety: both stores share one connection
  (`check_same_thread=False`) reached from orchestrator worker threads and
  API handlers at once — every public store method now holds a shared
  re-entrant lock, making each method one atomic critical section (WAL
  only isolates *separate* connections).
- Composer polish: the "+" menu dismisses on outside-click/Escape and
  each entry is labeled "(coming soon)" up front; attachment chips remain
  honest placeholders pending Vision support.

**Changed**
- `eva serve` uses a programmatic `uvicorn.Server` (required for both the
  bounded shutdown and the exit hook) and prints how to stop it.
- Multilingual reality documented honestly: EVA understands and answers
  in all six registered languages; a *native* voice exists only for
  English and Spanish (Kokoro has none for Finnish/Swedish/Bengali — a
  model gap, not an architecture gap). Automatic language detection and
  per-language TTS engines remain M7+ research (see ROADMAP).

### 2026-07-11 — v0.5 documentation synchronization

A maintenance pass, not a feature milestone: the repository's documentation
now matches the shipped M5.x state.

**Changed**
- Version bumped `0.1.0.dev0` → `0.5.0a1` (`pyproject.toml`,
  `eva.__version__`); development-status classifier raised to Alpha.
- `docs/ROADMAP.md` records M4 integration & validation, M5.1–M5.5, and
  this pass; M6 remains the next milestone.
- `README.md` updated with M5.1–M5.5 highlights and the current run
  commands (`eva start/stop/status/logs`).
- `docs/INSTALLATION.md` gains a "Web UI and background server" section
  and an up-to-date command reference.
- `docs/ARCHITECTURE_DIAGRAMS.md` updated to the M5.5 state: web UI and
  desktop shell no longer marked "not built"; memory/embedding subsystems,
  the M4 routers, static UI hosting, parallel preload, supervised
  recovery, and the process CLI are all reflected.

**Removed**
- Internal working notes moved out of `docs/` into an untracked `.dev/`
  folder; `.gitignore` simplified accordingly. Public docs are now
  `README`, `CHANGELOG`, and `docs/` only.

### 2026-07-06 — M5.5: Stability, lifecycle & performance (ADR-026)

The milestone that makes EVA behave like a real desktop application:
visible parallel startup, clean shutdown, fixed cancellation, owned
background tasks, supervised component recovery, and a process CLI.

**Fixed**
- TTS cancellation race: `_drive_stream` now gives each synthesis stream a
  single owner thread — a barge-in close is queued behind any in-flight
  pull (never `ValueError: generator already executing`), close runs even
  if the awaiting task is cancelled, and Kokoro's per-stream event loop is
  only ever touched from its creating thread. Kokoro cleanup hardened
  (guarded aclose/shutdown_asyncgens/close; `run_until_complete` provably
  never runs on a running loop).
- `eva serve` Ctrl+C: ordered, exception-proof engine teardown — no
  tracebacks.

**Added**
- Parallel preload with progress: LLM→ASR stay GPU-ordered (ADR-015), TTS +
  embedding load concurrently on CPU threads; new
  `ComponentLoadStarted/Finished` events drive a live startup checklist in
  the web UI (header button narrates the current component; Dashboard shows
  per-component ✓ + seconds).
- `tts.lazy_load` setting: skip TTS at startup, load on first spoken reply
  (voices API loads on demand).
- `eva.core.tasks.TaskManager`: named, owned background tasks with
  one-call cancel-all/await-all; adopted by the server (downloads) and
  orchestrator (barge-in measurements, recoveries).
- Supervised component recovery: an ASR crash costs one turn, a TTS crash
  one sentence — the engine reloads the component in the background
  (cooldown-guarded); a WebSocket disconnect never affects the engine
  (regression-tested).
- Process lifecycle CLI: `eva start` / `stop` / `restart` / `status` /
  `logs` — PID-file management over `eva serve` with graceful termination
  and stale-PID detection.
- Composer: ⏹ Stop button beside mic/send while the assistant is
  thinking/speaking (moved out of the page header); mic button verified
  (start engine when stopped, interrupt when speaking).

**Tests** — stream-ownership cancellation (close-during-pull), preload
progress/ordering/lazy/failure (4), component recovery incl. cooldown (3),
WS-disconnect resilience, service lifecycle (11), composer Stop button (2).

### 2026-07-06 — M5.4: Final integration, UX polish & production readiness

**Fixed — long-term memory finally works end-to-end (ADR-020 Amendment 2)**
- Root cause 1: nothing in the live pipeline ever embedded new turns (only
  the benchmark called `store_embedding`), so semantic retrieval always
  scanned an empty set. The orchestrator now embeds both sides of every
  exchange at write time.
- Root cause 2: without the embedding model installed, `ContextBuilder`
  returned NO memories at all. New keyword fallback (per-salient-word FTS
  search, merged) makes recall degrade gracefully instead of vanishing.
- Acceptance case pinned: "My nickname is Fahad" → new conversation →
  "What's my nickname?" → Fahad.
- Speech-filter regression fixed: a bare `***` run could leave a lone
  spoken asterisk (emphasis regex treated it as *-wrapped-*); content may
  no longer itself be a marker (CommonMark-consistent).

**Added**
- Conversation titles (M5.4 §2): auto-generated by the LLM after the first
  exchange (16-token generation masked by TTS playback), editable via
  `PATCH /memory/conversations/{id}`, `eva memory rename`, and inline ✎ in
  the Memory page; stored permanently; export/import round-trips them.
- Permissions regrouped (ADR-025 amendment): General / Files / Devices /
  Tools / Privacy with clearer toggles, three of them now genuinely
  enforced — system-info prompt gating, `devices.microphone` (off =
  typed-chat-only assistant), `privacy.remember_conversations` (off =
  nothing stored; replaces the dead `conversation.memory_enabled` flag).
  Settings schema v2 with in-memory migration of v1 documents. SchemaForm
  renders nested groups (one-level $ref resolution).
- Memory page UX: per-conversation Export, Import button, titles column
  with inline rename, "Search memories" + clearer placeholder, Context
  Inspector moved above the list with a real explanation.
- Conversation UX: sticky always-visible composer (transcript scrolls
  independently), animated thinking indicator before the first token,
  functional mic button (starts engine / interrupts), "Vision support
  coming soon" phrasing for attachments, "Online (coming soon)" mode label.

**Removed (backend review)**
- Dead `conversation.memory_enabled` setting (migrated) and the
  never-called `effective_system_prompt()` helper.

### 2026-07-06 — M5.3: Final UX & capability polish

**Fixed**
- Markdown-to-TTS hardened (the "asterisk asterisk Generate" leak): the
  speech filter now decodes HTML entities, unwraps nested emphasis to a
  fixpoint, handles intraword underscores per CommonMark
  (`file_name_here` survives), and — the actual bug — scrubs *unpaired*
  markers left when the sentence chunker splits inside an emphasis span.
  Contract: formatting characters are never spoken, paired or not.
  (+16 adversarial tests.)

**Added**
- `PermissionsSettings` (ADR-025): 15 toggles (date/time, timezone, locale,
  CPU, GPU, RAM, OS, internet, local files, camera, clipboard, browser,
  shell, Python, plugins). Read-only facts default on; acting capabilities
  default off and are the consent contract for future providers. Renders
  automatically in the Settings UI (schema-driven, ADR-009).
- System Information provider (`eva.conversation.system_info`): permission-
  gated local facts (fresh date/time each turn; cached hardware detection)
  injected into the prompt — "what time is it?" / "what GPU do I have?"
  now get real answers; a denied permission is attributed to the user's
  settings, never to permanent inability.
- Typed conversation: `POST /conversation/say` → `Orchestrator.submit_text()`
  — same event queue and turn pipeline as speech, minus ASR; replies stream
  and speak normally. `engine/start` now yields once so the orchestrator
  loop is bound before "started" is reported.
- ChatGPT-style composer on the Conversation page: Enter/Shift+Enter,
  + menu (image/document/screenshot placeholders — "not available in this
  build"), drag-and-drop and paste producing removable placeholder chips,
  live mic-state indicator, disabled-with-guidance when the engine is
  stopped.
- Offline/Online mode selector beside the engine controls (Online is a
  disabled placeholder for future providers).
- Empty-state guidance: Memory page explains how conversations get there;
  export/delete-all disabled (with tooltip) when there is nothing to act on;
  Conversation empty state adapts to engine state.

**Tests** — orchestrator text-turn (full pipeline, no ASR, supersede
semantics), `/conversation/say` (accept/409/422), system-info gating +
prompt integration (11), Composer (8), markdown hardening (16).

### 2026-07-06 — M5.2: Conversational intelligence & prompt engineering

Real-conversation testing showed the pipeline worked but the *conversation*
didn't: fragments ("with rows and columns.") were treated as new requests,
the assistant said "I cannot process images" (permanently) and "I am not a
spreadsheet" (unhelpfully), personas sounded identical, and the name got
repeated. Root cause was prompt engineering, not context selection — the
20-turn history window already contained everything needed (ADR-021
Amendment 3).

**Changed**
- System-prompt hierarchy rebuilt (`context_builder.py`): one-sentence
  identity (name used only when asked) → shared conversation guidance
  (fragments/pronouns continue the topic; user's goal over
  self-description; anything expressible in text can be produced;
  ambiguity → helpful assumption or one short question) → capability
  honesty ("not enabled in this build", never "impossible") → persona
  style → language/profile. Conversation summary now precedes retrieved
  memories; technical backend facts moved to the last (least salient)
  section.
- Memory block reframed: "You remember these things … use them naturally,
  don't announce that you are recalling them" (was recital-inducing
  "Potentially relevant earlier context:").
- All six built-in persona prompts rewritten from one-liners into
  substantial, mutually distinct style instructions; new **teacher**
  persona (analogies, step-by-step, checks understanding).

**Validated live against the real model** — all previously-failing
scenarios now pass: fragment extends the table; "how tall is it?" resolves
the pronoun; image question gets a build-scoped answer; "act as a
spreadsheet" computes the sum; ordinary replies never name-drop; minimal
vs teacher personas are unmistakably different.

**Tests** — new `tests/test_conversation_quality.py` (16): prompt
hierarchy/order, identity-appears-once, continuity/helpfulness/capability
guidance, fragment+pronoun antecedents in the message list, 20-turn
window, memory-block ordering + phrasing, persona pairwise distinctness.

**Docs** — ADR-021 Amendment 3; MANUAL_TESTING §15 (conversational
evaluation: continuity, pronouns, helpfulness, capability messaging,
identity, personas, memory naturalness, long conversations, ambiguity).

### 2026-07-05 — M5.1: Markdown presentation layer + review fixes

A senior review pass over M5, plus the fix for a UX bug found in manual
testing: the UI showed raw Markdown and the TTS spoke formatting characters.

**Added — Markdown presentation layer (ADR-024)**
- `eva/conversation/markdown.py`: `MarkdownSpeechFilter` converts Markdown
  to speakable text at the *only* LLM→TTS boundary (orchestrator speak
  worker). Stateful: code-fence suppression carries across sentence
  segments (a fence's ``` markers arrive in different segments under
  streaming). Formatting markers removed, links→text, tables→comma-joined
  cells, fenced code content skipped. Storage, events, API, export, memory,
  and summaries keep raw Markdown canonical — verified by a new orchestrator
  test asserting the stored/emitted reply keeps `**`/`` ` `` while the
  spoken text does not.
- Web UI renders assistant messages with `react-markdown` + `remark-gfm`
  (bold/italic/headings/inline+fenced code/blockquotes/lists/tables/links);
  raw HTML disabled; fenced blocks get a Copy button. User messages stay
  plain text.
- Tests: `tests/test_markdown_speech.py` (32 cases incl. malformed input),
  `web/src/components/Markdown.test.tsx` (12 cases incl. HTML-injection
  guard).

**Fixed (review findings)**
- WebSocket resilience: `EngineStarted`/`EngineStopped` and post-reconnect
  snapshots now invalidate REST caches (were only picked up on a 5 s poll);
  `stopWebSocket()` detaches handlers before closing so a deliberate stop
  can't schedule a zombie reconnect (StrictMode-safe).
- Conversation import no longer races the history refetch (refetch → reseed,
  in order); transcript keys can't collide.
- User-profile import validates the file shape and reports per-item
  failures instead of silently continuing.
- `postBinary` parses the standard `{detail, error_type}` error shape like
  every other call (shared `throwApiError`).
- Settings section-switch with unsaved changes uses `ConfirmDialog`, not
  `window.confirm`.
- Shared `downloadJson()` replaces three copies of blob-download code.
- Accessibility: `aria-busy` on voice-preview buttons, `aria-readonly` +
  explanation on the disabled persona-id field.

### 2026-07-05 — M5: Web UI & Desktop Shell

The first full consumer of the platform API (ADR-017): a production-quality
React + TypeScript web UI, plus a minimal `pywebview` desktop shell landing
a milestone early (ADR-023).

**Added**
- `web/`: React 18 + TypeScript (strict) + Vite frontend. TanStack Query for
  REST, one zustand store for the WebSocket event stream, react-router,
  hand-rolled accessible components (native `<dialog>`, ARIA), CSS-custom-
  property theming (dark/light/system, driven by `settings.ui.theme`).
- Ten pages: Dashboard, Conversation, Memory, Personas, Users, Models,
  Voices, Settings, Diagnostics, Plugins — one per M5 part, each a pure
  client of the existing REST/WebSocket API (no backend logic duplicated).
- `Settings` page is fully schema-driven (ADR-009): a `SchemaForm` component
  renders every section/field/bound/description from `GET /settings/schema`
  — nothing hardcoded.
- `src/eva/server/static.py` (ADR-023): serves the built UI as an SPA at `/`
  when a build exists (env override → packaged dir → `web/dist`); the API
  is byte-for-byte unchanged when no build is present.
- `src/eva/desktop.py` (`eva-desktop`, optional `[desktop]` extra): starts
  the same FastAPI app on a background thread and opens one native
  `pywebview` window at it — no tray/hotkey/supervision/installer (M6).
- `eva serve --open`: opens the built UI in the default browser.
- ADR-023 (web UI architecture and hosting).
- `docs/MANUAL_TESTING.md` §14: step-by-step validation for every page.
- CI: a Node job (`npm ci && lint && build && test`) alongside the
  existing Python job.

**Testing**
- Frontend: 26 vitest tests (WebSocket store reducers including epoch-
  discipline drops, `SchemaForm` against a real captured schema fixture,
  API client error handling), ESLint clean, `tsc -b` clean, production
  build verified.
- Backend: new `tests/test_server_static.py` (SPA mount/fallback/path-
  escape safety) and `tests/test_desktop.py` (free-port allocation, health
  polling, window launch — `pywebview` mocked since it's an optional
  extra). Full existing suite stays green.
- Manual: built UI served by the real backend against the real installed
  models (`qwen3.5-4b-instruct-q4_k_m`, Kokoro) — engine start, live
  dashboard, settings round-trip, voice preview decode, model catalog,
  memory browsing, and context-preview all verified end-to-end.

### 2026-07-05 — Critical fix: multiple system messages crashed real conversations

Real-hardware testing (after the integration pass below) found `eva run`
failing on the first turn with `ValueError: System message must be at the
beginning.` from llama.cpp's Qwen chat template. Root cause: `ContextBuilder`
emitted identity, technical facts, retrieved memories, and the conversation
summary as up to four separate `system`-role messages — every chat template
(Qwen, Llama, Mistral) requires exactly one, first. Every M4/integration-pass
unit test used mocked messages and never caught this because none exercised
a real chat-template engine.

**Fixed**
- `ContextBuilder` now merges identity, persona, language, profile
  preferences, technical facts, retrieved memories, and the summary into
  **one** system message, always `messages[0]`; no other message may be
  `system` (ADR-021 Amendment 2).
- Added `eva.llm.base.validate_chat_messages()` — a model-agnostic guard
  (no Qwen-specific logic) enforcing "one system message, first, then
  strict user/assistant alternation," called on every `ContextBuilder.build()`.
- Added `ContextBuilder._normalize_alternation()` to merge any adjacent
  same-speaker turns from storage (e.g. a malformed import, a dangling
  unanswered turn) before validation, so malformed history degrades
  gracefully instead of crashing the turn.
- New `tests/test_llm_chat_validation.py`; `tests/test_context_builder.py`
  gained alternation-normalization and single-system-message tests covering
  the exact memory+summary+history combination that triggered the failure.

### 2026-07-05 — M4 Integration & Validation Pass

Manual testing after M4 shipped found that its subsystems, while fully
built and tested, weren't actually reachable through the runtime: the
assistant introduced itself using the underlying LLM's identity, personas
and user profiles had no CLI, and the active persona/profile/voice weren't
visible anywhere at runtime. This pass closes those gaps without changing
any of M4's underlying design.

**Fixed**
- Assistant no longer leaks the underlying LLM's identity — a fixed
  identity preamble in `ContextBuilder` establishes "Edge Voice Assistant"
  regardless of persona; a separate technical-facts system message lets it
  answer honestly *only* when explicitly asked a technical question (ADR-021
  amendment).
- `settings.conversation.active_profile_id` is now actually written when a
  profile is activated (API and CLI) — previously dead, always-stale data.

**Added**
- CLI parity for every M4 capability: `eva personas` (list/show/create/
  delete/use), `eva users` (list/show/create/edit/activate/delete), `eva
  voices` (list/preview/use), `eva memory` (stats/list/show/search/forget/
  pin/favorite/archive/delete-conversation/merge/export/import/delete-all/
  summarize), `eva profile` (active-user-profile shortcut), and `eva run
  --persona` for one-session overrides.
- Startup banner (`eva run`) and `eva serve` now print the active persona,
  user profile, voice, and memory stats. `RuntimeSnapshot` gained
  `active_persona_id`, `active_profile_id`, `active_voice`.
- [`docs/MANUAL_TESTING.md`](docs/development/MANUAL_TESTING.md): step-by-step
  end-to-end validation guide covering every M4 acceptance item.

### 2026-07-05 — M4: Memory, Personalization & Intelligence

A large new subsystem: persistent conversation memory, semantic search,
deterministic context composition, personas, user profiles, and voice
metadata — the shift from "conversational assistant" to "personal
assistant" the milestone brief asked for. Four new ADRs document the
architecture decisions (docs-first, per instruction) before any of this was
implemented; one of them (ADR-020) was amended mid-milestone after a real
benchmark run exposed a design assumption that didn't hold up.

**Added**
- `eva/memory/` subsystem (ADR-019): `MemoryStore` + `UserProfileStore`
  ports, `SQLiteMemoryStore`/`SQLiteUserProfileStore` adapter sharing one
  connection, one database file (`conversations_dir/memory.db`, WAL mode,
  numbered migrations, FTS5 full-text search with a `LIKE` fallback when
  FTS5 isn't compiled into the platform's SQLite). Schema: `conversations`,
  `turns` (speaker-granular, JSON metadata column reserved for future
  attachments), `embeddings`, `summaries`, `user_profiles`.
- `eva/embedding/` subsystem (ADR-020, and an ADR-010 amendment permitting
  this one capability-on-capability dependency): `EmbeddingProvider` port,
  `OnnxEmbeddingProvider` running `all-MiniLM-L6-v2` via `onnxruntime` +
  `tokenizers` (no PyTorch — ADR-012 stays intact). New `kind="embedding"`
  model-catalog entry, downloaded/verified through the existing
  `ModelManager` — no new install mechanism.
- Semantic retrieval: `NumpyMemoryRetriever` — brute-force cosine similarity
  (no vector-database dependency), blended with recency decay and
  pinned/favorite importance boosting. Searches across every conversation,
  not just the active one (recalling *past* sessions is the point of
  persistent memory). Bounded by a new `retrieval_scan_limit` setting
  (default 2000 candidates) so latency stays flat regardless of how much
  history has accumulated — confirmed by real measurement, see Benchmarks.
- `ContextBuilder` (ADR-021): deterministic prompt composition — persona +
  language + user-profile preferences → relevant memories → latest
  conversation summary → recent-turn window → current utterance. Every
  build returns a `ContextTrace` (what was retrieved, scores, what was
  trimmed for budget) for inspection without spending a generation on it.
  Replaces the old in-process `ConversationHistory` entirely.
- Personas (ADR-022): `eva/conversation/personas.py`, mirroring the existing
  language-profile registry pattern. Six built-ins (Default, Professional,
  Friendly, Technical, Minimal, Creative); custom personas persist in
  `settings.json` (configuration, not conversation data) and register
  alongside the built-ins at startup.
- User profiles (ADR-022): nickname, preferred language/voice/model,
  conversation style, units, timezone — SQLite-backed (not settings-based),
  designed to extend to multiple users without redesign. Named "user
  profile" throughout, deliberately distinct from the pre-existing
  hardware/model "profile" concept (`eva profiles`, `Settings.profile`).
- Voices (ADR-022): `eva/tts/voices.py` — a registry over each TTS engine's
  existing `voices()` capability discovery, enriched with best-effort
  metadata (Kokoro's `{lang}{gender}_{name}` id convention parsed for
  display name/language/gender; unrecognized ids fall back to the bare id).
  Preview reuses the already-loaded engine's `synthesize()` — no new
  synthesis path.
- `LLMSummarizer` (ADR-019 §9): reuses the existing `LLMEngine` port to
  summarize a conversation's turn range — no new ML dependency. Summaries
  are additive; originals are never deleted.
- Retention policy (`eva/memory/retention.py`): age-based and
  per-conversation turn-count caps, both settings-driven, both skip pinned
  turns.
- `RuntimeSnapshot` gains `memory_enabled`, `memory_turn_count`,
  `memory_db_size_bytes`, `memory_embedding_count`, `last_retrieval_ms`,
  `last_retrieval_score_top1` — additive, same pattern as M3's diagnostics
  fields.
- Four new FastAPI routers, all ADR-017-compliant and additive to the
  existing API: `/api/v1/memory` (search/forget/pin/favorite/archive/
  merge/export/import/summarize/stats/context-preview), `/api/v1/personas`,
  `/api/v1/users`, `/api/v1/voices`. New `MemoryStoreError`/
  `MemoryNotFoundError` in the error hierarchy, mapped to HTTP 500/404.
- New base dependencies: `onnxruntime`, `tokenizers` (both universal
  wheels, no compiler required — ADR-013's preferred pattern).

**Fixed (found by measurement, not inspection)**
- An N+1 query pattern in `NumpyMemoryRetriever`: `MemoryStore.get_turn()`
  was called once per *candidate* embedding, not once per *result* —
  `MemoryStore.get_turns()` (bulk fetch) replaced it.
- `ContextBuilder` originally scoped semantic retrieval to the active
  conversation only, which doesn't actually recall *past* conversations —
  the stated point of persistent memory (ADR-020 amendment). Now searches
  globally by default.
- `MemoryStore.embeddings_for()`'s `limit` parameter originally ordered by
  `created_at` (unindexed), which forced SQLite to fully sort every
  candidate before the limit could apply. Reordered to `embeddings.turn_id`
  (that table's own primary key, already indexed, monotonic with insertion
  order) — SQLite's planner can now stop early instead of sorting.

**Benchmarks** (`eva.benchmark.memory.run_memory_benchmark`, real
measurements, many-conversation realistic distribution, RTX 3060 Laptop
reference machine)

| Total turns | Keyword search (FTS) | Semantic retrieval | Context composition |
|---|---|---|---|
| 100 | 0.67 ms | 2.08 ms | 2.54 ms |
| 1,000 | 2.77 ms | 28.24 ms | 28.95 ms |
| 5,000 | 10.64 ms | 59.16 ms | 60.83 ms |
| 20,000 | 39.67 ms | 59.02 ms | 60.91 ms |
| 50,000 | 101.09 ms | 60.54 ms | 60.84 ms |

Semantic retrieval and context composition plateau once total history
exceeds the 2000-candidate scan limit — flat latency regardless of years of
accumulated history. Keyword (FTS) search still scales with total turns;
acceptable since it's a deliberate, user-initiated search action, not
something in the live conversation turn's critical path.

**Not implemented (documented, not silently dropped)**
- CLI parity (`eva memory ...`, `eva user ...`) — the milestone asked for
  API exposure ("No UI yet"), not CLI commands; `cli.py` is already flagged
  as oversized technical debt. Candidate for M5 or an early fast-follow.
- Real encryption-at-rest — `MemorySettings.encrypt_at_rest` exists as a
  documented, honestly-inert flag; the `MemoryStore` port means a future
  `SQLCipherMemoryStore` adapter is a drop-in swap when a compiled
  dependency for it is explicitly wanted.

**Tests**
- +171 tests (462 total): SQLite schema/migrations/CRUD/search/management-
  verbs/corruption-recovery/concurrent-access/long-conversation, ONNX
  embedding provider (mocked tokenizer/session), semantic retrieval
  accuracy on synthetic vectors with known nearest neighbors, retention
  policy, context builder composition/trace/budget-trimming, personas,
  voice-id parsing, summarizer, and all four new API routers via FastAPI's
  `TestClient`.

### 2026-07-04 — M3: Natural Voice Conversation

A latency/interruption-quality milestone, not a feature milestone. Pipeline
inspection (see `docs/adr/ADR-018-tts-streaming-synthesis.md`) found the
~0.9-2.0 s time-to-first-audio was dominated by Kokoro synthesizing an entire
sentence before any audio reached the speaker — the same call was also the
largest gap in barge-in responsiveness, since it gave the pipeline no
cancellation checkpoint mid-synthesis.

**Added**
- ADR-018 + `TTSEngine.synthesize_stream()`: an additive, non-abstract port
  method (default: one chunk via `synthesize()`, so every existing adapter is
  unaffected). `KokoroTTS` overrides it via kokoro-onnx's native
  `create_stream()`, bridging its async generator to a dedicated event loop
  per call. The orchestrator's `speak_worker` now plays audio chunk-by-chunk,
  checking turn-epoch staleness between chunks — closing the single largest
  gap in "interruption while TTS is generating."
- `conversation.first_sentence_min_chars` setting (default 6, vs. 12 for
  later sentences): `SentenceChunker` gains an optional `first_chunk_min_chars`
  override so the first sentence of a turn is spoken sooner.
- `BargeInLatencyMeasured` event: detected-to-silent latency for every
  barge-in, measured fire-and-forget so the measurement itself never delays
  handling the next event (e.g. a second rapid interruption).
- `SpeechFinished` event (defined since M2, never published) now emitted when
  an utterance ends.
- Bounded, backpressured token/sentence queues in the orchestrator (real
  blocking `put()`/`run_coroutine_threadsafe` backpressure, not `put_nowait` +
  `QueueFull`) — no unnecessary buffering, no crash under a pathological
  long reply or a stalled consumer.
- `RuntimeSnapshot` gains `token_queue_depth`, `sentence_queue_depth`,
  `playback_queued_seconds`, `barge_in_count`, `last_barge_in_latency_ms` —
  additive fields, no new API endpoints (ADR-017), consumable by the future
  desktop/web UI's diagnostics page today.
- `eva bench` reports a real TTFA breakdown (`asr_ms`/`ttft_ms`/
  `first_chunk_ms`/`ttfa_ms`) measured through the same `synthesize_stream()`
  path the live pipeline uses, not a full-sentence-blocking estimate.
- Ctrl+C now exits cleanly at every stage of `eva run` — model loading, audio
  startup, and an active conversation all funnel through one try/finally that
  always calls `assistant.stop()`; every other CLI command gets a top-level
  backstop in `main()` (exit code 130, no traceback).

**Tests**
- +27 tests (291 total): TTS streaming (ABC default fallback, Kokoro
  multi-chunk streaming, early-stop cleanup simulating barge-in, error
  wrapping), first-chunk chunking threshold, playback chunk-boundary gap
  regression (with a contrast test proving the old per-chunk-flush behavior
  *would* have gapped), bounded-queue backpressure (including a tight-bounds/
  short-timeout crash guard), rapid double-barge-in, a 20-consecutive-
  interruption stress test plus a zero-delay-burst variant, benchmark TTFA
  breakdown, diagnostics field extensions, and CLI/voice-loop Ctrl+C handling
  at every stage.

**Deferred (documented, not implemented)**
- Speculative LLM generation on unconfirmed partial transcripts: would cut
  TTFA further but adds a second speculative-cancellation path at the same
  time this milestone hardens the existing one — worse risk/reward during a
  hardening pass. Candidate for M4+.
- ASR remains fully blocking per utterance (CTranslate2 has no per-token
  abort hook) — an accepted, bounded limitation (typically 200-400 ms),
  unchanged by this milestone.

**Not yet exit-tested**
- The literal "<150 ms audible stop" and "20 consecutive real-mic
  interruptions" targets need a real microphone/speaker and a stopwatch or
  audio-level probe on the reference machine (RTX 3060 Laptop, Ryzen 9
  5900HX) — not reproducible in this development environment. The automated
  stress tests validate the cancellation *mechanism* (epoch correctness, no
  leaked tasks, no crashes) under adversarial timing with fake engines, not
  physical audio latency.

### 2026-07-04 — CI fix: import order + pre-commit hooks

**Fixed (release blocker)**
- GitHub Actions failed lint with `I001` on `tests/test_language.py` and
  `tests/test_server_engine_and_conversation.py`. Root cause: adding
  `tests/__init__.py` (the earlier `ModuleNotFoundError` fix) changed how
  ruff's import sorter classifies `tests.*` imports as first-party, and the
  existing import order in those two files no longer matched. Fixed with
  `ruff check --fix` — pure import reordering, no functional change.
  Verified with a completely fresh `.ruff_cache` and a clean virtual
  environment: `ruff check`, `ruff format --check`, `mypy` (both platform
  targets), and the full 264-test suite all pass with the exact CI commands.

**Added**
- Pre-commit hooks (`.pre-commit-config.yaml`): trailing-whitespace,
  end-of-file-fixer, mixed-line-ending, check-yaml/toml, merge-conflict and
  large-file guards, and `ruff check --fix` + `ruff format` on every commit
  (ruff pinned to the exact version CI uses); `mypy` (strict) on every push.
  Documented in `docs/DEVELOPMENT.md`, including the one real caveat: the
  mypy hook runs against whatever's on `PATH`, so it requires the project's
  virtual environment to be active.

### 2026-07-04 — M2.6: Platform API & UI backend

**Added**
- FastAPI platform API (ADR-017): versioned REST under `/api/v1` plus one
  WebSocket event stream. `eva serve` runs it; the CLI is now one client of
  the same engine services the server exposes (Part 10 — no duplicated logic).
- `eva/server/`: app factory (localhost-only CORS, uniform `EvaError` → HTTP
  status mapping, OpenAPI/Swagger UI generated automatically), `ServerState`
  (the single engine-lifecycle owner — explicit `POST /engine/start`, never
  an implicit side effect of the server booting), and one router per concern:
  settings, models, diagnostics, plugins, conversation, engine, system.
- WebSocket (`/api/v1/ws`): forwards every existing engine event
  (transcripts, LLM tokens/sentences, TTS/playback, state transitions, turn
  lifecycle) plus new `ModelDownloadProgress/Completed/Failed` and
  `EngineStarted/Stopped` events; sends an initial `snapshot` so clients never
  need to poll before their first live event. `EventBus` now keeps bounded
  history for reconnects/diagnostics.
- Settings API: GET/PUT/PATCH/validate/reset + JSON Schema, all backed by a
  new shared `eva.config.service` module (also used by the new `eva config
  show|schema|reset` CLI group).
- Model manager API: list/info/download (background, progress via WebSocket)/
  remove/activate — the full `describe()` model card exposed over HTTP.
- Diagnostics API: `RuntimeSnapshot` with and without a running engine
  (`snapshot_idle` for the "server up, engine not started" state).
- Plugin API (`eva/plugins/`, ADR-011 backend): manifest schema + a genuinely
  functional `PluginManager` using standard entry points (group
  `eva.plugins`) — discover/enable/disable/reload, empty by default until a
  plugin package exists.
- Conversation API: history, current turn, interrupt/cancel (new
  `Orchestrator.interrupt()` — barge-in reachable without a microphone; new
  `TurnCancelled` reason `"manual"`), clear, export/import (new
  `ConversationHistory.turns`/`load_turns`).
- `docs/API.md` (endpoint map + WebSocket protocol) and ADR-017.
- 69 new tests (264 total): every router, the WebSocket stream (including
  disconnect/unsubscribe and multi-client fan-out), the plugin manager against
  fake entry points, the settings service, and full engine start/stop/interrupt/
  export/import cycles against a fake engine — plus a real end-to-end check
  against the installed Qwen3.5/faster-whisper/Kokoro models on reference
  hardware (LLM/ASR on CUDA, TTS on CPU, matching the M2.5 startup banner).
- Verified in a clean virtual environment (standing release gate): base
  install includes FastAPI/uvicorn/websockets with no compiler required;
  `eva serve` runs as a real subprocess answering HTTP and OpenAPI requests.

### 2026-07-04 — M2.5: Production hardening

**Fixed (release blockers)**
- **CI failed on every run because `src/eva/models/` was never committed**: the
  unanchored `.gitignore` pattern `models/` (meant for downloaded weights) also
  matched the source package. Runtime-artifact ignores are now anchored to the
  repo root, and a package-integrity test imports every `eva` module so a
  missing package can never pass CI again. GitHub Actions bumped to
  checkout@v5 / setup-python@v6 (Node deprecation warnings).
- **Inconsistent behavior across restarts** (different model selected, changed
  barge-in feel) — root-caused to unpersisted configuration, silent
  order-dependent device placement, and zero startup visibility; fixed
  architecturally (ADR-015), not by tuning thresholds.

**Added**
- Persistent configuration: first run resolves the active preset against the
  detected hardware tier and writes `settings.json`; model selection is stable
  across restarts and releases, with a pinning regression test.
- Model presets (ADR-015): Balanced / Fast / High Accuracy / Low Memory /
  Developer as registry data per hardware tier; `eva profiles list|set`;
  manual `eva models use <id>` persists and flips the profile to `custom`.
- Startup banner: profile, hardware tier, all four active models (LLM/ASR/
  TTS/VAD), the device each engine actually landed on, and the language.
- Deterministic engine load order (LLM → ASR → TTS): the LLM owns the GPU;
  engine ports expose the `device` actually used.
- Multilingual foundation (ADR-016): language registry with per-language ASR
  hints, prompt notes, and voice preferences; wired through the orchestrator;
  English, Finnish, Swedish, Bengali (tested) plus German and Spanish;
  graceful voice fallback when TTS lacks a native voice.
- Model manager as UI backend: `describe()` full model card (name, version,
  provider, license, languages, context length, VRAM/RAM, quantization, disk
  size, install state, update placeholder, active flag, hardware
  compatibility); `eva models info <id>`; provider/version metadata on every
  catalog entry.
- Developer diagnostics API (`eva.metrics.diagnostics`): JSON-serializable
  runtime snapshot — active models and devices, pipeline state, turn epoch,
  playback/VAD levels, queue depths, dropped frames, CPU/RAM/GPU/VRAM usage,
  last-turn latency metrics (TTFT/TTFA/tokens-per-s), and recent events (the
  bus now keeps a bounded history).
- Configuration system audit: every settings field now carries a description
  (schema-enforced by test); previously hidden defaults promoted to settings
  (`tts.model`, `audio.fade_out_ms`, sentence-chunker bounds,
  `conversation.language`).

**Changed**
- `run_probe` made public (shared by hardware detection and diagnostics);
  the hidden TTS-model mapping in the engine assembly was replaced by the
  `tts.model` setting.

**Tests**
- +37 tests (195 total): package integrity, presets (including preset↔catalog
  consistency), configuration persistence and stability pinning, language
  resolution for en/fi/sv/bn, diagnostics snapshots, model cards and
  compatibility flags, settings-documentation enforcement.

### 2026-07-04 — Guided first-run onboarding

**Added**
- Interactive setup wizard (`eva/onboarding.py`): on `eva run`, if the system
  is not fully set up, EVA explains what will happen (detected hardware,
  recommended runtime, required models with sizes and a time estimate), asks for
  one confirmation, then installs the runtime, downloads models, verifies, and
  starts the assistant — with step-by-step progress. No documentation required
  (ADR-014).
- `eva first-run` command: runs the wizard directly; `--setup-only` finishes
  setup without starting; `--yes` auto-confirms.
- `eva run --yes` for non-interactive/automated first runs.
- Persisted `SetupState` (`config/setup_state.json`) for first-time-vs-repair
  messaging and future config migration; the authoritative readiness gate
  remains the real installed artifacts.
- `download_mb_hint` on catalog entries so the wizard shows honest sizes for
  engine-managed models (e.g. Faster Whisper).

**Changed**
- `eva doctor` and the `run`/`bench` preflight now share one `check_readiness`
  implementation with the wizard (no duplicated readiness logic).
- `eva run` no longer just prints commands when setup is incomplete — it guides
  the user through it. Failures are reported in friendly language; tracebacks
  are never shown to end users.

**Preserved**
- `eva setup`, `eva doctor`, `eva models`, `eva diagnose` remain first-class
  developer tools; the wizard reuses them rather than duplicating logic.

**Tests**
- +16 tests (158 total): onboarding readiness, plan + estimates,
  confirm/decline, non-interactive blocking, full-run step execution, friendly
  failure, and state persistence — all hermetic (no network, models, or audio).

### 2026-07-04 — M2 packaging fix: installable from a clean checkout

**Fixed (release blocker)**
- Declared the ML runtimes that were used but missing from `pyproject.toml`.
  `faster-whisper` and `kokoro-onnx` (both ship universal PyPI wheels) are now
  base dependencies, so `pip install -e "."` yields a runnable ASR + TTS + audio
  application with no compiler. Previously a clean checkout failed at runtime
  with `No module named 'faster_whisper'` / `'llama_cpp'`.

**Added**
- `eva setup`: detects hardware and installs the `llama-cpp-python` build
  (CPU or CUDA) from the llama.cpp wheel index — the LLM runtime has no PyPI
  wheels, so it cannot be a plain dependency (ADR-013). Supports `--cpu`,
  `--cuda`, `--dry-run`, `--force`.
- `eva doctor`: readiness report listing every runtime and model as
  `ok`/`MISSING` with the exact remedy command.
- `[cpu]` and `[cuda]` optional-dependency extras for manual/reproducible
  installs; the `[cuda]` extra also pulls the NVIDIA cudart/cuBLAS wheels.
- `eva.runtime` module: runtime probing and install-command construction (pure,
  unit-tested).
- Preflight in `eva run` and `eva bench`: both now report missing runtimes and
  models with actionable guidance instead of raising `ModuleNotFoundError`.
- `docs/INSTALLATION.md` (Windows + Linux) and ADR-013.
- 17 new tests (142 total): runtime probing, variant selection, install-command
  construction, CLI `doctor`/`setup`/graceful-preflight behavior, and download
  truncation/resume.
- Established the clean-environment smoke test as a per-milestone release gate.

### 2026-07-04 — M2: Streaming conversational pipeline

**Added**
- Event system (`eva.core.events`): typed, JSON-serializable engine events
  (turn lifecycle, transcripts, LLM tokens/sentences, TTS, state changes) on an
  asyncio event bus with bounded per-subscriber queues and thread-safe publish.
- Turn management (`eva.core.turn`): monotonic turn epochs as the cancellation
  backbone (ADR-006); every pipeline artifact is epoch-tagged and stale work
  aborts at the next boundary.
- Engine ports + registries: `ASREngine`, `LLMEngine` (streaming + per-token
  abort contract), `TTSEngine` (sentence-granular synthesis, voice discovery),
  mirroring the M1 VAD registry (ADR-010).
- Adapters: faster-whisper (CTranslate2, CUDA→CPU fallback, greedy decode
  tuned for short utterances), llama.cpp (GGUF, streaming chat completion,
  abort per token, Windows CUDA DLL resolution), Kokoro via kokoro-onnx
  (torch-free, 24→16 kHz resampling at the adapter boundary) — ADR-012.
- Turn orchestrator (`eva.conversation.orchestrator`): asyncio pipeline —
  LLM producer thread → token consumer → sentence chunker → speak worker;
  barge-in/supersede/shutdown cancellation; partial transcripts from
  segmenter `UtteranceProgress` snapshots; per-turn metrics.
- Punctuation-aware sentence chunker (abbreviation/decimal guards, clause-
  boundary force-split for run-on generations).
- Conversation history with turn windowing (persistence lands in M4).
- Model manager backend: catalog as data (ids, licenses, sizes, VRAM/RAM
  needs, verified download URLs), atomic downloads with progress, install/
  remove/resolve, disk usage; consistency tests keep settings/profiles/catalog
  aligned.
- Default LLM updated to **Qwen3.5-4B** Q4_K_M (ADR-002 amendment).
- CLI: `eva run` (interactive voice loop with live token streaming),
  `eva models list|download|remove`, `eva bench` (reproducible end-to-end
  pipeline benchmark using TTS-generated speech — no microphone needed).
- Per-turn metrics collection (ASR, TTFT, tokens/s, first-sentence TTS, TTFA,
  total) with session summary.
- Dependencies: faster-whisper, kokoro-onnx, llama-cpp-python (CUDA wheel) +
  nvidia CUDA runtime wheels.
- 56 new unit tests (127 total): event bus, turn controller, chunker,
  history, resampler, model manager (truncation detection, resume, failure
  atomicity), and full orchestrator coverage with fake engines (streaming
  order, barge-in cancellation, superseding, repeated interruptions, failure
  paths, partial transcripts, metrics).

**Fixed**
- Model downloads now verify received bytes against Content-Length and resume
  via HTTP Range on retry — a dropped connection previously produced a
  silently truncated model file that failed at load time.

**Benchmarks** (RTX 3060 Laptop 6 GB, Ryzen 9 5900HX; `eva bench`, warm run)
- ASR (faster-whisper small int8, CUDA): 490 ms for 2.9 s of speech
- Time to first token (ASR + LLM prefill): 535 ms
- LLM (Qwen3.5-4B Q4_K_M, full GPU offload): 65 tok/s
- First reply sentence ready: 140 ms after generation start
- First-sentence TTS (Kokoro, CPU): ~1.3 s (RTF ≈ 0.6)
- Estimated time to first audio: ~2.0 s — dominated by first-sentence TTS;
  identified M3/M7 lever: chunked/streamed synthesis of the first segment
  (kokoro-onnx supports incremental synthesis) and/or shorter first segment.
- Model load time (all three engines): ~16 s cold.

### 2026-07-03 — M1: Full-duplex audio core

**Added**
- Canonical audio format: 16 kHz mono int16 in 10 ms frames (`eva.audio.frames`),
  with level metering and float/int conversion helpers.
- `FrameRing`: bounded, drop-oldest frame queue between the audio callback and
  consumer threads, with overflow diagnostics.
- `PlaybackQueue`: frame-granular playback with click-free fade-out (40 ms) —
  the mechanism barge-in uses to silence the assistant instantly.
- `DuplexAudioStream`: one PortAudio stream for capture + playback (single
  clock), real-time-safe callback, measured loop delay reported to the echo
  canceller, per-callback error containment.
- WebRTC APM integration (`WebRtcAudioProcessor`): echo cancellation, noise
  suppression, AGC, high-pass filter; graceful fallback to passthrough when the
  native module is unavailable.
- VAD subsystem (`eva.vad`): `VADEngine` port, Silero adapter (ONNX, no torch),
  and the platform's first component registry (`eva.core.registry.Registry`).
- `SpeechSegmenter`: pure-logic endpointing state machine — 300 ms pre-roll,
  noise gate, mid-utterance pause tolerance, max-utterance safety stop, and
  single-shot barge-in confirmation that keeps the triggering speech for ASR.
- `CapturePipeline` consumer thread (frames → VAD chunks → segmenter events)
  and `AudioSystem` composition root.
- CLI: `eva devices`, `eva listen` (live VAD monitor), `eva echo-test`
  (speaker/microphone echo-suppression measurement with pass/fail verdict).
- Dependencies: numpy, sounddevice, livekit (WebRTC APM), pysilero-vad (<3).
- 48 new unit tests (71 total), including a device-free APM test proving
  >10 dB attenuation of a synthetic echo.

**Verified**
- Full quality gate green (ruff, mypy strict, pytest) on Windows.
- Live duplex run on reference hardware: WebRTC APM active, 0 callback errors,
  no VAD self-triggers during tone playback.

### 2026-07-03 — Architecture review & project identity

- Renamed the project to **Edge Voice Assistant** across the repository
  (folder `edge-voice-assistant`, docs, architecture, roadmap); release
  versioning now targets 1.0.0.
- ADR-010: subsystem packages (`vad/`, `asr/`, `llm/`, `tts/`, `memory/`,
  `tools/`, …) each owning port + registry + adapters, replacing the
  `ports/`/`adapters/` layering; single registry primitive in `core`;
  dependency-direction rule documented.
- ADR-011: plugin SDK — manifest + entry points, narrow `eva.sdk` facade,
  marketplace-ready lifecycle (install/update/enable/disable/remove).
- Hardware profiles redesigned as two layers: detected capability tier →
  goal-oriented presets (Balanced / Fast / High Accuracy / Low Memory /
  Developer / Custom, user-editable).
- Settings surface expanded to the full section list (General, per-subsystem
  model managers, Conversation, Memory, Prompt Templates, Personalities, Audio,
  Hardware, Performance, Plugins, Developer, Diagnostics, Appearance,
  Accessibility, Privacy, Updates).
- Added `docs/DEVELOPMENT.md` (setup, quality gate, architecture rules, coding
  standards, release checklist).

### 2026-07-03 — M0: Project foundation

**Added**
- Installable `eva` package (src layout, `pyproject.toml`, MIT license, typed).
- Settings system: strict pydantic schema (audio, VAD, ASR, LLM, TTS, conversation,
  server, UI, developer sections) with validation bounds, atomic JSON persistence,
  and partial-file merge. VAD defaults carry over the values tuned in the thesis
  prototype.
- Application paths via platformdirs, with `EVA_HOME` override for portable
  installs and test isolation.
- Hardware detection (psutil + `nvidia-smi`/`rocm-smi` probes; degrades to
  CPU-only, never raises) and hardware-profile recommendation
  (`cpu-only` / `gpu-6gb` / `gpu-12gb`).
- Logging: console + rotating file handler, optional JSON line format.
- CLI: `eva diagnose` (system/hardware/profile/configuration/paths report) and
  `eva version`; UTF-8 output enforced on Windows consoles.
- Tooling: ruff (lint + format), mypy strict with pydantic plugin, pytest
  (23 unit tests), CI workflow for Windows + Linux.

**Verified**
- Full quality gate green (lint, format, types, tests).
- `eva diagnose` on reference hardware (RTX 3060 Laptop, 6 GB VRAM) detects the
  GPU and recommends the `gpu-6gb` profile.

### 2026-07-03 — Project inception

- Analyzed the thesis prototype; findings recorded in internal notes.
- Evaluated the current open-weight model landscape (ASR, LLM, TTS, VAD, AEC).
- Defined the system architecture (`docs/ARCHITECTURE.md`), roadmap
  (`docs/ROADMAP.md`), and ADR-001 … ADR-009.
