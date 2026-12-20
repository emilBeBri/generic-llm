"""Model registry: the explicit model axis.

The dict key is the app-facing model identity — what you type after `-m`, what
`--usage` reports, and what `data/prices.json` is keyed by. `wire_id` is the
literal string sent over the wire; the two differ only for namespaced host rows
(`groq:openai/gpt-oss-120b` -> `openai/gpt-oss-120b`).

`provider` is a key into `providers.PROVIDERS` and is the ONLY routing signal.
Never infer a provider from the model name: `groq:deepseek-*` contains
"deepseek" but is answered by Groq, and `regolo:glm5.2-beta` contains "glm" but
is answered by Regolo. `family` ties entries serving the same underlying open
model across hosts.

`caps` is what every capability gate reads. A model NOT in this registry still
works — `caps_for` falls back to the historical substring heuristics — because
model names rot faster than any hand-maintained catalog, and `gllm --models`
(a live API probe) remains the source of truth about what a vendor serves right
now. This registry is the source of truth about how to *drive* what it serves.

Key invariants (enforced by tests/test_registry.py):
  - keys are lowercase;
  - a key ends in `-dev` only if it is an Azure Foundry deployment row;
  - host rows are namespaced `<provider>:<slug>` as a naming convention only —
    routing always uses `ModelSpec.provider`;
  - `azure_alias` / `alt_model` targets must themselves be registry keys.
"""

from __future__ import annotations

from typing import NamedTuple


class ModelCaps(NamedTuple):
    """What a model can be asked to do. Read by `adapters._capabilities`.

    `native_efforts` is the model's OWN effort vocabulary, ordered cheapest
    first — NOT gllm's four rungs. gllm normalises its ladder onto it via
    `reasoning.resolve_effort`, so `xhigh` always resolves to `native_efforts[-1]`
    whatever that provider happens to call it. An empty tuple means "no effort
    knob at all" and is the reasoning-support flag. `thinking_dialect` selects
    the wire shaping in `gllm.reasoning`.
    """

    # 'responses' | 'chat' — which OpenAI API surface. None for non-OpenAI-family
    # providers (anthropic, gemini, zai, and the openai_compat hosts, which all
    # speak exactly one surface).
    api_surface: str | None = None
    native_efforts: tuple[str, ...] = ()
    # 'anthropic_adaptive' | 'anthropic_budget' | 'gemini_budget' |
    # 'openai_effort' | 'zai_effort' | 'zai_thinking' | 'deepseek_effort' |
    # 'kimi_effort' | 'kimi_thinking' | 'compat_effort' |
    # 'compat_thinking_flag'
    thinking_dialect: str | None = None
    supports_vision: bool = False
    supports_pdf: bool = False
    # Does the API NATIVELY ENFORCE a JSON Schema? Not "can it be asked nicely".
    supports_strict_schema: bool = False


class ModelSpec(NamedTuple):
    wire_id: str
    provider: str
    context_window: int
    caps: ModelCaps
    # Registry key of the Azure Foundry deployment to use under WORK=1.
    azure_alias: str | None = None
    alt_model: str | None = None
    # Groups rows serving the same underlying open model across hosts.
    family: str | None = None
    # Documented ceiling on OUTPUT tokens — a different axis from
    # `context_window`, and on every provider tested it is thinking PLUS answer,
    # not answer alone (proven on Gemini: max_output_tokens=120 with a 2048
    # thinking budget returned thoughts=115, candidates=1, MAX_TOKENS).
    #
    # `None` means "not sourced", NOT "unlimited": populate a row only from the
    # provider's own docs or API, because a value guessed too high is a hard 400
    # and one guessed too low truncates. Unsourced rows fall back to
    # `reasoning.REASONING_MIN_OUTPUT` / `DEFAULT_MAX_OUTPUT` in the CLI.
    max_output: int | None = None
    # Vendor price-book ID when a deployment's wire name differs. A public
    # vendor rate for an Azure deployment is an estimate, not an Azure quote.
    pricing_id: str | None = None


# --------------------------------------------------------------------------- #
# Capability presets. Six fields x ~130 rows is unreadable spelled out per row,
# so rows reference a named preset. A model that genuinely differs gets its own.
# --------------------------------------------------------------------------- #

# --- Anthropic. Every active Claude does vision, PDF and native json_schema.
# The split that matters is the thinking interface: 4.6+ REQUIRE
# thinking.type=adaptive and reject enabled+budget_tokens; 4.5 and older are the
# reverse. Effort vocabulary per platform.claude.com/docs/en/build_with_claude/effort.
#
# The whole 5.x generation (Fable 5 / 5.1, Opus 5 / 5.5, Sonnet 5 / 5.5,
# Haiku 5.5) takes the FULL five-rung ladder — low through max, `xhigh`
# included — so one preset covers all of them; only 4.6 and earlier differ
# (no `xhigh` on the 4.6 pair, budget shape on 4.5 and older). Fable and Opus
# 5.5 keep adaptive thinking always on: Claude Opus 5.5 rejects
# thinking.type=disabled at every effort level, so there is no "no thinking"
# rung to model. `claude-mythos-5-1` is documented as the SAME model as Fable
# 5.1 behind a verification gate, so it gets no row.
_CLAUDE_ADAPTIVE_XHIGH = ModelCaps(
    native_efforts=("low", "medium", "high", "xhigh", "max"),
    thinking_dialect="anthropic_adaptive",
    supports_vision=True,
    supports_pdf=True,
    supports_strict_schema=True,
)
# 4.6 / Sonnet 4.6: adaptive and `max`, but no `xhigh` rung.
_CLAUDE_ADAPTIVE = _CLAUDE_ADAPTIVE_XHIGH._replace(
    native_efforts=("low", "medium", "high", "max")
)
_CLAUDE_BUDGET = _CLAUDE_ADAPTIVE_XHIGH._replace(
    native_efforts=("low", "medium", "high", "xhigh"),
    thinking_dialect="anthropic_budget",
)

# --- OpenAI. Both Responses and Chat accept native file inputs.
_GPT5_MAX = ModelCaps(
    api_surface="responses",
    native_efforts=("none", "low", "medium", "high", "xhigh", "max"),
    thinking_dialect="openai_effort",
    supports_vision=True,
    supports_pdf=True,
    supports_strict_schema=True,
)
_GPT5 = _GPT5_MAX._replace(native_efforts=("low", "medium", "high", "xhigh"))
_O_SERIES = _GPT5_MAX._replace(native_efforts=("low", "medium", "high"))
# gpt-*-chat-latest are the non-reasoning chat tunings of the gpt-5 line: still
# Responses, but no effort knob.
_GPT5_CHAT = _GPT5_MAX._replace(native_efforts=(), thinking_dialect=None)
_GPT4_CHAT = ModelCaps(
    api_surface="chat",
    supports_vision=True,
    supports_pdf=True,
    supports_strict_schema=True,
)

# Mistral Large 4: Chat Completions, a bare reasoning_effort, and image input.
_MISTRAL_LARGE4 = ModelCaps(
    api_surface="chat",
    native_efforts=("low", "medium", "high"),
    thinking_dialect="compat_effort",
    supports_vision=True,
    supports_strict_schema=True,
)

# Mistral 5 (public preview 2026-12-17): chat completions, images in,
# structured outputs. The model card lists Reasoning among its OUTPUT
# modalities but documents no reasoning_effort (and no `none`), so no effort
# vocabulary is claimed — `--reasoning` is refused rather than guessed.
_MISTRAL_5 = ModelCaps(
    supports_vision=True,
    supports_strict_schema=True,
)

# --- Gemini. Thinking is a budget int; -1 = dynamic, which we map to xhigh.
_GEMINI = ModelCaps(
    native_efforts=("low", "medium", "high", "xhigh"),
    thinking_dialect="gemini_budget",
    supports_vision=True,
    supports_pdf=True,
    supports_strict_schema=True,
)

# --- xAI. Responses API byte-for-byte; no input_file, so no PDFs.
#
# The effort vocabulary is per-model and does NOT follow the docs, which
# describe only grok-4.5's low/medium/high. Probed against the live API
# 2026-07-29 (`reasoning={"effort": ...}` on /v1/responses):
#
#   grok-4.5                      low medium high xhigh   (no none, no max)
#   grok-4.3                      low medium high xhigh   (+ none, absent from our ladder)
#   grok-4.20-multi-agent-0309    everything, max included
#   grok-4.20-0309-reasoning      400: "does not support parameter reasoningEffort"
#   grok-4.20-0309-non-reasoning  400: same
#   grok-build-0.1                400: same
#
# Note the trap in that list: grok-4.20-0309-reasoning IS a reasoning model
# and reasons happily with no `reasoning` key at all — it just exposes no
# effort knob, exactly like DeepSeek. "Reasons" and "can be graded" are
# different questions, and only the second one belongs in reasoning_efforts.
_GROK = ModelCaps(
    api_surface="responses",
    native_efforts=("low", "medium", "high", "xhigh"),
    thinking_dialect="openai_effort",
    supports_vision=True,
    supports_strict_schema=True,
)
# Multi-agent grades AGENT COUNT (4 vs 16) rather than depth, and takes the
# whole ladder.
_GROK_MULTI_AGENT = _GROK._replace(
    native_efforts=("low", "medium", "high", "xhigh", "max")
)
# Reasons, but rejects `reasoning_effort` outright.
_GROK_NO_EFFORT = _GROK._replace(native_efforts=(), thinking_dialect=None)

# --- DeepSeek. Has BOTH a thinking toggle
# (`extra_body={"thinking": {"type": "enabled"|"disabled"}}`, default enabled)
# and an effort control (`reasoning_effort`). The published vocabulary gained a
# `low` rung with V4.1 on 2026-09-10 — it is now low|high|max, and the docs'
# mapping table collapses minimal->low, medium/xhigh->high, ultra->max
# server-side. `low` verified live 2026-09-10 (34 reasoning tokens, not
# silently upgraded); before V4.1 gllm's `-r low` could only resolve to `high`.
# Still json_object only, so no schema enforcement.
_DEEPSEEK = ModelCaps(
    native_efforts=("low", "high", "max"),
    thinking_dialect="deepseek_effort",
)
# V4.1-Flash reads images natively (OpenAI-shaped `image_url` parts, JPEG/PNG/
# GIF/WebP, sniffed from content not filename). This retired the separate
# `deepseek-v4-flash-vision-exp` model. V4-Pro still has no image input.
_DEEPSEEK_VISION = _DEEPSEEK._replace(supports_vision=True)

# --- Z.AI / GLM. Capabilities are split across model FAMILIES rather than
# gated per call, and the split survived the 2026-09-04 purge even though only
# two presets are left with rows: `reasoning_effort` is honoured from glm-5.2
# on, and the 5.3 line reads images in the same model it runs tools in.
# The binary-thinking and vision-only presets went with the rows that used
# them; `_legacy_caps` still guesses those shapes for an unregistered id.
_GLM_EFFORT = ModelCaps(
    native_efforts=("high", "max"),
    thinking_dialect="zai_effort",
)
# GLM-5.3 publishes a THIRD rung, `low`, and its default is `max`. It also
# cannot stop reasoning — `thinking.type` takes only `enabled` — which costs
# gllm nothing (the zai adapter never sends `disabled`; without --reasoning it
# just omits the block and takes the provider default).
_GLM53_EFFORT = ModelCaps(
    native_efforts=("low", "high", "max"),
    thinking_dialect="zai_effort",
)
_GLM53_VISION_EFFORT = _GLM53_EFFORT._replace(supports_vision=True)

# --- Moonshot Kimi. Every current model accepts images. Reasoning control is
# per-family: K3 has low|high|max, K2.6 is binary, K2.7 Code has no knob.
_KIMI_EFFORT = ModelCaps(
    native_efforts=("low", "high", "max"),
    thinking_dialect="kimi_effort",
    supports_vision=True,
)
_KIMI_THINK = ModelCaps(
    native_efforts=("high",),
    thinking_dialect="kimi_thinking",
    supports_vision=True,
)
_KIMI_ALWAYS = ModelCaps(supports_vision=True)

# --- OpenAI-compatible hosts (Groq, Regolo). Chat Completions only, no schema
# enforcement, no document input. Groq takes a bare `reasoning_effort`; Regolo
# needs a top-level `thinking` flag alongside it.
_GROQ_EFFORT = ModelCaps(
    native_efforts=("low", "medium", "high"), thinking_dialect="compat_effort"
)
_GROQ_PLAIN = ModelCaps()
_REGOLO_THINK = ModelCaps(
    native_efforts=("low", "medium", "high"),
    thinking_dialect="compat_thinking_flag",
)
_REGOLO_PLAIN = ModelCaps()


MODELS: dict[str, ModelSpec] = {
    # ----------------------------------------------------------------- #
    # Anthropic
    # ----------------------------------------------------------------- #
    # Current lineup (platform.claude.com/docs/en/about-claude/models/overview,
    # read 2026-10-25): Fable 5.1, Opus 5.5, Sonnet 5.5, Haiku 5.5 — all 1M
    # context, 128K synchronous output. Everything below them is legacy but
    # still served, so the rows stay.
    "claude-fable-5-1": ModelSpec(
        "claude-fable-5-1", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-fable-5-1-dev", alt_model="claude-opus-5-5",
        max_output=128_000,
    ),
    # Fable 5.2 (2026-11-09): current flagship, and a price cut from 5.1 —
    # $8/$40 with cache reads at 2.5%. Same 1M window, 128K synchronous
    # output, adaptive thinking always on, `high` the default effort. No
    # azure_alias yet: bebri-chat carries a `claude-fable-5-2-dev` deployment
    # row, but nothing here has probed that deployment, and a guessed alias is
    # a 404 under WORK=1.
    "claude-fable-5-2": ModelSpec(
        "claude-fable-5-2", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-opus-5-5",
        max_output=128_000,
    ),
    "claude-opus-5-5": ModelSpec(
        "claude-opus-5-5", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-opus-5-5-dev", alt_model="claude-sonnet-5-5",
        max_output=128_000,
    ),
    "claude-sonnet-5-5": ModelSpec(
        "claude-sonnet-5-5", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-opus-5-5",
        max_output=128_000,
    ),
    "claude-haiku-5-5": ModelSpec(
        "claude-haiku-5-5", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-sonnet-5-5",
        max_output=128_000,
    ),
    "claude-fable-5": ModelSpec(
        "claude-fable-5", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-fable-5-dev", alt_model="claude-opus-5",
        max_output=128_000,
    ),
    "claude-opus-5": ModelSpec(
        "claude-opus-5", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-opus-5-dev", alt_model="claude-sonnet-5",
        max_output=128_000,
    ),
    "claude-sonnet-5": ModelSpec(
        "claude-sonnet-5", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-sonnet-5-dev", alt_model="claude-opus-5",
        max_output=128_000,
    ),
    "claude-opus-4-8": ModelSpec(
        "claude-opus-4-8", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-opus-4-8-dev", alt_model="claude-opus-5",
        max_output=128_000,
    ),
    "claude-opus-4-7": ModelSpec(
        "claude-opus-4-7", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        azure_alias="claude-opus-4-7-dev", alt_model="claude-opus-5",
        max_output=128_000,
    ),
    "claude-opus-4-6": ModelSpec(
        "claude-opus-4-6", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE,
        azure_alias="claude-opus-4-6-dev", alt_model="claude-opus-5",
        max_output=128_000,
    ),
    "claude-sonnet-4-6": ModelSpec(
        "claude-sonnet-4-6", "anthropic", 1_000_000, _CLAUDE_ADAPTIVE,
        alt_model="claude-sonnet-5",
        max_output=128_000,
    ),
    "claude-opus-4-5": ModelSpec(
        "claude-opus-4-5", "anthropic", 200_000, _CLAUDE_BUDGET,
        azure_alias="claude-opus-4-5-dev", alt_model="claude-opus-5",
        max_output=64_000,
    ),
    "claude-sonnet-4-5": ModelSpec(
        "claude-sonnet-4-5", "anthropic", 200_000, _CLAUDE_BUDGET,
        alt_model="claude-sonnet-5",
        max_output=64_000,
    ),
    "claude-haiku-4-5": ModelSpec(
        "claude-haiku-4-5", "anthropic", 200_000, _CLAUDE_BUDGET,
        azure_alias="claude-haiku-4-5-dev", alt_model="claude-sonnet-5",
        max_output=64_000,
    ),
    # ----------------------------------------------------------------- #
    # OpenAI
    # ----------------------------------------------------------------- #
    # The `max` effort rung: the GPT-5.6 line and the GPT-6 pair (docs list
    # none|low|medium|high|xhigh|max). `gpt-5.6` is the public alias of the
    # 5.6-line sol; under WORK it runs on the GPT-6 Sol deployment, since no
    # 5.6-line Azure row survives the move to the 6 line.
    "gpt-5.6": ModelSpec(
        "gpt-5.6", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-6-sol-dev", alt_model="gpt-5.6-terra",
    ),
    "gpt-6-sol": ModelSpec(
        "gpt-6-sol", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-6-sol-dev", alt_model="gpt-6-luna",
    ),
    # The 6.1 refresh of sol: same window, same effort vocabulary, same price
    # class in the book (2.00/10.00), so its fallback is sol itself — the same
    # edge the reference registry draws.
    "gpt-6.1-sol": ModelSpec(
        "gpt-6.1-sol", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-6.1-sol-dev", alt_model="gpt-6-sol",
    ),
    # 2026-11 line, served by the API but absent from OpenAI's sitemap, so the
    # mirrored corpus missed both pages until the live catalogue was diffed.
    # Both model pages state that `reasoning_effort: none` is rejected, so
    # neither may inherit _GPT5_MAX's full ladder. No azure_alias: no deployment
    # probe has covered them, and a guessed alias is a 404 under WORK=1.
    "gpt-6.2-sol": ModelSpec(
        "gpt-6.2-sol", "openai", 1_050_000, _GPT5_MAX._replace(
            native_efforts=("low", "medium", "high", "xhigh", "max"),
        ),
        alt_model="gpt-6.1-sol", max_output=128_000,
    ),
    "gpt-6.2-astra": ModelSpec(
        "gpt-6.2-astra", "openai", 1_050_000, _GPT5_MAX._replace(
            native_efforts=("low", "medium", "high", "xhigh", "max"),
        ),
        alt_model="gpt-6.2-sol", max_output=128_000,
    ),
    # GPT-6.3 Astra (2026-12-11), the current top tier: same $8/$40 as 6.2
    # Astra, same 1,050,000 window / 128,000 output, same effort ladder
    # (low..max, no `none`). Adds audio input, the video_read tool and
    # persistent reasoning. Falls back to 6.2 Astra — the same tier at the
    # same rate. No azure_alias: no `gpt-6.3-astra-dev` deployment is
    # registered, and a guessed alias is a 404 under WORK=1.
    "gpt-6.3-astra": ModelSpec(
        "gpt-6.3-astra", "openai", 1_050_000, _GPT5_MAX._replace(
            native_efforts=("low", "medium", "high", "xhigh", "max"),
        ),
        alt_model="gpt-6.2-astra", max_output=128_000,
    ),
    # The 6-line top end (10.00/50.00 in the book, 5x sol). Its `gpt-6-astra-dev`
    # deployment is registered below. The reference points this row's
    # fallback at `gpt-5.6-sol`; that id left this registry when the 5.6
    # luna/sol rows became the 6 line (2026-09-27), so the edge lands on the
    # 6-line sol — same class, still a large step down in price, which the
    # remap announcement on stderr makes visible.
    "gpt-6-astra": ModelSpec(
        "gpt-6-astra", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-6-astra-dev", alt_model="gpt-6-sol",
    ),
    "gpt-6.1-terra": ModelSpec(
        "gpt-6.1-terra", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-6.1-terra-dev", alt_model="gpt-6-luna",
    ),
    "gpt-5.6-terra": ModelSpec(
        "gpt-5.6-terra", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-5.6-terra-dev", alt_model="gpt-6-luna",
    ),
    "gpt-6-luna": ModelSpec(
        "gpt-6-luna", "openai", 1_050_000, _GPT5_MAX,
        azure_alias="gpt-6-luna-dev", alt_model="gpt-6-sol",
    ),
    # The docs publish only the <272K price tier for the 5.4/5.5 line and omit
    # their maximum context windows. Stay conservative at the largest fully
    # priced range rather than pretend an undocumented limit is exact.
    "gpt-5.5": ModelSpec(
        "gpt-5.5", "openai", 1_000_000, _GPT5,
        azure_alias="gpt-5.5-dev", alt_model="gpt-5.6-terra",
    ),
    "gpt-5.5-pro": ModelSpec(
        "gpt-5.5-pro", "openai", 272_000, _GPT5, alt_model="gpt-6-sol"
    ),
    "gpt-5.4": ModelSpec(
        "gpt-5.4", "openai", 272_000, _GPT5, alt_model="gpt-5.6-terra"
    ),
    "gpt-5.4-pro": ModelSpec(
        "gpt-5.4-pro", "openai", 272_000, _GPT5,
        azure_alias="gpt-5.4-pro-dev", alt_model="gpt-6-sol",
    ),
    "gpt-5.4-mini": ModelSpec(
        "gpt-5.4-mini", "openai", 272_000, _GPT5, alt_model="gpt-6-luna"
    ),
    "gpt-5.4-nano": ModelSpec(
        "gpt-5.4-nano", "openai", 272_000, _GPT5, alt_model="gpt-5.4-mini"
    ),
    "gpt-5.2": ModelSpec("gpt-5.2", "openai", 128_000, _GPT5, alt_model="gpt-5.1"),
    "gpt-5.2-pro": ModelSpec("gpt-5.2-pro", "openai", 128_000, _GPT5),
    "gpt-5.1": ModelSpec(
        "gpt-5.1", "openai", 128_000, _GPT5, azure_alias="gpt-5.1-dev"
    ),
    "gpt-5": ModelSpec("gpt-5", "openai", 128_000, _GPT5),
    "gpt-5-pro": ModelSpec("gpt-5-pro", "openai", 128_000, _GPT5),
    "gpt-5-mini": ModelSpec(
        "gpt-5-mini", "openai", 128_000, _GPT5, azure_alias="gpt-5-mini-dev"
    ),
    "gpt-5-nano": ModelSpec("gpt-5-nano", "openai", 128_000, _GPT5),
    # Codex / chat-latest tunings.
    "gpt-5.3-codex": ModelSpec("gpt-5.3-codex", "openai", 128_000, _GPT5),
    "gpt-5.2-codex": ModelSpec(
        "gpt-5.2-codex", "openai", 128_000, _GPT5, alt_model="gpt-5.1-codex"
    ),
    "gpt-5.1-codex": ModelSpec(
        "gpt-5.1-codex", "openai", 128_000, _GPT5, alt_model="gpt-5-codex"
    ),
    "gpt-5.1-codex-max": ModelSpec("gpt-5.1-codex-max", "openai", 128_000, _GPT5),
    "gpt-5.1-codex-mini": ModelSpec("gpt-5.1-codex-mini", "openai", 128_000, _GPT5),
    "gpt-5-codex": ModelSpec("gpt-5-codex", "openai", 128_000, _GPT5),
    "codex-mini-latest": ModelSpec("codex-mini-latest", "openai", 128_000, _GPT5),
    "gpt-5.2-chat-latest": ModelSpec(
        "gpt-5.2-chat-latest", "openai", 128_000, _GPT5_CHAT,
        alt_model="gpt-5.1-chat-latest",
    ),
    "gpt-5.1-chat-latest": ModelSpec(
        "gpt-5.1-chat-latest", "openai", 128_000, _GPT5_CHAT
    ),
    # GPT-4 line: Chat Completions, with file input but no reasoning control.
    "gpt-4.1": ModelSpec(
        "gpt-4.1", "openai", 128_000, _GPT4_CHAT, alt_model="gpt-5.4"
    ),
    "gpt-4.1-mini": ModelSpec("gpt-4.1-mini", "openai", 128_000, _GPT4_CHAT),
    "gpt-4.1-nano": ModelSpec(
        "gpt-4.1-nano", "openai", 128_000, _GPT4_CHAT,
        azure_alias="gpt-4.1-nano-dev",
    ),
    "gpt-4o": ModelSpec("gpt-4o", "openai", 128_000, _GPT4_CHAT),
    "gpt-4o-mini": ModelSpec("gpt-4o-mini", "openai", 128_000, _GPT4_CHAT),
    # o-series: effort tops out at `high`.
    "o1": ModelSpec("o1", "openai", 128_000, _O_SERIES, alt_model="o3"),
    "o1-pro": ModelSpec(
        "o1-pro", "openai", 128_000, _O_SERIES, alt_model="gpt-5.5-pro"
    ),
    "o1-mini": ModelSpec(
        "o1-mini", "openai", 128_000, _O_SERIES, alt_model="gpt-5.4-mini"
    ),
    "o3": ModelSpec(
        "o3", "openai", 200_000, _O_SERIES, azure_alias="o3-dev", alt_model="o1"
    ),
    "o3-pro": ModelSpec("o3-pro", "openai", 200_000, _O_SERIES, alt_model="o3"),
    "o3-mini": ModelSpec(
        "o3-mini", "openai", 200_000, _O_SERIES, alt_model="gpt-5.4-mini"
    ),
    "o3-deep-research": ModelSpec("o3-deep-research", "openai", 200_000, _O_SERIES),
    "o4-mini": ModelSpec(
        "o4-mini", "openai", 200_000, _O_SERIES, alt_model="gpt-5.4-mini"
    ),
    "o4-mini-deep-research": ModelSpec(
        "o4-mini-deep-research", "openai", 200_000, _O_SERIES
    ),
    # ----------------------------------------------------------------- #
    # Google Gemini
    # ----------------------------------------------------------------- #
    # The 2026-10 flagship (model page: `Stable`). 1,048,576 is a UNIFIED
    # input+thinking+output window — the 65,536 here is the documented per-hop
    # output ceiling, which a long decode can push past only with
    # max_output_tokens > 65,536. Live API, explicit caching and image
    # generation are not offered on it.
    #
    # `_GEMINI` covers it for the same reason it covers 3.8-flash: the effort
    # ladder has no `minimal` rung, and `minimal` is the one value the newer
    # Gemini rows reject outright. Its own thinkingLevel vocabulary is
    # low/medium/high, and the adapter is on Google's legacy `thinkingBudget`
    # parameter for every Gemini row anyway — a gllm-wide gap tracked in
    # .llm-memory/GOTCHA-gemini-thinking-budget-is-the-legacy-path, not a
    # difference between this row and its 3.x siblings. UNVERIFIED live: no
    # Gemini key is reachable from the jail, so this row is sourced from the
    # model page like every other one.
    # The rest of the Gemini 4 line (2026-11, /docs/choosing-a-model): Carbon is
    # the deepest reasoner and stops at `high` (default `medium`), while Neon
    # and Hydrogen add a fourth rung, `xhigh`, above the default `high`. All
    # three share Argon's UNIFIED 1,048,576 window and 65,536 synchronous
    # output. Carbon's $2/$10 is introductory and becomes $4/$20 on
    # 2026-12-01 — the tracker book carries that as a scheduled rate.
    #
    # Carbon is the ONE Gemini row that must not inherit `_GEMINI`: its ladder
    # has no `xhigh`, and gllm resolves `xhigh` onto native_efforts[-1], so the
    # preset would send a value the model 400s on.
    "gemini-4-carbon": ModelSpec(
        "gemini-4-carbon", "gemini", 1_048_576,
        _GEMINI._replace(native_efforts=("low", "medium", "high")),
        alt_model="gemini-4-neon",
    ),
    "gemini-4-neon": ModelSpec(
        "gemini-4-neon", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-4-hydrogen",
    ),
    "gemini-4-hydrogen": ModelSpec(
        "gemini-4-hydrogen", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.8-flash",
    ),
    # gemini-helium (GA 2026-12-18) succeeds hydrogen: same $1.50/$7.50, same
    # unified 1M window, and a FIFTH thinking level below the old floor —
    # `minimal`. The gllm ladder has no `minimal` rung (it is four fixed rungs,
    # xhigh -> native_efforts[-1]), and _GEMINI's vocabulary already ends at
    # xhigh, so the preset is right for this row too. Fallback: hydrogen,
    # same price and window.
    "gemini-helium": ModelSpec(
        "gemini-helium", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-4-hydrogen",
    ),
    # Deprecated by Google (deprecations page, read 2026-12-04): from
    # 2026-12-15 every request to `gemini-4-argon` is routed server-side to
    # `gemini-4-carbon`, at identical Standard/Batch/Flex/Priority rates and
    # with no request-schema change. `alt_model` stays on 3.8-flash ON PURPOSE
    # — the server already sends argon traffic to Carbon, so a fallback onto
    # Carbon would buy nothing, while 3.8-flash is a model that still answers
    # on its own. Same deliberate choice as bebri-chat's argon row.
    # Migration cost is thinking budget, not schema: Carbon spends more
    # thinking tokens per turn, so keep `thinking_level` at `medium` (its
    # default) and raise max_output past 32,768 on the hard prompts.
    "gemini-4-argon": ModelSpec(
        "gemini-4-argon", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.8-flash",
        max_output=65_536,
    ),
    "gemini-3.8-flash": ModelSpec(
        "gemini-3.8-flash", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.7-flash",
        max_output=65_536,
    ),
    "gemini-3.7-flash": ModelSpec(
        "gemini-3.7-flash", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.6-flash",
        max_output=65_536,
    ),
    "gemini-3.6-flash": ModelSpec(
        "gemini-3.6-flash", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.5-flash",
        max_output=65_536,
    ),
    "gemini-3.5-flash": ModelSpec(
        "gemini-3.5-flash", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.6-flash",
        max_output=65_536,
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        "gemini-3.5-flash-lite", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.1-flash-lite",
        max_output=65_536,
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        "gemini-3.1-flash-lite", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.5-flash-lite",
        max_output=65_536,
    ),
    "gemini-3.1-pro-preview": ModelSpec(
        "gemini-3.1-pro-preview", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.6-flash",
        max_output=65_536,
    ),
    "gemini-3-deep-think-preview": ModelSpec(
        "gemini-3-deep-think-preview", "gemini", 1_000_000, _GEMINI,
        alt_model="gemini-3.6-flash",
    ),
    "gemini-3-flash-preview": ModelSpec(
        "gemini-3-flash-preview", "gemini", 1_048_576, _GEMINI,
        alt_model="gemini-3.6-flash",
        max_output=65_536,
    ),
    "gemini-3-flash-lite-preview": ModelSpec(
        "gemini-3-flash-lite-preview", "gemini", 200_000, _GEMINI,
        alt_model="gemini-3.5-flash-lite",
    ),
    "gemini-3-flash-lite": ModelSpec(
        "gemini-3-flash-lite", "gemini", 200_000, _GEMINI,
        alt_model="gemini-3.5-flash-lite",
    ),
    "gemini-2.5-pro": ModelSpec("gemini-2.5-pro", "gemini", 1_048_576, _GEMINI, max_output=65_536),
    "gemini-2.5-flash": ModelSpec("gemini-2.5-flash", "gemini", 1_048_576, _GEMINI, max_output=65_536),
    "gemini-2.5-flash-lite": ModelSpec(
        "gemini-2.5-flash-lite", "gemini", 1_048_576, _GEMINI, max_output=65_536),
    # ----------------------------------------------------------------- #
    # DeepSeek (first-party). Also served third-party — see the host rows.
    # ----------------------------------------------------------------- #
    # The current flagship, released 2026-09-10. DeepSeek ships it under the
    # VERSIONLESS wire id `deepseek-flash`; the registry key spells the model
    # out, because a key is what the user types, what --usage reports, and what
    # a six-month-old log has to still be readable as. `wire_id` carries the
    # vendor's actual string, so nothing but this row needs to know the two
    # differ — the same split that lets `groq:openai/gpt-oss-120b` exist.
    "deepseek-v4.1-flash": ModelSpec(
        "deepseek-flash", "deepseek", 1_000_000, _DEEPSEEK_VISION,
        alt_model="deepseek-v4-pro", family="deepseek-v4.1-flash",
    ),
    # The vendor's own short id, kept as a compat row so an existing script
    # keeps its capabilities (an unregistered name still runs, but on guessed
    # caps — it would silently lose vision). Prefer the explicit key above.
    "deepseek-flash": ModelSpec(
        "deepseek-flash", "deepseek", 1_000_000, _DEEPSEEK_VISION,
        alt_model="deepseek-v4-pro", family="deepseek-v4.1-flash",
    ),
    # Retired id, kept because it still RESOLVES: V4-Flash was retired on
    # 2026-09-10 and DeepSeek serves this name with V4.1-Flash, billed at the
    # Flash rate. Same family as the rows above because it is the same model —
    # so it inherits vision, which the real V4-Flash never had.
    "deepseek-v4-flash": ModelSpec(
        "deepseek-v4-flash", "deepseek", 1_000_000, _DEEPSEEK_VISION,
        alt_model="deepseek-v4.1-flash", family="deepseek-v4.1-flash",
    ),
    # The other retired alias. Registered for the same reason as the row above
    # and NOT on faith: probed 2026-09-10, it answers 200 and the response
    # echoes `deepseek-flash`. Without a row it would keep working while
    # silently losing vision to guessed caps — the one thing the model it
    # points at is best at.
    "deepseek-v4-flash-vision-exp": ModelSpec(
        "deepseek-v4-flash-vision-exp", "deepseek", 1_000_000, _DEEPSEEK_VISION,
        alt_model="deepseek-v4.1-flash", family="deepseek-v4.1-flash",
    ),
    # Being retired: from 04:00 UTC 2026-09-14 every request to this id is
    # routed to V4.1-Flash and billed at Flash rates, until V4.1-Pro ships.
    # The row stays accurate until then — no vision, its own price.
    "deepseek-v4-pro": ModelSpec(
        "deepseek-v4-pro", "deepseek", 1_000_000, _DEEPSEEK,
        alt_model="deepseek-v4.1-flash", family="deepseek-v4",
    ),
    # ----------------------------------------------------------------- #
    # xAI Grok. grok-4.3 is the general flagship, grok-4.5 the coding one;
    # ~30 older grok-* names (incl. the retired grok-4-1-fast-* and
    # grok-4-fast-* slugs) are server-side aliases to grok-4.3 and are
    # deliberately omitted — they resolve, but they are not distinct models.
    # ----------------------------------------------------------------- #
    # Coding/agentic flagship. Note the shorter window and the higher price:
    # over 200k prompt tokens xAI bills the WHOLE request at 2x ($4/$12).
    # Aliased by grok-build-latest, i.e. it supersedes grok-build-0.1.
    "grok-4.5": ModelSpec(
        "grok-4.5", "grok", 500_000, _GROK, alt_model="grok-4.3"
    ),
    "grok-4.3": ModelSpec(
        "grok-4.3", "grok", 1_000_000,
        _GROK._replace(native_efforts=("none", "low", "medium", "high", "xhigh")),
        alt_model="grok-4.5",
    ),
    "grok-4.20-0309-reasoning": ModelSpec(
        "grok-4.20-0309-reasoning", "grok", 1_000_000, _GROK_NO_EFFORT,
        alt_model="grok-4.3",
    ),
    "grok-4.20-0309-non-reasoning": ModelSpec(
        "grok-4.20-0309-non-reasoning", "grok", 1_000_000, _GROK_NO_EFFORT,
        alt_model="grok-4.3",
    ),
    "grok-4.20-multi-agent-0309": ModelSpec(
        "grok-4.20-multi-agent-0309", "grok", 2_000_000, _GROK_MULTI_AGENT,
        alt_model="grok-4.3",
    ),
    "grok-build-0.1": ModelSpec(
        "grok-build-0.1", "grok", 256_000, _GROK_NO_EFFORT, alt_model="grok-4.5"
    ),
    # ----------------------------------------------------------------- #
    # Z.AI / GLM. Bare ids — nothing else in the registry contains "glm".
    #
    # Everything below GLM-5.2 was REMOVED on 2026-09-04: the whole 4.x line,
    # glm-5/5.1, the free flash tiers and the separate vision models —
    # eighteen rows, none deprecated upstream, all superseded on price AND
    # capability by glm-5.3-flash. `--models` listing twenty-one GLM ids for
    # three anyone would pick is the noise this registry exists to avoid.
    # Their prices stay in the llm-price-tracker book, which is what prices a
    # call made in July; the substring fallbacks in `_legacy_*` still answer
    # for an unregistered `glm-*` id typed by hand.
    # ----------------------------------------------------------------- #
    # 5.3-flash is the first NATIVELY multimodal GLM: images ride in the same
    # model as code and tools, so it replaces both the old flash tier and the
    # vision-only line. Both 5.3 rows: 1M context, 128K max output, per the
    # model guides.
    # GLM-5.4 (2026-12-09) is the flagship: Loop Transformer, same 1M window /
    # 128K output as 5.3, same low/high/max ladder with thinking forced on, and
    # it reads images in the same model — so it takes the 5.3 VISION preset.
    "glm-5.4": ModelSpec(
        "glm-5.4", "zai", 1_000_000, _GLM53_VISION_EFFORT,
        alt_model="glm-5.3", max_output=128_000,
    ),
    "glm-5.3-flash": ModelSpec(
        "glm-5.3-flash", "zai", 1_000_000, _GLM53_VISION_EFFORT,
        alt_model="glm-5.3", max_output=128_000,
    ),
    "glm-5.3": ModelSpec(
        "glm-5.3", "zai", 1_000_000, _GLM53_EFFORT, alt_model="glm-5.2",
        max_output=128_000,
    ),
    # Kept as the one pre-5.3 row: `regolo:glm5.2-beta` mirrors it by family.
    "glm-5.2": ModelSpec(
        "glm-5.2", "zai", 1_000_000, _GLM_EFFORT, alt_model="glm-5.3",
        family="glm-5.2",
    ),
    # ----------------------------------------------------------------- #
    # Moonshot Kimi. Bare ids are first-party; the groq:moonshotai row below
    # is a separate, deprecated K2 checkpoint rented from Groq.
    # ----------------------------------------------------------------- #
    "kimi-k3": ModelSpec(
        "kimi-k3", "kimi", 1_048_576, _KIMI_EFFORT,
        alt_model="deepseek-v4-pro",
    ),
    "kimi-k2.7-code": ModelSpec(
        "kimi-k2.7-code", "kimi", 262_144, _KIMI_ALWAYS,
        alt_model="kimi-k2.7-code-highspeed",
    ),
    "kimi-k2.7-code-highspeed": ModelSpec(
        "kimi-k2.7-code-highspeed", "kimi", 262_144, _KIMI_ALWAYS,
        alt_model="kimi-k2.7-code",
    ),
    "kimi-k2.6": ModelSpec(
        "kimi-k2.6", "kimi", 262_144, _KIMI_THINK, alt_model="kimi-k3"
    ),
    # ----------------------------------------------------------------- #
    # Mistral (first-party API). The 5 family shipped in public preview on
    # 2026-12-17: open-weight MoE, 1M window / 256K max output, text+image in.
    # `mistral-5-0-*` are documented aliases of the same two models.
    # ----------------------------------------------------------------- #
    "mistral-5-flash": ModelSpec(
        "mistral-5-flash", "mistral", 1_000_000, _MISTRAL_5,
        alt_model="mistral-5-nano", max_output=256_000,
    ),
    "mistral-5-nano": ModelSpec(
        "mistral-5-nano", "mistral", 1_000_000, _MISTRAL_5,
        alt_model="mistral-5-flash", max_output=256_000,
    ),
    # ----------------------------------------------------------------- #
    # Groq — a HOST, not a lab. Keys are namespaced `groq:<real-api-id>`;
    # wire_id carries the bare id. This is why routing cannot be a substring
    # guess: `groq:openai/gpt-oss-120b` contains "gpt" and
    # `groq:deepseek-*` would contain "deepseek".
    # ----------------------------------------------------------------- #
    "groq:openai/gpt-oss-120b": ModelSpec(
        "openai/gpt-oss-120b", "groq", 131_072, _GROQ_EFFORT,
        alt_model="groq:openai/gpt-oss-20b", family="gpt-oss-120b",
    ),
    "groq:openai/gpt-oss-20b": ModelSpec(
        "openai/gpt-oss-20b", "groq", 131_072, _GROQ_EFFORT,
        alt_model="groq:openai/gpt-oss-120b", family="gpt-oss-20b",
    ),
    "groq:openai/gpt-oss-safeguard-20b": ModelSpec(
        "openai/gpt-oss-safeguard-20b", "groq", 131_072, _GROQ_EFFORT,
        alt_model="groq:openai/gpt-oss-20b",
    ),
    "groq:qwen/qwen3-32b": ModelSpec(
        "qwen/qwen3-32b", "groq", 131_072, _GROQ_EFFORT,
        alt_model="groq:llama-3.3-70b-versatile",
    ),
    "groq:llama-3.3-70b-versatile": ModelSpec(
        "llama-3.3-70b-versatile", "groq", 131_072, _GROQ_PLAIN,
        alt_model="groq:llama-3.1-8b-instant", family="llama-3.3-70b",
    ),
    "groq:llama-3.1-8b-instant": ModelSpec(
        "llama-3.1-8b-instant", "groq", 131_072, _GROQ_PLAIN,
        alt_model="groq:llama-3.3-70b-versatile",
    ),
    "groq:meta-llama/llama-4-scout-17b-16e-instruct": ModelSpec(
        "meta-llama/llama-4-scout-17b-16e-instruct", "groq", 131_072, _GROQ_PLAIN,
        alt_model="groq:llama-3.3-70b-versatile",
    ),
    "groq:meta-llama/llama-4-maverick-17b-128e-instruct": ModelSpec(
        "meta-llama/llama-4-maverick-17b-128e-instruct", "groq", 131_072, _GROQ_PLAIN,
        alt_model="groq:meta-llama/llama-4-scout-17b-16e-instruct",
    ),
    "groq:moonshotai/kimi-k2-instruct-0905": ModelSpec(
        "moonshotai/kimi-k2-instruct-0905", "groq", 262_144, _GROQ_PLAIN,
        alt_model="groq:llama-3.3-70b-versatile",
    ),
    "groq:mistral-saba-24b": ModelSpec(
        "mistral-saba-24b", "groq", 32_768, _GROQ_PLAIN,
        alt_model="groq:llama-3.3-70b-versatile",
    ),
    # Agentic systems: tools built in, not priced per token.
    "groq:groq/compound": ModelSpec(
        "groq/compound", "groq", 131_072, _GROQ_PLAIN,
        alt_model="groq:groq/compound-mini",
    ),
    "groq:groq/compound-mini": ModelSpec(
        "groq/compound-mini", "groq", 131_072, _GROQ_PLAIN,
        alt_model="groq:groq/compound",
    ),
    # ----------------------------------------------------------------- #
    # Regolo — EU host for open models. wire_id carries regolo's real,
    # sometimes mixed-case api id (live catalog: https://api.regolo.ai/models,
    # rotates ~daily). Context windows are not published; 131_072 is a
    # conservative placeholder. alt_model deliberately crosses hosts.
    # ----------------------------------------------------------------- #
    "regolo:gpt-oss-120b": ModelSpec(
        "gpt-oss-120b", "regolo", 131_072, _REGOLO_THINK,
        alt_model="groq:openai/gpt-oss-120b", family="gpt-oss-120b",
    ),
    "regolo:gpt-oss-20b": ModelSpec(
        "gpt-oss-20b", "regolo", 131_072, _REGOLO_THINK,
        alt_model="regolo:gpt-oss-120b", family="gpt-oss-20b",
    ),
    "regolo:llama-3.3-70b-instruct": ModelSpec(
        "Llama-3.3-70B-Instruct", "regolo", 131_072, _REGOLO_PLAIN,
        alt_model="groq:llama-3.3-70b-versatile", family="llama-3.3-70b",
    ),
    "regolo:mistral-small-4-119b": ModelSpec(
        "mistral-small-4-119b", "regolo", 131_072, _REGOLO_PLAIN,
        alt_model="regolo:llama-3.3-70b-instruct",
    ),
    "regolo:qwen3.5-122b": ModelSpec(
        "qwen3.5-122b", "regolo", 131_072, _REGOLO_PLAIN,
        alt_model="regolo:gpt-oss-120b",
    ),
    "regolo:qwen3-coder-next": ModelSpec(
        "qwen3-coder-next", "regolo", 131_072, _REGOLO_PLAIN,
        alt_model="regolo:qwen3.5-122b",
    ),
    # A Z.AI model served by a European host — the decoupling in one row.
    "regolo:glm5.2-beta": ModelSpec(
        "glm5.2-beta", "regolo", 131_072, _REGOLO_PLAIN,
        alt_model="glm-5.2", family="glm-5.2",
    ),
    # ----------------------------------------------------------------- #
    # Azure Foundry. Keys ARE the user-created deployment names, so key ==
    # wire_id. Reached via WORK=1 (ModelSpec.azure_alias) or by typing the
    # -dev name directly. Deployment inventory is LIVE DATA: a public model
    # existing says nothing about a deployment existing.
    # ----------------------------------------------------------------- #
    "claude-fable-5-1-dev": ModelSpec(
        "claude-fable-5-1-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-opus-5-5-dev",
        max_output=128_000,
    ),
    "claude-opus-5-5-dev": ModelSpec(
        "claude-opus-5-5-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-sonnet-5-dev",
        max_output=128_000,
    ),
    "claude-fable-5-dev": ModelSpec(
        "claude-fable-5-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH, max_output=128_000),
    "claude-opus-5-dev": ModelSpec(
        "claude-opus-5-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-sonnet-5-dev",
        max_output=128_000,
    ),
    "claude-sonnet-5-dev": ModelSpec(
        "claude-sonnet-5-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH,
        alt_model="claude-opus-5-dev",
        max_output=128_000,
    ),
    "claude-opus-4-8-dev": ModelSpec(
        "claude-opus-4-8-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH, max_output=128_000),
    "claude-opus-4-7-dev": ModelSpec(
        "claude-opus-4-7-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE_XHIGH, max_output=128_000),
    "claude-opus-4-6-dev": ModelSpec(
        "claude-opus-4-6-dev", "azure_anthropic", 1_000_000, _CLAUDE_ADAPTIVE,
        alt_model="claude-opus-4-5-dev",
        max_output=128_000,
    ),
    "claude-opus-4-5-dev": ModelSpec(
        "claude-opus-4-5-dev", "azure_anthropic", 200_000, _CLAUDE_BUDGET, max_output=64_000),
    "claude-haiku-4-5-dev": ModelSpec(
        "claude-haiku-4-5-dev", "azure_anthropic", 200_000, _CLAUDE_BUDGET, max_output=64_000),
    "gpt-6-sol-dev": ModelSpec(
        "gpt-6-sol-dev", "azure_openai", 1_050_000, _GPT5_MAX,
        alt_model="gpt-6-luna-dev",
    ),
    "gpt-6.1-sol-dev": ModelSpec(
        "gpt-6.1-sol-dev", "azure_openai", 1_050_000, _GPT5_MAX,
        alt_model="gpt-6-sol-dev",
    ),
    "gpt-6.1-terra-dev": ModelSpec(
        "gpt-6.1-terra-dev", "azure_openai", 1_050_000, _GPT5_MAX,
        alt_model="gpt-6.1-sol-dev",
    ),
    "gpt-6-astra-dev": ModelSpec(
        "gpt-6-astra-dev", "azure_openai", 1_050_000, _GPT5_MAX,
        alt_model="gpt-6.1-sol-dev",
    ),
    "gpt-5.6-terra-dev": ModelSpec(
        "gpt-5.6-terra-dev", "azure_openai", 1_050_000, _GPT5_MAX,
        alt_model="gpt-6-luna-dev",
    ),
    "gpt-6-luna-dev": ModelSpec(
        "gpt-6-luna-dev", "azure_openai", 1_050_000, _GPT5_MAX,
        alt_model="gpt-6-sol-dev",
    ),
    "gpt-5.5-dev": ModelSpec(
        "gpt-5.5-dev", "azure_openai", 1_000_000, _GPT5, alt_model="gpt-5.1-dev"
    ),
    "gpt-5.4-pro-dev": ModelSpec(
        "gpt-5.4-pro-dev", "azure_openai", 272_000, _GPT5, alt_model="gpt-5.5-dev"
    ),
    "gpt-5.1-dev": ModelSpec("gpt-5.1-dev", "azure_openai", 128_000, _GPT5),
    "gpt-5-mini-dev": ModelSpec(
        "gpt-5-mini-dev", "azure_openai", 128_000, _GPT5, alt_model="gpt-5.1-dev"
    ),
    # Non-reasoning, fastest Azure deployment.
    "gpt-4.1-nano-dev": ModelSpec(
        "gpt-4.1-nano-dev", "azure_openai", 128_000, _GPT4_CHAT
    ),
    "o3-dev": ModelSpec("o3-dev", "azure_openai", 128_000, _O_SERIES),
    # Foundry deployment name; the tracker keeps Mistral's own API ID.
    "mistral-large-4-latest-dev": ModelSpec(
        "mistral-large-4-latest-dev", "azure_openai", 1_000_000, _MISTRAL_LARGE4,
        family="mistral-large-4", pricing_id="mistral-large-4",
    ),
}


# --------------------------------------------------------------------------- #
# Legacy name heuristics. These are the pre-registry substring rules, kept as
# the FALLBACK for names the registry has never heard of. Unknown must not mean
# error: a vendor can ship a model faster than this file gets updated, and
# `gllm --models` (a live probe) is the authority on what exists. So an unknown
# name still routes and still runs — it just gets guessed capabilities.
#
# Do not extend these. A new model gets a MODELS row.
# --------------------------------------------------------------------------- #
_RESPONSES_API_PREFIXES = ("o1", "o3", "o4", "gpt-5", "codex", "grok")
_CHAT_COMPLETIONS_PREFIXES = ("gpt-4", "gpt-3.5")
_GLM_VISION_PREFIXES = (
    "glm-5.4", "glm-5.3-flash", "glm-5v", "glm-4.6v", "glm-4.5v", "glm-ocr",
)
_GLM_NO_THINKING_PREFIXES = ("glm-ocr", "glm-4-32b")
_ANTHROPIC_ADAPTIVE_MARKERS = ("4-6", "4-7", "4-8", "fable", "opus-5", "sonnet-5")

# The full ladder. An unknown model is granted every rung so gllm never blocks a
# real capability it hasn't been told about — the API is the one that 400s.
_ALL_EFFORTS = ("low", "medium", "high", "xhigh")


def _legacy_use_responses_api(model: str) -> bool:
    m = (model or "").strip().lower()
    if any(m.startswith(p) for p in _RESPONSES_API_PREFIXES):
        return True
    return not any(m.startswith(p) for p in _CHAT_COMPLETIONS_PREFIXES)


def _legacy_is_glm_vision(model: str) -> bool:
    m = (model or "").lower()
    return any(m.startswith(p) for p in _GLM_VISION_PREFIXES)


def _legacy_glm_thinking(model: str) -> bool:
    m = (model or "").lower()
    return not any(m.startswith(p) for p in _GLM_NO_THINKING_PREFIXES)


def _legacy_glm_effort(model: str) -> bool:
    return (model or "").lower().startswith(("glm-5.2", "glm-5.3", "glm-5.4"))


def _legacy_anthropic_dialect(model: str) -> str:
    m = (model or "").lower()
    adaptive = any(marker in m for marker in _ANTHROPIC_ADAPTIVE_MARKERS)
    return "anthropic_adaptive" if adaptive else "anthropic_budget"


def _legacy_caps(provider: str, model: str) -> ModelCaps:
    """Guessed capabilities for a model with no registry row."""
    if provider in ("anthropic", "azure_anthropic"):
        return ModelCaps(
            native_efforts=_ALL_EFFORTS,
            thinking_dialect=_legacy_anthropic_dialect(model),
            supports_vision=True,
            supports_pdf=True,
            supports_strict_schema=True,
        )
    if provider == "gemini":
        return ModelCaps(
            native_efforts=_ALL_EFFORTS,
            thinking_dialect="gemini_budget",
            supports_vision=True,
            supports_pdf=True,
            supports_strict_schema=True,
        )
    if provider in ("openai", "azure_openai", "grok"):
        responses = _legacy_use_responses_api(model)
        return ModelCaps(
            api_surface="responses" if responses else "chat",
            native_efforts=_ALL_EFFORTS if responses else (),
            thinking_dialect="openai_effort" if responses else None,
            supports_vision=True,
            # OpenAI and Azure support PDF file parts on both API surfaces.
            # xAI's Responses-compatible endpoint has no file equivalent.
            supports_pdf=provider != "grok",
            supports_strict_schema=True,
        )
    if provider == "zai":
        vision = _legacy_is_glm_vision(model)
        if not _legacy_glm_thinking(model):
            return ModelCaps(supports_vision=vision)
        dialect = "zai_effort" if _legacy_glm_effort(model) else "zai_thinking"
        return ModelCaps(
            native_efforts=_ALL_EFFORTS,
            thinking_dialect=dialect,
            supports_vision=vision,
        )
    if provider == "kimi":
        return ModelCaps(supports_vision=True)
    if provider in ("groq", "regolo"):
        return ModelCaps(
            native_efforts=("low", "medium", "high"),
            thinking_dialect=(
                "compat_thinking_flag" if provider == "regolo" else "compat_effort"
            ),
        )
    if provider == "deepseek":
        return ModelCaps(
            native_efforts=_ALL_EFFORTS, thinking_dialect="deepseek_effort"
        )
    # Anything genuinely unknown: no control surface we can assume.
    return ModelCaps()


# --------------------------------------------------------------------------- #
# Public lookups
# --------------------------------------------------------------------------- #
def spec_for(model: str) -> ModelSpec | None:
    return MODELS.get((model or "").strip().lower())


def caps_for(model: str, provider: str) -> ModelCaps:
    """Capabilities for a model. Registry row if we have one, guess if not."""
    spec = spec_for(model)
    return spec.caps if spec is not None else _legacy_caps(provider, model)


def wire_id_for(model: str) -> str:
    """The literal string to send over the wire. Unregistered names pass
    through unchanged — the adapter forwards whatever it was given."""
    spec = spec_for(model)
    return spec.wire_id if spec is not None else model


def context_window_for(model: str, default: int = 128_000) -> int:
    spec = spec_for(model)
    return spec.context_window if spec is not None else default


def max_output_for(model: str) -> int | None:
    """Documented output ceiling, or None when this repo has not sourced one.

    Deliberately no default: the caller decides what to do with "unknown",
    because a wrong number here is either a 400 or a silent truncation. See
    `ModelSpec.max_output`.
    """
    spec = spec_for(model)
    return spec.max_output if spec is not None else None
