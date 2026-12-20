# Mistral returns `content` as a chunk list, and its API borrows the openai_compat adapter

`#gotcha` `#mistral` `#model-registry` `#wire-format`

Mistral's Chat Completions API does not answer with a string: a reasoning
model's `message.content` is a LIST of typed chunks — `{"type": "thinking",
"thinking": [{"type": "text", ...}]}` and `{"type": "text", "text": ...}` —
and the docs require replaying the whole list on the next turn. Every adapter
that reads `.content` as a string silently gets a list object.

`OpenAIProvider` (the OpenAI-family chat path) already joined the text chunks.
The generic `openai_compat` adapter did not, until 2026-12-20 — the first
consumer was the new first-party `mistral` provider, which uses that adapter
because Mistral's API is OpenAI-compatible Chat Completions
(`https://api.mistral.ai/v1`, `MISTRAL_API_KEY`, no key namespace). So the
list handling is now in both.

`_MISTRAL_5` (mistral-5-flash / -nano, public preview 2026-12-17): 1M context,
256K max output, vision, structured outputs — and NO `native_efforts`. The
model card lists "Reasoning" among the output modalities but documents no
`reasoning_effort`; `--reasoning` on those rows raises "no reasoning control"
rather than guessing a vocabulary. If the API turns out to take one, source it
from a live probe first (as with grok).

GLM-5.4 (2026-12-09) joined the same sweep: `_GLM53_VISION_EFFORT` fits it as
is (1M / 128K, low|high|max, thinking forced on), plus `glm-5.4` in the legacy
vision and effort prefix tuples.
