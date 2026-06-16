"""S8 generation: the one grounded LLM call that turns the balanced context into a cited answer.

Everything before this step (S1-S7) ran with zero generation calls; S7 hands over an
:class:`~fde_rag.retrieve.AssembledContext` with the SOURCE blocks and the membership set. S8 turns
that into a structured, cited :class:`~fde_rag.config.Answer` in **exactly one** model call, then
runs a non-LLM citation check and returns a :class:`GenerationResult` for S9 to render.

The single hard constraint: one generation call in the answer path. ``generate_answer`` makes one
call on a resolved question and **zero** on abstention. The SDK's transport retries (429/5xx/
connection) are retries of that one call, not a second generation. There is no self-critique, no
eval judge, and no schema-repair re-generation here.

Two modes behind a swappable ``Generator`` seam (the same pattern as the S5 ``Embedder`` seam):

- ``live`` -> Anthropic ``claude-sonnet-4-6`` via ``messages.parse`` + structured outputs;
- ``local`` -> Ollama ``llama3.1:8b`` via ``/api/chat`` with the ``Answer`` json schema (keyless).

Citation metadata is **derived** from the cited chunk, never trusted from the model (OD-20): the
model emits a minimal :class:`~fde_rag.config.SourceRef` (chunk_id + claim + quoted_span), and
``generate_answer`` looks the chunk up via ``bundle.id_to_row`` to build the authoritative
:class:`~fde_rag.config.Citation`. A chunk_id the context doesn't contain can't be enriched, so it
stays a raw ``SourceRef`` in ``invalid_citations`` - surfaced, never trusted. The full numeric guard
(``quoted_span`` substring matching, digit normalization) is Hardening 2, not S8.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from fde_rag.config import (
    LIVE_GEN_MODEL,
    LOCAL_GEN_MODEL,
    Answer,
    Citation,
    Settings,
    SourceRef,
)
from fde_rag.index import (
    _EMBED_BACKOFF_S,
    _EMBED_MAX_RETRIES,
    IndexBundle,
    _ollama_client,
)
from fde_rag.retrieve import AssembledContext

# claude-sonnet-4-6 list prices, USD per 1M tokens (claude-api reference). cache_read is 0.1x input.
# Caching isn't built yet so cache_read_input_tokens is 0 today; keeping the term means the cost
# stays correct the moment prompt caching is turned on.
_SONNET_INPUT_USD_PER_MTOK: float = 3.0
_SONNET_OUTPUT_USD_PER_MTOK: float = 15.0
_SONNET_CACHE_READ_USD_PER_MTOK: float = 0.3

# The single call's output ceiling. A 3-entity cited answer fits well under this and under the ~16K
# non-streaming ceiling, so messages.parse (non-streaming) is safe (OD-16). Truncation at this cap
# is an error, not a re-call: raise GenerationError and raise the cap in rehearsal.
_MAX_TOKENS: int = 8000
# The SDK retries 429/5xx/connection errors with exponential backoff. These are retries of the ONE
# call at the transport layer, never a second generation in the answer path (invariant #1).
_LIVE_MAX_RETRIES: int = 4


@dataclass(frozen=True)
class GenUsage:
    """Token usage from one generation call, normalized across backends.

    ``live`` fills ``input_tokens`` / ``output_tokens`` from ``response.usage`` (and
    ``cache_read_input_tokens`` once prompt caching is on); ``local`` fills them from Ollama's
    ``prompt_eval_count`` / ``eval_count``. The cost math reads only these three fields.

    Attributes:
        input_tokens: Prompt tokens processed at full price.
        output_tokens: Completion tokens.
        cache_read_input_tokens: Tokens served from the prompt cache (0 until caching is built).
    """

    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0


class GenerationError(RuntimeError):
    """The single generation call failed or returned unusable output.

    Raised when the call fails after the SDK's transport backoff (an outage), when the output is
    truncated (``stop_reason == "max_tokens"``), or when it won't validate into
    :class:`~fde_rag.config.Answer`. S9 renders this as "the answer service is unavailable" - a
    different path from abstention ("the corpus doesn't cover this"). Carries a short reason string.
    """


@dataclass(frozen=True)
class GenerationResult:
    """The outcome of the single S8 call (or the no-call abstention), for S9 to render.

    ``valid_citations`` are :class:`~fde_rag.config.Citation` objects enriched from the cited chunks
    (one per ``answer.sources`` entry whose ``chunk_id`` is in ``ctx.chunk_ids``).
    ``invalid_citations`` are the raw ``SourceRef``s whose ``chunk_id`` is NOT in the context
    (un-enrichable; shown, never trusted). ``called`` is False on the abstention short-circuit (no
    model call was made). ``model`` is the model id actually used. ``usage`` / ``cost_usd`` /
    ``latency_s`` are ``None`` when no call was made; ``cost_usd`` is also ``None`` in ``local`` mode
    (Ollama is keyless and local, so there's no per-token price to quote).

    Attributes:
        answer: The validated :class:`~fde_rag.config.Answer`.
        valid_citations: Citations enriched from chunk metadata via ``bundle.id_to_row``.
        invalid_citations: Raw ``SourceRef``s whose ``chunk_id`` isn't in the context.
        called: False on the abstention short-circuit; True when the one call was made.
        model: The model id used, or ``None`` on abstention.
        usage: Token usage, or ``None`` on abstention.
        cost_usd: USD cost of the call; ``None`` on abstention and in ``local`` mode.
        latency_s: Wall-clock of the one call; ``None`` on abstention.
        reason: ``ctx.reason`` on the abstention short-circuit; ``None`` otherwise.
        prompt_sha: sha1 of the prompt file used for the call, for eval attribution (OD-27);
            ``None`` on the abstention short-circuit (no prompt was rendered, no call was made).
    """

    answer: Answer
    valid_citations: list[Citation]
    invalid_citations: list[SourceRef]
    called: bool
    model: str | None
    usage: GenUsage | None
    cost_usd: float | None
    latency_s: float | None
    reason: str | None
    prompt_sha: str | None = None


class Generator(Protocol):
    """The generation seam: exactly one underlying model call -> one Answer + its usage.

    ``live`` = Anthropic (``claude-sonnet-4-6``), ``local`` = Ollama (``llama3.1:8b``). Each
    implementation makes EXACTLY ONE model call and exposes the model id it used so
    ``generate_answer`` can fill the result. Mirrors the S5 ``Embedder`` seam, so the offline test is
    a fake ``Generator`` with no monkeypatching of a vendor client (OD-19).
    """

    model: str

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Make the one model call and return the validated answer plus its token usage.

        Args:
            system: The system prompt (the ``[SYSTEM]`` block from the committed prompt file).
            user_content: The fenced user message (question + context).
            schema: The :class:`~fde_rag.config.Answer` type to constrain the output to.

        Returns:
            The validated :class:`~fde_rag.config.Answer` and its :class:`GenUsage`.

        Raises:
            GenerationError: The call failed after backoff, or returned truncated/unparseable output.
        """
        ...


# --------------------------------------------------------------------------------------------------
# The answer prompt: a committed file, not a Python constant. The human owns the wording (it's the
# faithfulness surface), so it lives in prompts/answer_prompt.md where it can be edited and re-run
# without touching code. The file is one editable artifact with two marked sections, [SYSTEM] (the
# rules) and [USER] (the fenced question/context/memory slots); the loader splits them and the call
# still sends two messages, so the system/user injection boundary survives the externalization
# (OD-26). Iterations go in PROMPT_LOG.md.
# --------------------------------------------------------------------------------------------------

_SYSTEM_MARKER: str = "[SYSTEM]"
_USER_MARKER: str = "[USER]"
# The slot tokens filled per query. {question} and {context} are required in the [USER] section;
# {memory} is optional so Stage A (no memory) and a scratch file without the block still load.
_QUESTION_SLOT: str = "{question}"
_CONTEXT_SLOT: str = "{context}"
_MEMORY_SLOT: str = "{memory}"
# Strips the whole <memory>...</memory> block (tags included) when there's no history, so a
# no-memory turn renders no empty fenced block. A template edit, separate from the slot fill below.
_MEMORY_BLOCK_RE: re.Pattern[str] = re.compile(r"<memory>.*?</memory>\s*", re.DOTALL)
# One alternation over all three tokens for the single-pass fill. re.sub does NOT re-scan substituted
# text, so a value that itself contains a token (filing text with literal "{context}") is safe; this
# is why we don't use str.format (filing text has literal braces) or sequential .replace.
_SLOT_RE: re.Pattern[str] = re.compile(
    "|".join(re.escape(tok) for tok in (_QUESTION_SLOT, _CONTEXT_SLOT, _MEMORY_SLOT))
)


def load_prompt_template(path: Path) -> tuple[str, str]:
    """Read the prompt file and split it into the system block and the user template.

    Validates that both markers exist and the ``[USER]`` section carries the required
    ``{question}`` and ``{context}`` slots (``{memory}`` is optional, so Stage A and scratch files
    without the memory block still load). Every failure is a loud :class:`GenerationError` naming the
    path, so a missing file or a fat-fingered edit fails clearly instead of silently sending a
    half-prompt.

    Args:
        path: The prompt file to read (``settings.prompt_path``).

    Returns:
        ``(system, user_template)``: the ``[SYSTEM]`` rules and the ``[USER]`` template, each stripped.

    Raises:
        GenerationError: The file is unreadable, a marker is missing, ``[USER]`` precedes
            ``[SYSTEM]``, or a required slot token is absent.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GenerationError(f"prompt file not readable at {path}: {exc}") from exc
    sys_idx = raw.find(_SYSTEM_MARKER)
    user_idx = raw.find(_USER_MARKER)
    if sys_idx == -1:
        raise GenerationError(f"prompt file at {path} is missing the {_SYSTEM_MARKER} marker")
    if user_idx == -1:
        raise GenerationError(f"prompt file at {path} is missing the {_USER_MARKER} marker")
    if user_idx < sys_idx:
        raise GenerationError(f"prompt file at {path} has {_USER_MARKER} before {_SYSTEM_MARKER}")
    system = raw[sys_idx + len(_SYSTEM_MARKER) : user_idx].strip()
    user_template = raw[user_idx + len(_USER_MARKER) :].strip()
    for slot in (_QUESTION_SLOT, _CONTEXT_SLOT):
        if slot not in user_template:
            raise GenerationError(
                f"prompt file at {path} {_USER_MARKER} section is missing the {slot} slot"
            )
    return system, user_template


def render_user_content(user_template: str, question: str, context_text: str, memory_text: str = "") -> str:
    """Fill the user template's slots: two ordered steps, both token-safe.

    Step 1 (template edit): when ``memory_text`` is empty, strip the whole ``<memory>...</memory>``
    block so a no-history turn renders no empty fenced block. The committed file ships with that
    block, so this runs on every Stage A call (no memory) onward. Step 2 (slot fill): one ``re.sub``
    over the token alternation fills ``{question}`` / ``{context}`` / ``{memory}`` in a single pass.
    ``re.sub`` does not re-scan substituted text, so a value containing a literal slot token (filing
    text with ``{context}`` in it) is filled exactly once and never re-substituted.

    Args:
        user_template: The ``[USER]`` template from :func:`load_prompt_template`.
        question: The natural-language question.
        context_text: ``ctx.text`` - the rendered SOURCE blocks and entity boundaries.
        memory_text: The bounded prior-turn memory (Stage B); empty omits the ``<memory>`` block.

    Returns:
        The user-message string to send in the one call.
    """
    template = user_template if memory_text else _MEMORY_BLOCK_RE.sub("", user_template)
    slots = {_QUESTION_SLOT: question, _CONTEXT_SLOT: context_text, _MEMORY_SLOT: memory_text}
    return _SLOT_RE.sub(lambda match: slots[match.group(0)], template)


def _compute_prompt(path: Path) -> tuple[str, str, str]:
    """Load + split the prompt and hash its bytes (the dev hot-reload path, read every call).

    Args:
        path: The prompt file.

    Returns:
        ``(system, user_template, prompt_sha)`` - the split template and the sha1 of the file bytes
        (for eval attribution, OD-27).
    """
    system, user_template = load_prompt_template(path)
    prompt_sha = hashlib.sha1(path.read_bytes()).hexdigest()
    return system, user_template, prompt_sha


@lru_cache(maxsize=None)
def _prompt_cached(path_str: str) -> tuple[str, str, str]:
    """Prod cache of :func:`_compute_prompt`, keyed on the resolved path string.

    Keyed on the path (not a bare module global) because ``PROMPT_PATH`` is env-overridable, so a
    different path must not be served the first path's cached content. ``.cache_clear()`` resets it
    between the dev/prod tests.

    Args:
        path_str: The resolved prompt path as a string (the cache key).

    Returns:
        The cached ``(system, user_template, prompt_sha)``.
    """
    return _compute_prompt(Path(path_str))


def get_prompt(settings: Settings) -> tuple[str, str, str]:
    """Return ``(system, user_template, prompt_sha)``, hot-reloaded in dev and cached in prod.

    ``env == "dev"`` reads and re-parses the file on every call so a prompt edit takes effect with no
    restart; ``env == "prod"`` (default) reads once per resolved path and serves the cache, so a
    mid-session edit can't change a demo answer. ``env`` gates only WHEN the file is read, never the
    answer path (OD-24).

    Args:
        settings: Runtime settings; ``env`` picks hot-reload vs cache, ``prompt_path`` is the file.

    Returns:
        The ``(system, user_template, prompt_sha)`` for this call.

    Raises:
        GenerationError: The prompt file is unreadable or malformed (from
            :func:`load_prompt_template`).
    """
    if settings.env == "dev":
        return _compute_prompt(settings.prompt_path)
    return _prompt_cached(str(settings.prompt_path))


# --------------------------------------------------------------------------------------------------
# Backend adapters: live (Anthropic) and local (Ollama). Each makes exactly one underlying call.
# --------------------------------------------------------------------------------------------------


class _AnthropicGenerator:
    """The ``live`` adapter: one ``claude-sonnet-4-6`` ``messages.parse`` call with structured outputs.

    We pass no sampling params (steer via the prompt), no assistant prefill (prefill 400s with
    structured outputs on the 4.6 family), ``thinking`` omitted (faithfulness comes from retrieval and
    the prompt, not deep reasoning; demo latency is graded - OD-15). The key comes from ``Settings``
    only, never the SDK's own env lookup, so there's one source of truth.
    """

    def __init__(self, api_key: str, model: str) -> None:
        """Build the Anthropic client bound to the given key.

        Args:
            api_key: The Anthropic API key (from ``settings.anthropic_api_key``).
            model: The generation model id (``claude-sonnet-4-6``).
        """
        import anthropic

        self.model: str = model
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Make the one Anthropic call and return the parsed answer + usage.

        Args:
            system: The system prompt.
            user_content: The fenced user message.
            schema: The :class:`~fde_rag.config.Answer` type for ``output_format``.

        Returns:
            The validated :class:`~fde_rag.config.Answer` and its :class:`GenUsage`.

        Raises:
            GenerationError: A transient API failure after the SDK's backoff (outage), or a
                truncated / unparseable response.
        """
        try:
            resp = self._client.with_options(max_retries=_LIVE_MAX_RETRIES).messages.parse(
                model=self.model,
                max_tokens=_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user_content}],
                output_format=schema,
            )
        except (
            self._anthropic.APIConnectionError,
            self._anthropic.RateLimitError,
            self._anthropic.APIStatusError,
        ) as exc:
            raise GenerationError(f"answer service unavailable: {exc}") from exc
        except ValidationError as exc:
            # messages.parse validates the model's text into Answer inside the call (the SDK runs
            # validate_json with no guard of its own), so a truncated or non-conforming response
            # raises here, before we ever reach the stop_reason check below. Structured outputs make
            # a genuine schema mismatch unlikely, so this is almost always truncation. Either way
            # it's a parse failure, not a re-call and not an outage.
            raise GenerationError(f"answer truncated or unparseable: {exc}") from exc

        if resp.stop_reason == "max_tokens":
            # Backstop for a truncated response that still happened to validate (rare; the common
            # truncation case raises ValidationError above). An error, not a re-call and not an outage:
            # the fix is more max_tokens headroom (OD-16's reopen trigger), handled in rehearsal.
            raise GenerationError("answer truncated; raise max_tokens")
        answer = resp.parsed_output
        if answer is None:
            raise GenerationError("model returned output that did not parse into Answer")
        usage = resp.usage
        return answer, GenUsage(
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        )


def _inline_refs(schema: dict) -> dict:
    """Inline a Pydantic json schema's ``$defs`` / ``$ref`` into a flat, self-contained schema.

    Pydantic emits the nested ``SourceRef`` list as a ``$defs`` + ``$ref`` schema; small local models
    sometimes mishandle ``$ref``. Dereferencing it affects the local adapter only, not the ``Answer``
    contract or the live path (which uses the Pydantic class directly). ``Answer`` is not recursive,
    so this terminates.

    Caveat: a ``$ref`` node is replaced by its target only; any sibling keys next to the ``$ref``
    (``description``, ``default``) are dropped. ``Answer``'s schema has ref-only nodes, so nothing is
    lost today. Don't reuse this on a schema with annotated refs without handling the siblings.

    Args:
        schema: The output of ``Answer.model_json_schema()``.

    Returns:
        An equivalent schema with no ``$defs`` or ``$ref``.
    """
    defs = schema.get("$defs", {})

    def resolve(node: object) -> object:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve({k: v for k, v in schema.items() if k != "$defs"})  # type: ignore[return-value]


class _OllamaGenerator:
    """The ``local`` adapter: one ``llama3.1:8b`` ``/api/chat`` call with the Answer json schema.

    Reuses the embedder's cached Ollama client and its retry/backoff constants (``index.py``), so
    there's one Ollama transport in the codebase. Keyless and localhost. Asserts the answer parses
    into the schema, not answer quality (the smaller model is the offline/keyless fallback). The
    schema is inlined (no ``$ref``) so llama can fill it reliably. The call uses Ollama's default
    context window (~4096 tokens); widening it was tried and reverted for latency (OD-23).
    """

    def __init__(self, host: str, model: str) -> None:
        """Build the local generator bound to an Ollama host.

        Args:
            host: The Ollama base URL (``settings.ollama_host``).
            model: The local generation model id (``llama3.1:8b``).
        """
        self.model: str = model
        self._host = host
        self._client = _ollama_client(host)
        self._schema = _inline_refs(Answer.model_json_schema())

    def generate(self, system: str, user_content: str, schema: type[Answer]) -> tuple[Answer, GenUsage]:
        """Make the one Ollama chat call and return the validated answer + usage.

        Args:
            system: The system prompt.
            user_content: The fenced user message.
            schema: The :class:`~fde_rag.config.Answer` type (validated against; the wire schema is
                the pre-inlined dict).

        Returns:
            The validated :class:`~fde_rag.config.Answer` and its :class:`GenUsage`.

        Raises:
            GenerationError: Ollama is unreachable after backoff, or returns output that won't
                validate into :class:`~fde_rag.config.Answer`.
        """
        content, usage = self._chat(system, user_content)
        try:
            answer = schema.model_validate_json(content)
        except Exception as exc:  # noqa: BLE001 - any validation failure is a clean GenerationError
            raise GenerationError(f"local model returned output that did not validate: {exc}") from exc
        return answer, usage

    def _chat(self, system: str, user_content: str) -> tuple[str, GenUsage]:
        """POST one chat request to Ollama, retrying transient failures with backoff.

        Mirrors the embedder's backoff (same constants), since ``index._embed_batch`` is bound to the
        embed endpoint and can't be reused for chat directly.

        Args:
            system: The system prompt.
            user_content: The fenced user message.

        Returns:
            The raw JSON content string and the call's :class:`GenUsage`.

        Raises:
            GenerationError: The call still fails after ``_EMBED_MAX_RETRIES`` attempts.
        """
        last_error: Exception | None = None
        resp: object | None = None
        for attempt in range(_EMBED_MAX_RETRIES):
            try:
                resp = self._client.chat(  # type: ignore[attr-defined]
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_content},
                    ],
                    format=self._schema,
                    stream=False,
                )
                break
            except Exception as exc:  # noqa: BLE001 - transient transport; retried, then GenerationError
                last_error = exc
                if attempt < _EMBED_MAX_RETRIES - 1:
                    time.sleep(_EMBED_BACKOFF_S * (2 ** attempt))
        else:
            raise GenerationError(
                f"Ollama generation failed after {_EMBED_MAX_RETRIES} attempts via {self._host}: {last_error}"
            )

        # Reading the fields is not transient: a missing key means a malformed response, not a flaky
        # call, so it fails fast instead of burning the retry budget on a result that won't improve.
        try:
            message = resp["message"] if isinstance(resp, dict) else resp.message
            content = message["content"] if isinstance(message, dict) else message.content
            prompt_count = (
                resp.get("prompt_eval_count") if isinstance(resp, dict) else getattr(resp, "prompt_eval_count", None)
            )
            eval_count = resp.get("eval_count") if isinstance(resp, dict) else getattr(resp, "eval_count", None)
        except (KeyError, AttributeError, TypeError) as exc:
            raise GenerationError(f"Ollama returned an unexpected response shape: {exc}") from exc
        return content, GenUsage(input_tokens=int(prompt_count or 0), output_tokens=int(eval_count or 0))


def _select_generator(settings: Settings) -> Generator:
    """Pick the backend adapter for ``settings.mode`` (the seam dispatch).

    Args:
        settings: Runtime settings; ``mode``, ``anthropic_api_key``, and ``ollama_host`` are read.

    Returns:
        The mode-selected :class:`Generator`.

    Raises:
        GenerationError: ``live`` mode with no ``ANTHROPIC_API_KEY`` (a clear up-front failure, not a
            silent fall-through).
        ValueError: ``mode`` is neither ``"live"`` nor ``"local"`` (no silent default).
    """
    if settings.mode == "live":
        if not settings.anthropic_api_key:
            raise GenerationError("ANTHROPIC_API_KEY not set; required for live mode")
        return _AnthropicGenerator(settings.anthropic_api_key, LIVE_GEN_MODEL)
    if settings.mode == "local":
        return _OllamaGenerator(settings.ollama_host, LOCAL_GEN_MODEL)
    raise ValueError(f"unknown mode {settings.mode!r}; expected 'live' or 'local'")


def _cost_usd(usage: GenUsage) -> float:
    """Compute the USD cost of one call at claude-sonnet-4-6 list prices.

    Args:
        usage: The call's token usage.

    Returns:
        The cost in USD. The ``cache_read`` term is 0 today (caching not built) but kept so the
        number stays correct once caching is on.
    """
    return (
        usage.input_tokens * _SONNET_INPUT_USD_PER_MTOK
        + usage.cache_read_input_tokens * _SONNET_CACHE_READ_USD_PER_MTOK
        + usage.output_tokens * _SONNET_OUTPUT_USD_PER_MTOK
    ) / 1e6


def _partition_citations(
    sources: list[SourceRef], ctx: AssembledContext, bundle: IndexBundle
) -> tuple[list[Citation], list[SourceRef]]:
    """Split the model's sources by membership, enriching the valid ones from chunk metadata.

    A ``SourceRef`` whose ``chunk_id`` is in ``ctx.chunk_ids`` becomes a :class:`~fde_rag.config.Citation`
    whose ticker / filing_type / calendar_year / section come from the cited chunk
    (``bundle.chunks[bundle.id_to_row[chunk_id]]``), NOT from the model (OD-20). The ``claim`` and
    ``quoted_span`` carry over from the ``SourceRef``. A ``chunk_id`` the context doesn't contain
    can't be enriched, so it stays a raw ``SourceRef`` - reported, never trusted (OD-11's fail-safe).

    Args:
        sources: The ``SourceRef``s the model emitted.
        ctx: The assembled context (its ``chunk_ids`` is the membership set).
        bundle: The loaded index, for ``id_to_row`` and chunk metadata.

    Returns:
        ``(valid_citations, invalid_citations)``.
    """
    valid: list[Citation] = []
    invalid: list[SourceRef] = []
    for source in sources:
        if source.chunk_id in ctx.chunk_ids:
            chunk = bundle.chunks[bundle.id_to_row[source.chunk_id]]
            valid.append(
                Citation(
                    claim=source.claim,
                    chunk_id=source.chunk_id,
                    ticker=chunk.ticker,
                    filing_type=chunk.filing_type,
                    calendar_year=chunk.calendar_year,
                    section=chunk.section_canonical,
                    quoted_span=source.quoted_span,
                )
            )
        else:
            invalid.append(source)
    return valid, invalid


def generate_answer(
    question: str,
    ctx: AssembledContext,
    bundle: IndexBundle,
    settings: Settings,
    generator: Generator | None = None,
    memory_text: str = "",
) -> GenerationResult:
    """Produce the grounded, cited answer in exactly one generation call (or abstain with none).

    When ``ctx.abstain`` is True, returns immediately with ``called=False``, an :class:`~fde_rag.config.Answer`
    whose ``abstained=True`` and ``answer`` set from ``ctx.reason`` (falling back to a generic "no
    company in scope" message when ``reason`` is None), and no usage / cost / latency - no model is
    called and no key is read. Otherwise it builds the prompt, makes ONE call via the mode-selected
    :class:`Generator`, and for each ``SourceRef`` the model emitted: if its ``chunk_id`` is in
    ``ctx.chunk_ids``, enriches it into a :class:`~fde_rag.config.Citation` from the cited chunk's
    metadata -> ``valid_citations``; otherwise keeps the raw ``SourceRef`` -> ``invalid_citations``.
    Computes usage, cost (live only), and latency, and returns a :class:`GenerationResult`. Makes no
    second call and does not re-generate on a parse/validation issue.

    Args:
        question: The natural-language question.
        ctx: The assembled context from S7 (``text`` / ``chunk_ids`` / ``abstain`` / ``reason``).
        bundle: The loaded index, used only for citation-metadata lookup (no retrieval here).
        settings: Runtime settings; ``mode`` selects the backend, ``anthropic_api_key`` is read in
            ``live`` mode only.
        generator: An injected :class:`Generator` (tests pass a fake to run offline). Defaults to the
            mode-selected adapter. Not part of the S9 contract; S9 calls with the four required args.
        memory_text: Bounded prior-turn conversation memory (S10 Stage B). Empty (the default)
            renders no ``<memory>`` block, so ``history=None`` callers and S9 see Stage A output
            unchanged. Memory is context for resolving the question, never a citable source.

    Returns:
        The :class:`GenerationResult` for S9 to render.

    Raises:
        GenerationError: The call fails after the SDK's backoff, or returns truncated/unparseable
            output (S9 renders this as "service unavailable" - distinct from abstention).
        ValueError: ``settings.mode`` is neither ``"live"`` nor ``"local"`` (raised at Generator
            selection, before any call).
    """
    if ctx.abstain:
        reason = ctx.reason or "No company in scope was found in the provided filings."
        return GenerationResult(
            answer=Answer(answer=reason, sources=[], abstained=True, coverage_notes=None),
            valid_citations=[],
            invalid_citations=[],
            called=False,
            model=None,
            usage=None,
            cost_usd=None,
            latency_s=None,
            reason=ctx.reason,
        )

    if settings.mode not in ("live", "local"):
        # Validate the mode here too, not only inside _select_generator, so an injected generator
        # (tests, advanced callers) can't bypass the check and silently land in the no-cost branch.
        raise ValueError(f"unknown mode {settings.mode!r}; expected 'live' or 'local'")
    gen = generator if generator is not None else _select_generator(settings)
    system, user_template, prompt_sha = get_prompt(settings)
    user_content = render_user_content(user_template, question, ctx.text, memory_text)
    start = time.perf_counter()
    answer, usage = gen.generate(system, user_content, Answer)
    latency_s = time.perf_counter() - start

    valid, invalid = _partition_citations(answer.sources, ctx, bundle)
    cost_usd = _cost_usd(usage) if settings.mode == "live" else None
    return GenerationResult(
        answer=answer,
        valid_citations=valid,
        invalid_citations=invalid,
        called=True,
        model=gen.model,
        usage=usage,
        cost_usd=cost_usd,
        latency_s=latency_s,
        reason=None,
        prompt_sha=prompt_sha,
    )
