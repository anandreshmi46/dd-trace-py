"""Invoke a provider call under a model A/B assignment, falling back to the original model.

A model A/B override must never break the application. The most common way it could is a variant
naming a model the account cannot reach, or one that rejects an inference parameter the call already
uses. So when the assigned model's call fails, the span is tagged and the call is re-issued once with
the model the application originally asked for, unless the error clearly has nothing to do with the
model. OpenAI documents no complete list of error codes, so a new or unknown one falls back too.

The retry lives here, not in ``apply``, because only the call site holds the callable to re-issue.
"""

from collections.abc import AsyncIterator
from collections.abc import Iterable
from collections.abc import Iterator
from typing import Any
from typing import AsyncIterable
from typing import Awaitable
from typing import Callable

from ddtrace.llmobs._model_ab.apply import apply_assignment
from ddtrace.llmobs._model_ab.apply import record_assignment_error
from ddtrace.llmobs._model_ab.resolve import Assignment
from ddtrace.llmobs._span import _LLMObsSpan


# 429 codes for account-wide credit and spend limits, which no other model avoids (rate limits, by
# contrast, are per model). https://developers.openai.com/api/docs/guides/error-codes
_ACCOUNT_LIMIT_CODES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
        "api_key_spend_limit_exceeded",
        "organization_usage_limit_exceeded",
    }
)


def is_model_attributable_error(exc: BaseException) -> bool:
    """False only when ``exc`` is clearly not caused by the model we substituted; True otherwise."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or status < 400:
        # No error response: a connection failure or timeout (the request may have run, and been billed),
        # or an exception raised before sending. Nothing points at the model.
        return False
    if status == 401:  # the API key, the same for every model
        return False
    if getattr(exc, "code", None) in _ACCOUNT_LIMIT_CODES or getattr(exc, "type", None) == "insufficient_quota":
        return False
    return True


def call_with_assignment(
    span: _LLMObsSpan,
    kwargs: dict[str, Any],
    invoke: Callable[[], Any],
    *,
    provider: str,
) -> Any:
    """Apply any assignment to ``kwargs``, then ``invoke()``.

    ``invoke`` takes no arguments and must read the same ``kwargs`` dict this function mutates, so
    that the retry picks up the restored model. On an error that may come from the assigned model the
    original model is restored, the span is tagged, and ``invoke()`` runs exactly once more; any other
    error, and any error from the retry itself, propagates to the caller unchanged.
    """
    assignment = apply_assignment(span, kwargs, provider)
    if assignment is None or assignment.is_control:
        return invoke()
    _make_replayable(kwargs)
    try:
        return invoke()
    except Exception as exc:
        if not is_model_attributable_error(exc):
            raise
        _fall_back(span, kwargs, assignment, exc)
    return invoke()


async def acall_with_assignment(
    span: _LLMObsSpan,
    kwargs: dict[str, Any],
    invoke: Callable[[], Awaitable[Any]],
    *,
    provider: str,
) -> Any:
    """Async form of :func:`call_with_assignment`.

    The assignment must be applied before ``invoke()`` is called, not merely before it is awaited:
    a coroutine built from ``kwargs`` captures the model at construction time, so mutating the dict
    afterwards changes the span's tags while leaving the request on the wire untouched.
    """
    assignment = apply_assignment(span, kwargs, provider)
    if assignment is None or assignment.is_control:
        return await invoke()
    _make_replayable(kwargs)
    try:
        return await invoke()
    except Exception as exc:
        if not is_model_attributable_error(exc):
            raise
        _fall_back(span, kwargs, assignment, exc)
    return await invoke()


def stream_with_assignment(
    span: _LLMObsSpan,
    kwargs: dict[str, Any],
    invoke: Callable[[], Iterable[Any]],
    *,
    provider: str,
) -> Iterable[Any]:
    """Stream form of :func:`call_with_assignment`, for a lazy stream such as a generator.

    ``invoke`` builds the stream without sending anything; the request goes out when the stream is first
    pulled. So the fallback happens there: if the first pull fails with an error that may come from the
    assigned model, the original model is restored and a new stream is built once. Once a chunk has been
    yielded, an error propagates unchanged, since the caller has already received part of the response.
    """
    assignment = apply_assignment(span, kwargs, provider)
    if assignment is None or assignment.is_control:
        return invoke()
    _make_replayable(kwargs)
    return _fall_back_on_first_pull(span, kwargs, assignment, invoke(), invoke)


def astream_with_assignment(
    span: _LLMObsSpan,
    kwargs: dict[str, Any],
    invoke: Callable[[], AsyncIterable[Any]],
    *,
    provider: str,
) -> AsyncIterable[Any]:
    """Async-iterator form of :func:`stream_with_assignment`; ``invoke`` itself is not awaited."""
    assignment = apply_assignment(span, kwargs, provider)
    if assignment is None or assignment.is_control:
        return invoke()
    _make_replayable(kwargs)
    return _afall_back_on_first_pull(span, kwargs, assignment, invoke(), invoke)


def _fall_back_on_first_pull(
    span: _LLMObsSpan,
    kwargs: dict[str, Any],
    assignment: Assignment,
    stream: Iterable[Any],
    invoke: Callable[[], Iterable[Any]],
) -> Iterator[Any]:
    iterator = iter(stream)
    try:
        try:
            first = next(iterator)
        except StopIteration:
            return
        except Exception as exc:
            if not is_model_attributable_error(exc):
                raise
            _fall_back(span, kwargs, assignment, exc)
            iterator = iter(invoke())
        else:
            yield first
        yield from iterator
    finally:
        # A caller that stops right after the first chunk closes us before yield from reaches the stream.
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


async def _afall_back_on_first_pull(
    span: _LLMObsSpan,
    kwargs: dict[str, Any],
    assignment: Assignment,
    stream: AsyncIterable[Any],
    invoke: Callable[[], AsyncIterable[Any]],
) -> AsyncIterator[Any]:
    iterator = stream.__aiter__()
    try:
        try:
            first = await iterator.__anext__()
        except StopAsyncIteration:
            return
        except Exception as exc:
            if not is_model_attributable_error(exc):
                raise
            _fall_back(span, kwargs, assignment, exc)
            iterator = invoke().__aiter__()
        else:
            yield first
        async for chunk in iterator:
            yield chunk
    finally:
        # async for does not close the iterator when the caller stops early, unlike yield from.
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()


def _make_replayable(kwargs: dict[str, Any]) -> None:
    """Turn one-shot iterators into lists, so a fallback resends them.

    Covers top-level arguments (e.g. a generator of tools) and the fields of messages or input items
    (e.g. an assistant message's ``tool_calls``), which the SDK consumes while building the request.
    """
    for key, value in kwargs.items():
        if isinstance(value, Iterator):
            kwargs[key] = value = list(value)
        if isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, dict):
                    for field, field_value in item.items():
                        if isinstance(field_value, Iterator):
                            item[field] = list(field_value)


def _fall_back(span: _LLMObsSpan, kwargs: dict[str, Any], assignment: Assignment, exc: Exception) -> None:
    kwargs["model"] = assignment.original_model
    record_assignment_error(span, getattr(exc, "code", None) or type(exc).__name__)
