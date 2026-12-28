"""Model A/B on LangChain: the flag swaps the model of a ChatOpenAI or OpenAI call made through LangChain.

When the openai integration traces the call, its span is the LLM span and it swaps the model there;
LangChain's span is a workflow. When only LangChain is traced, LangChain's span is the LLM span, so
the swap happens in LangChain. Either way the model is swapped exactly once, and the wire and the
LLM span agree.
"""

import asyncio
import functools

import pytest

import ddtrace
from ddtrace.llmobs._model_ab.call import _fall_back_on_first_pull
from tests.llmobs._model_ab_utils import ORIGINAL
from tests.llmobs._model_ab_utils import REPLACEMENT
from tests.llmobs._model_ab_utils import CapturedRequests
from tests.llmobs._model_ab_utils import ProviderError
from tests.llmobs._model_ab_utils import create_model_ab_flag
from tests.llmobs._model_ab_utils import openai_httpx
from tests.llmobs._model_ab_utils import recording_transport
from tests.llmobs.test_model_ab import EXPERIMENT_ID
from tests.llmobs.test_model_ab import FLAG_KEY
from tests.llmobs.test_model_ab import ddtrace_global_config  # noqa: F401
from tests.llmobs.test_model_ab import deliver
from tests.llmobs.test_model_ab import model_ab_enabled  # noqa: F401
from tests.llmobs.test_model_ab import reset_feature_flag_state  # noqa: F401
from tests.llmobs.test_model_ab import swap_flag


langchain_openai = pytest.importorskip("langchain_openai")

PATHS = ["invoke", "ainvoke", "stream", "astream"]


@pytest.fixture
def langchain_only():
    """Trace with LangChain alone, so its span is the LLM span."""
    from ddtrace._monkey import _PATCHED_MODULES
    from ddtrace.contrib.internal.langchain import patch as langchain_patch
    from ddtrace.contrib.internal.openai import patch as openai_patch

    openai_patch.unpatch()
    _PATCHED_MODULES.discard("openai")
    ddtrace.patch(langchain=True)
    yield
    langchain_patch.unpatch()
    _PATCHED_MODULES.discard("langchain")


@pytest.fixture
def llmobs_enable_opts(request):
    # Integrations other than LangChain stay off when the test asks for LangChain alone.
    opts = {"project_name": "test-project-clean"}
    if "langchain_only" in request.fixturenames:
        opts["integrations_enabled"] = False
    yield opts


@pytest.fixture
def captured():
    return CapturedRequests()


@pytest.fixture
def experiment(model_ab_enabled):  # noqa: F811
    deliver(swap_flag(allocation_key="experiment-" + EXPERIMENT_ID))


def _clients(captured, **kwargs):
    httpx = openai_httpx()
    return dict(
        api_key="<not-a-real-key>",
        max_retries=0,
        http_client=httpx.Client(transport=recording_transport(httpx, captured)),
        http_async_client=httpx.AsyncClient(transport=recording_transport(httpx, captured)),
        **kwargs,
    )


def chat_model(captured, model=ORIGINAL, **kwargs):
    return langchain_openai.ChatOpenAI(model=model, **_clients(captured, **kwargs))


def run(model, path, prompt="Hello"):
    if path == "invoke":
        return model.invoke(prompt)
    if path == "stream":
        return list(model.stream(prompt))
    if path == "ainvoke":
        return asyncio.run(model.ainvoke(prompt))

    async def _astream():
        return [chunk async for chunk in model.astream(prompt)]

    return asyncio.run(_astream())


def llm_spans(llmobs_events):
    return [event for event in llmobs_events if event["meta"]["span"]["kind"] == "llm"]


def ab_fields(event):
    return {key: value for key, value in (event.get("_dd") or {}).items() if key.startswith("ab_")}


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("responses_api", [False, True], ids=["chat_completions", "responses"])
def test_langchain_span_swaps_the_model(
    path, responses_api, langchain_only, experiment, llmobs, llmobs_events, captured
):
    model = chat_model(captured, use_responses_api=responses_api)

    run(model, path)

    assert captured.models == [REPLACEMENT]
    [span] = llm_spans(llmobs_events)
    assert span["name"] == "langchain_openai.chat_models.base.ChatOpenAI"
    assert span["meta"]["model_name"] == REPLACEMENT
    assert ab_fields(span) == {"ab_base_model": ORIGINAL, "ab_experiment_id": EXPERIMENT_ID}
    # The swap applies to this call only: the instance is shared, and other threads may be using it.
    assert model.model_name == ORIGINAL


@pytest.mark.parametrize("path", PATHS)
def test_openai_span_swaps_once_when_both_are_traced(path, experiment, llmobs, llmobs_events, captured):
    run(chat_model(captured), path)

    # A second swap would look up the replacement as if it were the application's model.
    assert captured.models == [REPLACEMENT]
    [span] = llm_spans(llmobs_events)
    assert span["name"].startswith("OpenAI.")
    assert ab_fields(span) == {"ab_base_model": ORIGINAL, "ab_experiment_id": EXPERIMENT_ID}
    [workflow] = [event for event in llmobs_events if event["meta"]["span"]["kind"] == "workflow"]
    assert ab_fields(workflow) == {}


@pytest.mark.parametrize("path", PATHS)
def test_completion_llm_swaps_the_model(path, langchain_only, experiment, llmobs, llmobs_events, captured):
    deliver(swap_flag(original="gpt-3.5-turbo-instruct", allocation_key="experiment-" + EXPERIMENT_ID))

    run(langchain_openai.OpenAI(model="gpt-3.5-turbo-instruct", **_clients(captured)), path)

    assert captured.models == [REPLACEMENT]
    [span] = llm_spans(llmobs_events)
    assert span["meta"]["model_name"] == REPLACEMENT
    assert ab_fields(span) == {"ab_base_model": "gpt-3.5-turbo-instruct", "ab_experiment_id": EXPERIMENT_ID}


def test_bound_model_is_the_one_assigned(langchain_only, experiment, llmobs, llmobs_events, captured):
    # bind() passes the model per call; that is the model the application asked for.
    chat_model(captured, model="gpt-4.1").bind(model=ORIGINAL).invoke("Hello")

    assert captured.models == [REPLACEMENT]
    assert ab_fields(llm_spans(llmobs_events)[0])["ab_base_model"] == ORIGINAL


@pytest.mark.parametrize("path", PATHS)
def test_bound_model_fallback_records_the_model_sent(path, langchain_only, experiment, llmobs, llmobs_events):
    captured = CapturedRequests(fail_models={REPLACEMENT: ProviderError.model_not_found(REPLACEMENT)})

    run(chat_model(captured, model="gpt-4.1").bind(model=ORIGINAL), path)

    assert captured.models == [REPLACEMENT, ORIGINAL]
    [span] = llm_spans(llmobs_events)
    assert span["meta"]["model_name"] == ORIGINAL


@pytest.mark.parametrize("path", ["stream", "astream"])
def test_stream_handed_off_to_invoke_swaps_once(path, langchain_only, experiment, llmobs, llmobs_events, captured):
    # A model that doesn't stream makes stream() call invoke(), which is traced as a nested call.
    run(chat_model(captured, disable_streaming=True), path)

    assert captured.models == [REPLACEMENT]
    took_part = [span for span in llm_spans(llmobs_events) if ab_fields(span)]
    assert [ab_fields(span) for span in took_part] == [{"ab_base_model": ORIGINAL, "ab_experiment_id": EXPERIMENT_ID}]


def test_stream_closed_after_the_first_chunk_closes_the_model_stream(langchain_only, experiment, llmobs):
    # A caller that stops after the first chunk closes the wrapper before it reaches yield from.
    closed = []

    def model_stream():
        try:
            yield "first"
            yield "second"
        finally:
            closed.append(True)

    held = model_stream()  # Held here, so only an explicit close (not refcounting) closes it.
    with ddtrace.tracer.trace("langchain.request") as span:
        chunks = _fall_back_on_first_pull(span, {"model": REPLACEMENT}, None, held, model_stream)
        assert next(chunks) == "first"
        chunks.close()

    assert closed == [True]


@pytest.mark.parametrize("path", PATHS)
def test_error_unrelated_to_the_model_propagates(path, langchain_only, experiment, llmobs, llmobs_events):
    captured = CapturedRequests(fail_models={REPLACEMENT: ProviderError.invalid_api_key()})

    with pytest.raises(Exception, match="401|Incorrect API key"):
        run(chat_model(captured), path)

    assert captured.models == [REPLACEMENT]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"base_url": "https://llm-proxy.example.com/v1"}, id="not_openai_host"),
        pytest.param({"extra_body": {"model": ORIGINAL}}, id="model_in_extra_body"),
    ],
)
def test_ineligible_calls_are_not_swapped(kwargs, langchain_only, experiment, llmobs, llmobs_events, captured):
    run(chat_model(captured, **kwargs), "invoke")

    assert captured.models == [ORIGINAL]
    assert ab_fields(llm_spans(llmobs_events)[0]) == {}


@pytest.fixture
def model_kwarg_sent(monkeypatch):
    """Whether each call that reaches ChatOpenAI carries a model kwarg; LangChain keys its LLM cache on these."""
    sent = []
    for method in ("_generate", "_agenerate", "_stream", "_astream"):
        original = getattr(langchain_openai.ChatOpenAI, method)

        # wraps keeps the signature visible, so LangChain still passes run_manager as in production.
        @functools.wraps(original)
        def recording(self, *args, _original=original, **kwargs):
            sent.append("model" in kwargs)
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(langchain_openai.ChatOpenAI, method, recording)
    return sent


@pytest.mark.parametrize("path", PATHS)
def test_no_experiment_records_only_the_base_model(
    path,
    langchain_only,
    model_ab_enabled,  # noqa: F811
    llmobs,
    llmobs_events,
    captured,
    model_kwarg_sent,
):
    run(chat_model(captured), path)

    assert captured.models == [ORIGINAL]
    assert ab_fields(llm_spans(llmobs_events)[0]) == {"ab_base_model": ORIGINAL}
    # An unswapped call goes as the application made it.
    assert model_kwarg_sent == [False]


def test_control_arm_sends_the_call_unchanged(
    langchain_only,
    model_ab_enabled,  # noqa: F811
    llmobs,
    captured,
    model_kwarg_sent,
):
    deliver(create_model_ab_flag(FLAG_KEY, ORIGINAL, {"control": None}))

    run(chat_model(captured), "invoke")

    assert captured.models == [ORIGINAL]
    assert model_kwarg_sent == [False]


def test_fallback_sends_the_call_unchanged(langchain_only, experiment, llmobs, model_kwarg_sent):
    captured = CapturedRequests(fail_models={REPLACEMENT: ProviderError.model_not_found(REPLACEMENT)})

    run(chat_model(captured), "invoke")

    assert captured.models == [REPLACEMENT, ORIGINAL]
    # The swapped attempt names its model; the fallback goes as the application made it.
    assert model_kwarg_sent == [True, False]
