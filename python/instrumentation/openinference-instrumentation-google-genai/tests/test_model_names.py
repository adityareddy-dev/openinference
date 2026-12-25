"""The requested model and the one that answered are recorded separately.

`gemini-flash-latest` is an alias, so the response names another model than the request.
"""

import json
from typing import Any, Dict

import httpx2
import pytest
from google import genai
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from openinference.semconv.trace import (
    MessageAttributes,
    MessageContentAttributes,
    SpanAttributes,
)

REQUEST_MODEL = "gemini-flash-latest"
RESPONSE_MODEL = "gemini-3.6-flash"


def _json(status_code: int, body: Any) -> httpx2.Response:
    return httpx2.Response(
        status_code,
        content=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )


def _sse(*events: Any) -> httpx2.Response:
    return httpx2.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode(),
        headers={"content-type": "text/event-stream"},
    )


def _get_attributes(in_memory_span_exporter: InMemorySpanExporter) -> Dict[str, AttributeValue]:
    (span,) = in_memory_span_exporter.get_finished_spans()
    return dict(span.attributes or {})


@pytest.mark.parametrize("stream", [False, True])
def test_generate_content_answered_by_another_model(
    stream: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    response = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "hello"}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 2,
            "candidatesTokenCount": 1,
            "totalTokenCount": 3,
        },
        "modelVersion": RESPONSE_MODEL,
    }
    mock_gemini_api.post(r":generateContent$", _json(200, response))
    mock_gemini_api.post(r":streamGenerateContent$", _sse(response))
    client = genai.Client(api_key="fake-key")
    if stream:
        list(client.models.generate_content_stream(model=REQUEST_MODEL, contents="hi"))
    else:
        client.models.generate_content(model=REQUEST_MODEL, contents="hi")

    attributes = _get_attributes(in_memory_span_exporter)
    assert attributes.pop(LLM_REQUEST_MODEL_NAME) == REQUEST_MODEL
    assert attributes.pop(LLM_RESPONSE_MODEL_NAME) == RESPONSE_MODEL
    assert attributes.pop(LLM_MODEL_NAME) == RESPONSE_MODEL
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(LLM_PROVIDER) == "google"
    assert attributes.pop(INPUT_VALUE)
    assert attributes.pop(INPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(OUTPUT_VALUE)
    assert attributes.pop(OUTPUT_MIME_TYPE) == "application/json"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hi"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "model"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hello"
    assert attributes.pop(LLM_FINISH_REASON) == "STOP"
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 2
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 1
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 3
    assert not attributes


@pytest.mark.parametrize("stream", [False, True])
def test_interaction_answered_by_another_model(
    stream: bool,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    interaction = {
        "id": "interaction-1",
        "object": "interaction",
        "model": RESPONSE_MODEL,
        "status": "completed",
        "created": "2026-12-24T00:00:00Z",
        "updated": "2026-12-24T00:00:01Z",
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": "hello"}]}],
        "usage": {"total_input_tokens": 2, "total_output_tokens": 1, "total_tokens": 3},
    }
    mock_gemini_api.post(
        r"/interactions$",
        _sse({"event_type": "interaction.completed", "interaction": interaction})
        if stream
        else _json(200, interaction),
    )
    client = genai.Client(api_key="fake-key")
    result = client.interactions.create(model=REQUEST_MODEL, input="hi", stream=stream)
    if stream:
        list(result)

    attributes = _get_attributes(in_memory_span_exporter)
    assert attributes.pop(LLM_REQUEST_MODEL_NAME) == REQUEST_MODEL
    assert attributes.pop(LLM_RESPONSE_MODEL_NAME) == RESPONSE_MODEL
    assert attributes.pop(LLM_MODEL_NAME) == RESPONSE_MODEL
    assert attributes.pop(OPENINFERENCE_SPAN_KIND) == "LLM"
    assert attributes.pop(LLM_PROVIDER) == "google"
    assert attributes.pop(METADATA) == "{}"
    assert attributes.pop(INPUT_VALUE) == "hi"
    assert attributes.pop(INPUT_MIME_TYPE) == "text/plain"
    assert attributes.pop(LLM_INVOCATION_PARAMETERS) == "{}"
    assert attributes.pop(OUTPUT_VALUE)
    assert attributes.pop(OUTPUT_MIME_TYPE) == "text/plain"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "user"
    assert attributes.pop(f"{LLM_INPUT_MESSAGES}.0.{MESSAGE_CONTENT}") == "hi"
    assert attributes.pop(f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_ROLE}") == "model"
    content = f"{LLM_OUTPUT_MESSAGES}.0.{MESSAGE_CONTENTS}.0"
    assert attributes.pop(f"{content}.{MESSAGE_CONTENT_TYPE}") == "text"
    assert attributes.pop(f"{content}.{MESSAGE_CONTENT_TEXT}") == "hello"
    assert attributes.pop(LLM_TOKEN_COUNT_PROMPT) == 2
    assert attributes.pop(LLM_TOKEN_COUNT_COMPLETION) == 1
    assert attributes.pop(LLM_TOKEN_COUNT_TOTAL) == 3
    assert not attributes


@pytest.mark.parametrize("api", ["generate_content", "interactions"])
def test_failed_call_has_no_response_model(
    api: str,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    mock_gemini_api: Any,
) -> None:
    error = {"code": 400, "message": "bad request", "status": "INVALID_ARGUMENT"}
    mock_gemini_api.post(r"", _json(400, {"error": error}))
    client = genai.Client(api_key="fake-key")
    with pytest.raises(Exception):
        if api == "generate_content":
            client.models.generate_content(model=REQUEST_MODEL, contents="hi")
        else:
            client.interactions.create(model=REQUEST_MODEL, input="hi")

    attributes = _get_attributes(in_memory_span_exporter)
    assert attributes[LLM_MODEL_NAME] == REQUEST_MODEL
    assert attributes[LLM_REQUEST_MODEL_NAME] == REQUEST_MODEL
    assert LLM_RESPONSE_MODEL_NAME not in attributes


INPUT_MIME_TYPE = SpanAttributes.INPUT_MIME_TYPE
INPUT_VALUE = SpanAttributes.INPUT_VALUE
LLM_FINISH_REASON = SpanAttributes.LLM_FINISH_REASON
LLM_INPUT_MESSAGES = SpanAttributes.LLM_INPUT_MESSAGES
LLM_INVOCATION_PARAMETERS = SpanAttributes.LLM_INVOCATION_PARAMETERS
LLM_MODEL_NAME = SpanAttributes.LLM_MODEL_NAME
LLM_OUTPUT_MESSAGES = SpanAttributes.LLM_OUTPUT_MESSAGES
LLM_PROVIDER = SpanAttributes.LLM_PROVIDER
LLM_REQUEST_MODEL_NAME = SpanAttributes.LLM_REQUEST_MODEL_NAME
LLM_RESPONSE_MODEL_NAME = SpanAttributes.LLM_RESPONSE_MODEL_NAME
LLM_TOKEN_COUNT_COMPLETION = SpanAttributes.LLM_TOKEN_COUNT_COMPLETION
LLM_TOKEN_COUNT_PROMPT = SpanAttributes.LLM_TOKEN_COUNT_PROMPT
LLM_TOKEN_COUNT_TOTAL = SpanAttributes.LLM_TOKEN_COUNT_TOTAL
MESSAGE_CONTENT = MessageAttributes.MESSAGE_CONTENT
MESSAGE_CONTENTS = MessageAttributes.MESSAGE_CONTENTS
MESSAGE_CONTENT_TEXT = MessageContentAttributes.MESSAGE_CONTENT_TEXT
MESSAGE_CONTENT_TYPE = MessageContentAttributes.MESSAGE_CONTENT_TYPE
MESSAGE_ROLE = MessageAttributes.MESSAGE_ROLE
METADATA = SpanAttributes.METADATA
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
OUTPUT_MIME_TYPE = SpanAttributes.OUTPUT_MIME_TYPE
OUTPUT_VALUE = SpanAttributes.OUTPUT_VALUE
