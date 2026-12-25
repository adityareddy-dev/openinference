from types import SimpleNamespace
from typing import Any, Iterator, List

import httpx2
import pytest
from agno.exceptions import ModelProviderError
from agno.models.anthropic import Claude
from agno.models.message import Message
from agno.models.openai import OpenAIChat, OpenAIResponses
from openai import OpenAI
from openai.types.chat import ChatCompletion
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT

from openinference.instrumentation.agno import AgnoInstrumentor


@pytest.fixture
def exporter() -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    AgnoInstrumentor().instrument(tracer_provider=tracer_provider)
    yield exporter
    AgnoInstrumentor().uninstrument()


def _http_client(method: str, received: List[httpx2.Request]) -> Any:
    """An HTTP client that keeps the requests it is given and answers each with an error."""

    def reject(request: httpx2.Request) -> httpx2.Response:
        received.append(request)
        return httpx2.Response(400, json={"error": {"message": "bad request", "type": "invalid"}})

    transport = httpx2.MockTransport(reject)
    if method.startswith("a"):
        return httpx2.AsyncClient(transport=transport)
    return httpx2.Client(transport=transport)


async def _call(model: Any, method: str) -> None:
    result = getattr(model, method)(
        messages=[Message(role="user", content="Hi")],
        assistant_message=Message(role="assistant"),
    )
    if method == "invoke_stream":
        list(result)
    elif method == "ainvoke":
        await result
    elif method == "ainvoke_stream":
        [chunk async for chunk in result]


@pytest.mark.parametrize("method", ["invoke", "invoke_stream", "ainvoke", "ainvoke_stream"])
@pytest.mark.parametrize("model_class", [OpenAIChat, OpenAIResponses, Claude])
async def test_server_address_is_where_the_request_goes(
    exporter: InMemorySpanExporter, model_class: Any, method: str
) -> None:
    received: List[httpx2.Request] = []
    # The model has no client yet, it creates one during the call.
    model = model_class(
        id="some-model",
        api_key="fake_key",
        client_params={
            "base_url": "http://user:secret@localhost:8000/acme",
            "http_client": _http_client(method, received),
        },
    )
    with pytest.raises(ModelProviderError):
        await _call(model, method)

    (request,) = received
    (span,) = exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert attributes[SERVER_ADDRESS] == request.url.host == "localhost"
    assert attributes[SERVER_PORT] == request.url.port == 8000
    # The credentials and the path of the base URL are left out.
    assert not any("secret" in str(value) for value in attributes.values())
    assert not any("acme" in str(value) for value in attributes.values())


async def test_async_call_records_the_address_of_the_async_client(
    exporter: InMemorySpanExporter,
) -> None:
    received: List[httpx2.Request] = []
    model = OpenAIChat(
        id="gpt-4o-mini",
        api_key="fake_key",
        base_url="http://async.example/v1",
        client=OpenAI(api_key="fake_key", base_url="https://sync.example:8443/v1"),
        client_params={"http_client": _http_client("ainvoke", received)},
    )
    with pytest.raises(ModelProviderError):
        await _call(model, "ainvoke")

    (request,) = received
    (span,) = exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert attributes[SERVER_ADDRESS] == request.url.host == "async.example"
    assert attributes[SERVER_PORT] == 80


class _ClientWithoutBaseUrl:
    """A client that answers the call but fails when its base URL is read."""

    def __init__(self) -> None:
        completion = ChatCompletion.model_validate(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Hello"},
                    }
                ],
            }
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion))

    def is_closed(self) -> bool:
        return False

    @property
    def base_url(self) -> Any:
        raise RuntimeError("no base URL")


def test_call_succeeds_when_the_base_url_cannot_be_read(exporter: InMemorySpanExporter) -> None:
    client: Any = _ClientWithoutBaseUrl()
    response = OpenAIChat(id="gpt-4o-mini", client=client).invoke(
        messages=[Message(role="user", content="Hi")],
        assistant_message=Message(role="assistant"),
    )
    assert response.content == "Hello"

    (span,) = exporter.get_finished_spans()
    assert span.status.is_ok
    assert SERVER_ADDRESS not in (span.attributes or {})
