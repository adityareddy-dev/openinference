import json
from typing import Any, Callable, List, Tuple

import httpx2
import pytest
from google import genai
from google.genai import types
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT

MODEL = "gemini-2.5-flash"
QUESTIONS = {"is_refund": {"type": "noul", "instructions": "Is this a refund request?"}}

CALLS = [
    pytest.param(
        lambda client: client.models.generate_content(model=MODEL, contents="hi"),
        id="generate_content",
    ),
    pytest.param(
        lambda client: client.models.generate_content_stream(model=MODEL, contents="hi"),
        id="generate_content_stream",
    ),
    pytest.param(
        lambda client: client.models.embed_content(model=MODEL, contents="hi"),
        id="embed_content",
    ),
    pytest.param(lambda client: client.caches.create(model=MODEL), id="caches"),
    pytest.param(
        lambda client: client.interactions.create(model=MODEL, input="hi"),
        id="interactions.create",
    ),
    pytest.param(lambda client: client.interactions.get("interaction-1"), id="interactions.get"),
    pytest.param(
        lambda client: client.decisions.create(model=MODEL, input="hi", questions=QUESTIONS),
        id="decisions",
    ),
]


@pytest.fixture
def requested(monkeypatch: pytest.MonkeyPatch) -> List[httpx2.URL]:
    """The URLs that requests were sent to. Every request is answered with a 400."""
    urls: List[httpx2.URL] = []
    error = {"code": 400, "message": "bad request", "status": "INVALID_ARGUMENT"}

    def handle_request(_: Any, request: httpx2.Request) -> httpx2.Response:
        urls.append(request.url)
        return httpx2.Response(
            400,
            headers={"content-type": "application/json"},
            content=json.dumps({"error": error}).encode(),
            request=request,
        )

    async def handle_async_request(_: Any, request: httpx2.Request) -> httpx2.Response:
        return handle_request(_, request)

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    return urls


def _get_server(in_memory_span_exporter: InMemorySpanExporter) -> Tuple[Any, Any]:
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    return attributes.get(SERVER_ADDRESS), attributes.get(SERVER_PORT)


@pytest.mark.parametrize(
    "base_url,server",
    [
        pytest.param("https://gateway.example/acme", ("gateway.example", 443), id="gateway"),
        pytest.param("http://localhost:4000", ("localhost", 4000), id="explicit-port"),
        pytest.param("http://proxy.internal", ("proxy.internal", 80), id="http-default-port"),
        pytest.param("http://[::1]:8000", ("::1", 8000), id="ipv6"),
    ],
)
def test_server_is_the_host_and_port_of_the_base_url(
    base_url: str,
    server: Tuple[str, int],
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    requested: List[httpx2.URL],
) -> None:
    client = genai.Client(api_key="fake-key", http_options={"base_url": base_url})
    with pytest.raises(genai.errors.APIError):
        client.models.generate_content(model=MODEL, contents="hi")
    assert requested[0].host == server[0]
    assert _get_server(in_memory_span_exporter) == server


@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"http_options": {"base_url": "http://localhost:4000"}}, id="dict"),
        pytest.param({"httpOptions": {"baseUrl": "http://localhost:4000"}}, id="camelCase dict"),
        pytest.param(
            types.GenerateContentConfig(
                http_options=types.HttpOptions(base_url="http://localhost:4000")
            ),
            id="object",
        ),
    ],
)
def test_base_url_of_a_call_overrides_the_client(
    config: Any,
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    requested: List[httpx2.URL],
) -> None:
    client = genai.Client(api_key="fake-key")
    with pytest.raises(genai.errors.APIError):
        client.models.generate_content(model=MODEL, contents="hi", config=config)
    assert requested[0].host == "localhost"
    assert _get_server(in_memory_span_exporter) == ("localhost", 4000)


@pytest.mark.parametrize("call", CALLS)
def test_server_is_recorded_for_every_call(
    call: Callable[[Any], Any],
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    requested: List[httpx2.URL],
) -> None:
    client = genai.Client(api_key="fake-key", http_options={"base_url": "http://localhost:4000"})
    with pytest.raises(Exception):
        list(call(client))  # a stream sends its request when it is read
    assert requested[0].host == "localhost"
    assert _get_server(in_memory_span_exporter) == ("localhost", 4000)


@pytest.mark.parametrize("call", CALLS)
async def test_server_is_recorded_for_every_async_call(
    call: Callable[[Any], Any],
    in_memory_span_exporter: InMemorySpanExporter,
    setup_google_genai_instrumentation: None,
    requested: List[httpx2.URL],
) -> None:
    client = genai.Client(api_key="fake-key", http_options={"base_url": "http://localhost:4000"})
    with pytest.raises(Exception):
        async for _ in await call(client.aio):
            pass
    assert requested[0].host == "localhost"
    assert _get_server(in_memory_span_exporter) == ("localhost", 4000)
