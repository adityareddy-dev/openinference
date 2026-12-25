from typing import Any, List

import anthropic
import httpx
import openai
import pytest
from llama_index.core.llms import ChatMessage, MockLLM
from llama_index.llms.anthropic import Anthropic
from llama_index.llms.openai import OpenAI, OpenAIResponses
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.semconv.attributes.server_attributes import SERVER_ADDRESS, SERVER_PORT
from opentelemetry.trace import TracerProvider

from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

BASE_URL = "http://user:secret@localhost:8000/acme"
BAD_REQUEST = (anthropic.BadRequestError, openai.BadRequestError)


@pytest.fixture(autouse=True)
def instrument(tracer_provider: TracerProvider) -> None:
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)


@pytest.fixture
def received() -> List[httpx.Request]:
    return []


@pytest.fixture
def http_clients(received: List[httpx.Request]) -> Any:
    """HTTP clients that keep the requests they are given and answer each with an error."""

    def reject(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid"}})

    transport = httpx.MockTransport(reject)
    return {
        "http_client": httpx.Client(transport=transport),
        "async_http_client": httpx.AsyncClient(transport=transport),
    }


def _openai(http_clients: Any, **kwargs: Any) -> OpenAI:
    return OpenAI(api_key="fake_key", api_base=BASE_URL, max_retries=0, **http_clients, **kwargs)


def _openai_without_client_reuse(http_clients: Any) -> OpenAI:
    unused = openai.OpenAI(api_key="fake_key", base_url="https://unused.example/v1")
    return _openai(http_clients, reuse_client=False, openai_client=unused)


def _openai_responses(http_clients: Any) -> OpenAIResponses:
    return OpenAIResponses(api_key="fake_key", api_base=BASE_URL, max_retries=0, **http_clients)


def _anthropic(http_clients: Any) -> Anthropic:
    llm = Anthropic("claude-opus-4-7", api_key="fake_key", base_url=BASE_URL, max_retries=0)
    llm._client = llm._client.with_options(http_client=http_clients["http_client"])
    llm._aclient = llm._aclient.with_options(http_client=http_clients["async_http_client"])
    return llm


@pytest.mark.parametrize("method", ["chat", "stream_chat", "achat", "astream_chat"])
@pytest.mark.parametrize(
    "create_llm", [_openai, _openai_without_client_reuse, _openai_responses, _anthropic]
)
async def test_server_address_is_where_the_request_goes(
    create_llm: Any,
    method: str,
    http_clients: Any,
    received: List[httpx.Request],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    llm = create_llm(http_clients)
    with pytest.raises(BAD_REQUEST):
        result = getattr(llm, method)([ChatMessage(content="Hi")])
        if method == "stream_chat":
            list(result)
        elif method == "achat":
            await result
        elif method == "astream_chat":
            [chunk async for chunk in await result]

    (request,) = received
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert attributes[SERVER_ADDRESS] == request.url.host == "localhost"
    assert attributes[SERVER_PORT] == request.url.port == 8000
    # The credentials and the path of the base URL are left out.
    assert not any("secret" in str(value) for value in attributes.values())
    assert not any("acme" in str(value) for value in attributes.values())


def test_embedding_records_server_address(
    http_clients: Any,
    received: List[httpx.Request],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    embeddings = pytest.importorskip("llama_index.embeddings.openai")
    embedding = embeddings.OpenAIEmbedding(
        api_key="fake_key", api_base=BASE_URL, max_retries=0, **http_clients
    )
    with pytest.raises(BAD_REQUEST):
        embedding.get_query_embedding("Hi")

    (request,) = received
    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    for span in spans:
        attributes = dict(span.attributes or {})
        assert attributes[SERVER_ADDRESS] == request.url.host == "localhost"
        assert attributes[SERVER_PORT] == request.url.port == 8000


async def test_no_server_address_when_the_sync_and_async_clients_differ(
    http_clients: Any,
    received: List[httpx.Request],
    in_memory_span_exporter: InMemorySpanExporter,
) -> None:
    client = openai.OpenAI(api_key="fake_key", base_url="https://gateway.example/v1")
    llm = _openai(http_clients, openai_client=client)
    with pytest.raises(BAD_REQUEST):
        await llm.achat([ChatMessage(content="Hi")])

    (request,) = received
    assert request.url.host == "localhost"
    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert SERVER_ADDRESS not in attributes
    assert SERVER_PORT not in attributes


def test_no_server_address_without_a_client(in_memory_span_exporter: InMemorySpanExporter) -> None:
    MockLLM().complete("Hi")

    spans = in_memory_span_exporter.get_finished_spans()
    assert spans
    for span in spans:
        assert SERVER_ADDRESS not in (span.attributes or {})
