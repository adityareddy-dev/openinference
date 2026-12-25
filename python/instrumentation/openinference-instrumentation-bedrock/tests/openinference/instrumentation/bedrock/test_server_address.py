import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import aioboto3
import boto3
import pytest
from aioresponses import aioresponses
from botocore.awsrequest import AWSPreparedRequest, AWSResponse
from botocore.exceptions import ClientError
from opentelemetry.context import Context
from opentelemetry.sdk.trace import Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

_CLIENT_KWARGS: Dict[str, Any] = {
    "region_name": "us-east-1",
    "aws_access_key_id": "123",
    "aws_secret_access_key": "321",
}
_MESSAGES = [{"role": "user", "content": [{"text": "hi"}]}]
_KNOWLEDGE_BASE_REQUEST = {
    "input": {"text": "hi"},
    "retrieveAndGenerateConfiguration": {
        "type": "KNOWLEDGE_BASE",
        "knowledgeBaseConfiguration": {
            "knowledgeBaseId": "KB12345678",
            "modelArn": "anthropic.claude-3-haiku-20240307-v1:0",
        },
    },
}
_METHODS = [
    ("bedrock-runtime", "invoke_model", {"modelId": "some-model", "body": b"{}"}),
    (
        "bedrock-runtime",
        "invoke_model_with_response_stream",
        {"modelId": "some-model", "body": b"{}"},
    ),
    ("bedrock-runtime", "converse", {"modelId": "some-model", "messages": _MESSAGES}),
    ("bedrock-runtime", "converse_stream", {"modelId": "some-model", "messages": _MESSAGES}),
    (
        "bedrock-runtime",
        "apply_guardrail",
        {
            "guardrailIdentifier": "guardrail",
            "guardrailVersion": "1",
            "source": "INPUT",
            "content": [{"text": {"text": "hi"}}],
        },
    ),
    (
        "bedrock-agent-runtime",
        "invoke_agent",
        {"agentId": "AGENT12345", "agentAliasId": "ALIAS12345", "sessionId": "session"},
    ),
    (
        "bedrock-agent-runtime",
        "invoke_inline_agent",
        {"foundationModel": "some-model", "instruction": "x" * 40, "sessionId": "session"},
    ),
    (
        "bedrock-agent-runtime",
        "retrieve",
        {"knowledgeBaseId": "KB12345678", "retrievalQuery": {"text": "hi"}},
    ),
    ("bedrock-agent-runtime", "retrieve_and_generate", _KNOWLEDGE_BASE_REQUEST),
    ("bedrock-agent-runtime", "retrieve_and_generate_stream", _KNOWLEDGE_BASE_REQUEST),
]


class _StartAttributes(SpanProcessor):
    """Keeps the attributes that each span has when it starts."""

    def __init__(self) -> None:
        self.spans: List[Dict[str, Any]] = []

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        self.spans.append(dict(span.attributes or {}))


def _client(service: str, endpoint_url: str, urls: List[str]) -> Any:
    """A client whose requests are kept in `urls` and answered with an error."""

    def reject(request: AWSPreparedRequest, **_: Any) -> AWSResponse:
        urls.append(request.url)
        return AWSResponse(request.url, 400, {}, SimpleNamespace(stream=lambda: [b"{}"]))

    client = boto3.client(service, endpoint_url=endpoint_url, **_CLIENT_KWARGS)
    client.meta.events.register("before-send.*", reject)
    return client


@pytest.fixture
def start_attributes(tracer_provider: TracerProvider) -> List[Dict[str, Any]]:
    processor = _StartAttributes()
    tracer_provider.add_span_processor(processor)
    return processor.spans


@pytest.mark.parametrize("service, method, kwargs", _METHODS)
def test_server_address_is_where_the_request_goes(
    start_attributes: List[Dict[str, Any]], service: str, method: str, kwargs: Dict[str, Any]
) -> None:
    urls: List[str] = []
    client = _client(service, "http://localhost:8000/acme", urls)
    with pytest.raises(ClientError):
        getattr(client, method)(**kwargs)

    (url,) = urls
    assert url.startswith("http://localhost:8000/acme/")
    (attributes,) = start_attributes
    assert attributes["server.address"] == "localhost"
    assert attributes["server.port"] == 8000


@pytest.mark.parametrize("service, method, kwargs", _METHODS)
async def test_async_server_address_is_where_the_request_goes(
    start_attributes: List[Dict[str, Any]], service: str, method: str, kwargs: Dict[str, Any]
) -> None:
    session = aioboto3.session.Session()
    with aioresponses() as m:
        m.add(re.compile("^http://localhost:8000/acme/"), method="POST", status=400, body=b"{}")
        async with session.client(
            service, endpoint_url="http://localhost:8000/acme", **_CLIENT_KWARGS
        ) as client:
            with pytest.raises(ClientError):
                await getattr(client, method)(**kwargs)

    (attributes,) = start_attributes
    assert attributes["server.address"] == "localhost"
    assert attributes["server.port"] == 8000


@pytest.mark.parametrize(
    "endpoint_url, address, port",
    [
        ("http://gateway.example/acme", "gateway.example", 80),
        ("https://gateway.example/acme", "gateway.example", 443),
        ("http://[::1]:8000", "::1", 8000),
    ],
)
def test_server_address_leaves_out_the_path_of_the_endpoint(
    in_memory_span_exporter: InMemorySpanExporter, endpoint_url: str, address: str, port: int
) -> None:
    client = _client("bedrock-runtime", endpoint_url, [])
    with pytest.raises(ClientError):
        client.converse(modelId="some-model", messages=_MESSAGES)

    (span,) = in_memory_span_exporter.get_finished_spans()
    attributes = dict(span.attributes or {})
    assert attributes["server.address"] == address
    assert attributes["server.port"] == port
    assert not any("acme" in str(value) for value in attributes.values())
