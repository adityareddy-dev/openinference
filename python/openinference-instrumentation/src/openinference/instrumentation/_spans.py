from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Union, cast

import wrapt
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from openinference.semconv.trace import (
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

from ._attributes import (
    get_input_attributes,
    get_output_attributes,
    get_tool_attributes,
)
from ._genai_conversion import (
    get_genai_attributes,
    get_genai_span_name,
    is_openinference_attribute,
)
from ._types import OpenInferenceMimeType
from .config import (
    TraceConfig,
    mask_without_externalization,
)
from .context_attributes import CONTEXT_ATTRIBUTES

_IMPORTANT_ATTRIBUTES = [
    SpanAttributes.OPENINFERENCE_SPAN_KIND,
]

# Context attributes (applied at span start) and the LLM identity attributes
# (usually set from the request) are among the first attributes on a span, so
# they are the first the SDK evicts once the span exceeds its attribute count
# limit. They are set immediately and replayed on end so they survive; on end,
# room is made for any of them the span no longer holds (see _make_room).
_REPLAYED_ATTRIBUTES = frozenset(
    (
        *CONTEXT_ATTRIBUTES,
        SpanAttributes.LLM_SYSTEM,
        SpanAttributes.LLM_PROVIDER,
        SpanAttributes.LLM_MODEL_NAME,
    )
)

_MESSAGE_ATTRIBUTES = (SpanAttributes.LLM_INPUT_MESSAGES, SpanAttributes.LLM_OUTPUT_MESSAGES)


def _make_room(span: Span, keys: Iterable[str]) -> None:
    """Drop the oldest attributes not in `keys` so that writing every key in
    `keys` fits within the span's attribute count limit.

    When a span is full, opentelemetry-sdk<1.46 evicts the oldest attribute to
    make room for a new key, while opentelemetry-sdk>=1.46 drops the new key.
    Freeing the slots here keeps the protected keys on both.
    """
    if not span.is_recording():
        # An ended SDK span's attributes are immutable; deleting would raise.
        return
    attributes = getattr(span, "_attributes", None)
    maxlen = getattr(attributes, "maxlen", None)
    if attributes is None or maxlen is None:
        return
    protected = set(keys)
    overflow = len(attributes) + sum(k not in attributes for k in protected) - maxlen
    if overflow <= 0:
        return
    for k in [k for k in attributes if k not in protected][:overflow]:
        del attributes[k]
        attributes.dropped += 1


def _is_instrumentor_span(span: Span) -> bool:
    """Whether an OpenInference instrumentor started the span, rather than the application.

    An instrumentor names its instrumentation scope after its own package.
    """
    scope = getattr(span, "instrumentation_scope", None)
    return scope is not None and scope.name.startswith("openinference.instrumentation.")


def _unset_ok_status(span: Span) -> None:
    """Turn an OK status into UNSET, the status OTel conventions give a successful span.

    The SDK ignores UNSET once a status is set, so this replaces the status itself. It runs when
    the span ends and not when OK is set, because OK hides a later error: a span that is OK in the
    other modes must not become an ERROR in this one.
    """
    status = getattr(span, "status", None)
    if status is not None and status.status_code is StatusCode.OK and span.is_recording():
        setattr(span, "_status", Status(StatusCode.UNSET))


class OpenInferenceSpan(wrapt.ObjectProxy):  # type: ignore[misc,name-defined,type-arg,unused-ignore]
    def __init__(self, wrapped: Span, config: TraceConfig, name: Optional[str] = None) -> None:
        super().__init__(wrapped)
        self._self_config = config
        self._self_start_name = name
        self._self_has_messages = False
        self._self_important_attributes: Dict[str, AttributeValue] = {}
        self._self_replayed_attributes: Dict[str, AttributeValue] = {}
        self._self_ended = False

    def set_attributes(self, attributes: "Mapping[str, AttributeValue]") -> None:
        for k, v in attributes.items():
            self.set_attribute(k, v)

    def set_attribute(
        self,
        key: str,
        value: Union[AttributeValue, Callable[[], AttributeValue]],
    ) -> None:
        if key in _IMPORTANT_ATTRIBUTES:
            # Always bookkeep important attributes (e.g. the OpenInference
            # span kind) so helpers like set_input keep working even on
            # non-recording spans.
            masked_value = self._self_config.mask(key, value)
            if masked_value is not None:
                self._self_important_attributes[key] = masked_value
            return
        if not self.is_recording():
            # Setting attributes on a non-recording span is a no-op anyway;
            # returning early keeps masking side effects (notably blob
            # uploads) from running for spans nobody will see. For spans
            # that already ended, forward the (side-effect-free) masked
            # value so the SDK still surfaces its "Setting attribute on
            # ended span" warning — the value is dropped either way.
            if self._self_ended:
                masked_value = mask_without_externalization(self._self_config, key, value)
                if masked_value is not None:
                    cast(Span, self.__wrapped__).set_attribute(key, masked_value)
            return
        if self._self_config.genai_semconv_only and key.startswith(_MESSAGE_ATTRIBUTES):
            # Noted before masking, so that hiding the messages doesn't change the span's name.
            self._self_has_messages = True
        masked_value = self._self_config.mask(key, value)
        if masked_value is not None:
            span = cast(Span, self.__wrapped__)
            span.set_attribute(key, masked_value)
            if key in _REPLAYED_ATTRIBUTES:
                # Snapshot sequences as the SDK does, so a later mutation by the
                # caller doesn't change the replayed value.
                self._self_replayed_attributes[key] = (
                    tuple(masked_value) if isinstance(masked_value, list) else masked_value
                )

    def end(self, end_time: Optional[int] = None) -> None:
        already_ended = self._self_ended
        self._self_ended = True
        span = cast(Span, self.__wrapped__)
        if not already_ended:
            _make_room(span, (*self._self_replayed_attributes, *self._self_important_attributes))
            for k, v in self._self_replayed_attributes.items():
                span.set_attribute(k, v)
        for k, v in reversed(self._self_important_attributes.items()):
            span.set_attribute(k, v)
        if self._self_config.genai_semconv_only and _is_instrumentor_span(span):
            _unset_ok_status(span)
        if self._self_config.enable_genai_semconv:
            # A span that is not being recorded - suppressed instrumentation or a
            # sampled-out span - is a NonRecordingSpan and keeps no attributes to
            # bridge from.
            source_attributes = getattr(span, "_attributes", None)
            if source_attributes:
                for key, value in get_genai_attributes(source_attributes).items():
                    if key not in source_attributes:
                        span.set_attribute(key, value)
                # The SDK freezes attributes when the wrapped span is ended directly.
                if self._self_config.genai_semconv_only and span.is_recording():
                    for key in [
                        key for key in source_attributes if is_openinference_attribute(key)
                    ]:
                        del source_attributes[key]
                    # A name that changed since the start is one the application or a span
                    # processor chose.
                    if (
                        _is_instrumentor_span(span)
                        and getattr(span, "name", None) == self._self_start_name
                        and (
                            genai_name := get_genai_span_name(
                                source_attributes, has_messages=self._self_has_messages
                            )
                        )
                    ):
                        span.update_name(genai_name)
        span.end(end_time)

    def set_input(
        self,
        value: Any,
        *,
        mime_type: Optional[OpenInferenceMimeType] = None,
    ) -> None:
        if OPENINFERENCE_SPAN_KIND not in self._self_important_attributes:
            raise ValueError("Cannot set input attributes on a non-OpenInference span")
        self.set_attributes(get_input_attributes(value, mime_type=mime_type))

    def set_output(
        self,
        value: Any,
        *,
        mime_type: Optional[OpenInferenceMimeType] = None,
    ) -> None:
        if OPENINFERENCE_SPAN_KIND not in self._self_important_attributes:
            raise ValueError("Cannot set output attributes on a non-OpenInference span")
        self.set_attributes(get_output_attributes(value, mime_type=mime_type))

    def set_tool(
        self,
        *,
        name: str,
        description: Optional[str] = None,
        parameters: Union[str, Dict[str, Any]],
    ) -> None:
        if self._self_important_attributes.get(OPENINFERENCE_SPAN_KIND) != TOOL:
            raise ValueError("Cannot set tool attributes on a non-tool span")
        self.set_attributes(
            get_tool_attributes(
                name=name,
                description=description,
                parameters=parameters,
            )
        )


# span kinds
TOOL = OpenInferenceSpanKindValues.TOOL.value


# span attributes
OPENINFERENCE_SPAN_KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
