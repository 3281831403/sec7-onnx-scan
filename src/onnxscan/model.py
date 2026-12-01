"""Minimal ONNX model reader and migration risk scanner.

The reader understands just enough of the protobuf wire format to walk
ModelProto -> GraphProto -> NodeProto / TensorProto / ValueInfoProto.  The
scanner reports custom operator domains, control flow operators, dynamic
input dimensions, oversized initializers and a missing default opset import.
"""

from __future__ import annotations

from dataclasses import dataclass

CONTROL_FLOW = frozenset({"If", "Loop", "Scan"})
STANDARD_DOMAINS = frozenset({"", "ai.onnx"})
ELEMENT_BYTES = {1: 4, 2: 1, 3: 1, 4: 2, 5: 2, 6: 4, 7: 8, 9: 1, 10: 2, 11: 8, 12: 4, 13: 8}
LARGE_ELEMENTS = 1024

WIRE_VARINT = 0
WIRE_64 = 1
WIRE_LENGTH = 2
WIRE_32 = 5


class ModelError(ValueError):
    """Raised when a protobuf payload cannot be decoded."""


@dataclass(frozen=True)
class Node:
    op_type: str
    name: str
    domain: str


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple
    data_type: int
    raw_length: int


@dataclass(frozen=True)
class Input:
    name: str
    dynamic: bool


@dataclass(frozen=True)
class Opset:
    domain: str
    version: int


@dataclass(frozen=True)
class Graph:
    nodes: tuple
    initializers: tuple
    inputs: tuple


@dataclass(frozen=True)
class Model:
    ir_version: int
    producer: str
    opsets: tuple
    graph: Graph


def parse_varint(data, offset=0):
    """Read one little-endian base 128 varint and return it with the next offset."""
    if not isinstance(data, (bytes, bytearray)):
        raise ModelError("payload must be bytes")
    raw = bytes(data)
    value = 0
    shift = 0
    while shift < 64:
        if offset >= len(raw):
            raise ModelError("truncated varint")
        byte = raw[offset]
        offset += 1
        group = byte & 0x7F
        # A 64-bit varint is at most ten bytes; the tenth carries one bit.
        if shift == 63 and group > 1:
            raise ModelError("varint is too long")
        value |= group << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
    raise ModelError("varint is too long")


def parse_fields(data):
    """Split a protobuf message into ``{field: [(wire, value), ...]}``."""
    if not isinstance(data, (bytes, bytearray)):
        raise ModelError("message must be bytes")
    raw = bytes(data)
    fields = {}
    offset = 0
    while offset < len(raw):
        key, offset = parse_varint(raw, offset)
        number = key >> 3
        wire = key & 0x07
        if number == 0:
            raise ModelError("field number zero is invalid")
        if wire == WIRE_VARINT:
            value, offset = parse_varint(raw, offset)
        elif wire == WIRE_LENGTH:
            length, offset = parse_varint(raw, offset)
            if length > len(raw) - offset:
                raise ModelError("length delimited field is truncated")
            end = offset + length
            value = raw[offset:end]
            offset = end
        elif wire == WIRE_64:
            if offset + 8 > len(raw):
                raise ModelError("fixed 64 field is truncated")
            value = raw[offset:offset + 8]
            offset += 8
        elif wire == WIRE_32:
            if offset + 4 > len(raw):
                raise ModelError("fixed 32 field is truncated")
            value = raw[offset:offset + 4]
            offset += 4
        else:
            raise ModelError("wire type %d is not supported" % wire)
        fields.setdefault(number, []).append((wire, value))
    return fields


def _messages(fields, number):
    return [value for wire, value in fields.get(number, ()) if wire == WIRE_LENGTH]


def _text(fields, number):
    """Decode a string field; every occurrence must be valid UTF-8."""
    items = _messages(fields, number)
    decoded = []
    for item in items:
        try:
            decoded.append(item.decode("utf-8"))
        except UnicodeDecodeError:
            raise ModelError("text field is not utf-8")
    return decoded[0] if decoded else ""


def _varint(fields, number, default=0):
    for wire, value in fields.get(number, ()):
        if wire == WIRE_VARINT:
            return value
    return default


def parse_node(data):
    """Decode one NodeProto (name=3, op_type=4, domain=7)."""
    fields = parse_fields(data)
    return Node(
        op_type=_text(fields, 4),
        name=_text(fields, 3),
        domain=_text(fields, 7),
    )


def parse_tensor(data):
    """Decode one TensorProto."""
    fields = parse_fields(data)
    dims = tuple(
        value for wire, value in fields.get(1, ()) if wire == WIRE_VARINT
    )
    raw = _messages(fields, 9)
    return Tensor(
        name=_text(fields, 8),
        dims=dims,
        data_type=_varint(fields, 2),
        raw_length=len(raw[0]) if raw else 0,
    )


def parse_input(data):
    """Decode one ValueInfoProto and report whether any dimension is dynamic."""
    fields = parse_fields(data)
    name = _text(fields, 1)
    dynamic = False
    type_fields = _messages(fields, 2)
    if type_fields:
        tensor = _messages(parse_fields(type_fields[0]), 1)
        if tensor:
            tensor_fields = parse_fields(tensor[0])
            shapes = _messages(tensor_fields, 2)
            if shapes:
                shape_fields = parse_fields(shapes[0])
                for dim in _messages(shape_fields, 1):
                    dim_fields = parse_fields(dim)
                    # A symbolic dim_param or an explicit zero dim_value is dynamic.
                    if _text(dim_fields, 2):
                        dynamic = True
                    if any(
                        wire == WIRE_VARINT and value == 0
                        for wire, value in dim_fields.get(1, ())
                    ):
                        dynamic = True
    return Input(name=name, dynamic=dynamic)


def parse_opset(data):
    """Decode one OperatorSetIdProto."""
    fields = parse_fields(data)
    return Opset(domain=_text(fields, 1), version=_varint(fields, 2))


def parse_graph(data):
    """Decode one GraphProto."""
    fields = parse_fields(data)
    return Graph(
        nodes=tuple(parse_node(item) for item in _messages(fields, 1)),
        initializers=tuple(parse_tensor(item) for item in _messages(fields, 5)),
        inputs=tuple(parse_input(item) for item in _messages(fields, 11)),
    )


def parse_model(data):
    """Decode one ModelProto."""
    fields = parse_fields(data)
    graphs = _messages(fields, 7)
    if not graphs:
        raise ModelError("model has no graph")
    return Model(
        ir_version=_varint(fields, 1),
        producer=_text(fields, 2),
        opsets=tuple(parse_opset(item) for item in _messages(fields, 8)),
        graph=parse_graph(graphs[0]),
    )


def scan_model(model):
    """Return the sorted, de-duplicated findings of one model."""
    if not isinstance(model, Model):
        raise ModelError("scan_model needs a model")
    findings = set()
    # The default opset is the entry whose domain is the empty string.
    if not any(opset.domain == "" for opset in model.opsets):
        findings.add(("missing_opset", "ai.onnx"))
    for node in model.graph.nodes:
        if node.domain not in STANDARD_DOMAINS:
            findings.add(("custom_domain", node.domain))
        if node.op_type in CONTROL_FLOW:
            findings.add(("control_flow", node.op_type))
    for item in model.graph.inputs:
        if item.dynamic:
            findings.add(("dynamic_dim", item.name))
    for tensor in model.graph.initializers:
        elements = 1
        for dim in tensor.dims:
            elements *= dim
        if elements >= LARGE_ELEMENTS:
            findings.add(("large_initializer", tensor.name))
    return tuple(sorted(findings))


def format_findings(findings):
    """Render findings as one stable line each."""
    return "\n".join("%s %s" % (kind, subject) for kind, subject in findings)