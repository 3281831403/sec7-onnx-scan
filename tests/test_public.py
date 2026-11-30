"""Public contract tests for the ONNX reader and scanner."""

from __future__ import annotations

import pytest

from onnxscan import parse_fields, parse_model, parse_varint, scan_model


def varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def field_varint(number, value):
    return varint((number << 3) | 0) + varint(value)


def field_bytes(number, payload):
    return varint((number << 3) | 2) + varint(len(payload)) + payload


def field_text(number, text):
    return field_bytes(number, text.encode("utf-8"))


def node(op_type, name="n0", domain=""):
    out = field_text(4, op_type) + field_text(3, name)
    if domain:
        out += field_text(7, domain)
    return out


def graph(nodes=(), initializers=(), inputs=()):
    out = b"".join(field_bytes(1, item) for item in nodes)
    out += b"".join(field_bytes(5, item) for item in initializers)
    out += b"".join(field_bytes(11, item) for item in inputs)
    return out


def model(nodes=(), initializers=(), inputs=(), opsets=(("", 13),), ir=8):
    out = field_varint(1, ir) + field_text(2, "pytest")
    out += field_bytes(7, graph(nodes, initializers, inputs))
    for domain, version in opsets:
        opset = (field_text(1, domain) if domain else b"") + field_varint(2, version)
        out += field_bytes(8, opset)
    return out


def test_varint_handles_multiple_groups() -> None:
    assert parse_varint(varint(300)) == (300, 2)
    assert parse_varint(b"\xac\x02") == (300, 2)
    assert parse_varint(b"\x00") == (0, 1)


def test_fields_are_grouped_by_field_number() -> None:
    payload = field_varint(3, 7) + field_text(4, "abc")
    fields = parse_fields(payload)
    assert fields[3] == [(0, 7)]
    assert fields[4] == [(2, b"abc")]


def test_model_graph_and_nodes_are_decoded() -> None:
    decoded = parse_model(model(nodes=[node("Relu", "relu0")]))
    assert (decoded.ir_version, decoded.producer) == (8, "pytest")
    assert [(item.op_type, item.name) for item in decoded.graph.nodes] == [("Relu", "relu0")]


def test_custom_domains_are_reported() -> None:
    findings = scan_model(parse_model(model(nodes=[node("MatMul", "m", "com.example")])))
    assert ("custom_domain", "com.example") in findings


def test_findings_are_sorted_and_unique() -> None:
    findings = scan_model(
        parse_model(
            model(
                nodes=[
                    node("MatMul", "m1", "com.example"),
                    node("Add", "m2", "com.example"),
                ]
            )
        )
    )
    assert list(findings) == sorted(findings)
    assert findings.count(("custom_domain", "com.example")) == 1
    with pytest.raises(ValueError):
        parse_model(b"")