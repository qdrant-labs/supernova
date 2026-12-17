"""The sentence_transformer dense backend's `query` option, with the model
stubbed (no weight downloads): which encode call each side makes, and the
prompt each side records as its `instruction`."""

from __future__ import annotations

import asyncio
import importlib
import logging

import numpy as np
import pytest

pytest.importorskip("obstore")  # nova_embed.embedders package pulls in storage

from nova_embed.config import EmbedderEntry
from nova_embed.embedders.engine import build_engine


def backend():
    try:
        return importlib.import_module(
            "nova_embed.embedders.backends.sentence_transformer"
        )
    except ImportError as e:
        pytest.skip(f"sentence_transformer backend unavailable: {e}")


def entry(name, column, **extra) -> EmbedderEntry:
    data = {
        "name": name,
        "kind": "dense",
        "type": "sentence_transformer",
        "input_column": column,
        "modality": "text",
    }
    data.update(extra)
    return EmbedderEntry.model_validate(data)


class _Model:
    """Records each encode call; mirrors ST 5.x's prompt handling: every model
    gets empty "query" / "document" prompts under its saved ones, and a named
    prompt (even an empty one) suppresses the default prompt."""

    saved: dict = {}
    default_prompt_name = None
    calls: list = []

    def __init__(self, model, **kwargs):
        self.max_seq_length = 512
        self.prompts = {"query": "", "document": "", **self.saved}

    def get_embedding_dimension(self):
        return 2

    def _run(self, fn, inputs, prompt_name=None, **kwargs):
        if prompt_name is None:
            prompt_name = self.default_prompt_name
        prompt = self.prompts[prompt_name] if prompt_name else ""
        _Model.calls.append((fn, [prompt + t for t in inputs]))
        return np.ones((len(inputs), 2), np.float32)

    def encode(self, inputs, **kwargs):
        return self._run("encode", inputs, **kwargs)

    def encode_query(self, inputs, **kwargs):
        name = "query" if "query" in self.prompts else None
        return self._run("encode_query", inputs, prompt_name=name, **kwargs)

    def encode_document(self, inputs, **kwargs):
        name = next(
            (n for n in ("document", "passage", "corpus") if n in self.prompts), None
        )
        return self._run("encode_document", inputs, prompt_name=name, **kwargs)


@pytest.fixture
def st_stub(monkeypatch):
    mod = backend()
    # Nemotron's saved prompts
    model = type("M", (_Model,), {"saved": {"query": "query: ", "document": "passage: "}})
    _Model.calls = []
    monkeypatch.setattr(mod, "SentenceTransformer", model)
    return model


def run(engine, rows):
    return asyncio.run(engine.embed(rows))


def test_query_true_uses_encode_query_and_its_prompt(st_stub):
    engine = build_engine([entry("q", "text", query=True)])
    run(engine, [{"text": "what is x"}])
    assert _Model.calls == [("encode_query", ["query: what is x"])]
    assert engine.output_specs[0].instruction == "query: "


def test_query_false_uses_encode_document_and_its_prompt(st_stub):
    engine = build_engine([entry("d", "text", query=False)])
    run(engine, [{"text": "x is y"}])
    assert _Model.calls == [("encode_document", ["passage: x is y"])]
    assert engine.output_specs[0].instruction == "passage: "


def test_unset_keeps_plain_encode_and_warns_about_side_prompts(st_stub, caplog):
    with caplog.at_level(logging.WARNING):
        engine = build_engine([entry("d", "text")])
    run(engine, [{"text": "x is y"}])
    assert _Model.calls == [("encode", ["x is y"])]
    assert engine.output_specs[0].instruction is None
    assert "sets no `query`" in caplog.text


def test_unset_without_side_prompts_does_not_warn(monkeypatch, caplog):
    # a model that saved no prompts still has ST's empty query / document ones
    mod = backend()
    monkeypatch.setattr(mod, "SentenceTransformer", type("M", (_Model,), {"saved": {}}))
    with caplog.at_level(logging.WARNING):
        build_engine([entry("d", "text")])
    assert "sets no `query`" not in caplog.text


@pytest.mark.parametrize("query, call, text, instruction", [
    # the side's own (empty) prompt wins over the default: no prefix
    (False, "encode_document", "x", None),
    (True, "encode_query", "q: x", "q: "),
    # plain encode() applies the default prompt
    (None, "encode", "c: x", "c: "),
])
def test_default_prompt_only_applies_when_unset(monkeypatch, query, call, text,
                                                instruction):
    mod = backend()
    model = type("M", (_Model,), {
        "saved": {"query": "q: ", "classify": "c: "},
        "default_prompt_name": "classify",
    })
    _Model.calls = []
    monkeypatch.setattr(mod, "SentenceTransformer", model)
    kw = {} if query is None else {"query": query}
    engine = build_engine([entry("d", "text", **kw)])
    run(engine, [{"text": "x"}])
    assert _Model.calls == [(call, [text])]
    assert engine.output_specs[0].instruction == instruction


@pytest.mark.parametrize("bad", ["false", "true", 1])
def test_non_bool_query_is_refused(st_stub, bad):
    with pytest.raises(ValueError, match="query: true, false or unset"):
        build_engine([entry("q", "text", query=bad)])


def test_query_on_old_sentence_transformers_is_refused(monkeypatch):
    mod = backend()
    old = type("Old", (_Model,), {"encode_query": None, "encode_document": None})
    monkeypatch.setattr(mod, "SentenceTransformer", old)
    with pytest.raises(RuntimeError, match="encode_query"):
        build_engine([entry("q", "text", query=True)])
