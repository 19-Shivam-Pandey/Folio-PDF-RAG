"""Check whether a quantity or location actually answers the question."""
from dataclasses import replace
from pathlib import Path

import pytest

from rag_core.answers import UNKNOWN, answer
from rag_core.config import Settings
from rag_core.ingest import extract


@pytest.mark.parametrize("filename,question,want", [
    ("expenses.pdf", "How many travel expense claims can I submit?", None),
    ("equipment.pdf", "How many laptops?", None),
    ("expenses.pdf", "Where should I submit travel expense claims?", None),
    ("expenses.pdf", "How many days do I have to submit travel expense claims?", "14 calendar days"),
    ("equipment.pdf", "Where should I collect loan laptops?", "service desk on level three"),
    ("equipment.pdf", "Where should I return my laptop and charger?", "service desk on level three"),
])
def test_question_type(filename, question, want):
    path = Path(__file__).resolve().parents[1] / "samples" / filename
    _, _, pieces = extract(filename, "application/pdf", path.read_bytes())
    hits = [dict(chunk_id=i, page=page, document=filename, document_id="fixture", body=text)
            for i, (page, text) in enumerate(pieces, 1)]
    result, sources = answer(replace(Settings.read(None), provider="offline"), question, hits)
    if want is None:
        assert (result, sources) == (UNKNOWN, [])
    else:
        assert want in result and sources[0]["document"] == filename


@pytest.mark.parametrize("line,expected", [
    ("Each employee may borrow two laptops.", True),
    ("Each employee may borrow laptops for two weeks.", False),
    ("You may borrow up to 15 laptops.", True),
    ("You may borrow laptops from floor 15.", False),
])
def test_counted_object(line, expected):
    item = dict(chunk_id=1, document="policy.pdf", document_id="test", page=1, body=line)
    result, sources = answer(replace(Settings.read(None), provider="offline"),
                             "How many laptops may I borrow?", [item])
    assert (result != UNKNOWN) == expected
    assert bool(sources) == expected
