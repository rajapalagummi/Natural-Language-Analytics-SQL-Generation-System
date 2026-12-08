import os
import sys
import urllib.request
import pandas as pd
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import text_to_sql
from src.text_to_sql import extract_sql, matches_reference, call_ollama, TEST_SET


def test_extract_stops_before_trailing_explanation():
    response = "SELECT a FROM t GROUP BY a ORDER BY a DESC LIMIT 1; ``` This query selects the top a."
    assert extract_sql(response) == "SELECT a FROM t GROUP BY a ORDER BY a DESC LIMIT 1"


def test_extract_from_fenced_block_after_steps():
    response = "1. Tables: shots\n2. we select the columns\n```sql\nSELECT team_name,\n  COUNT(*) FROM shots\nGROUP BY team_name\n```\nDone."
    assert extract_sql(response) == "SELECT team_name, COUNT(*) FROM shots GROUP BY team_name"


def test_extract_stops_at_blank_line():
    assert extract_sql("SELECT x FROM t\n\nThis returns x.") == "SELECT x FROM t"


def test_top_match_accepts_ties():
    ref = pd.DataFrame({"player_name": ["A", "B", "C"], "v": [6, 6, 5]})
    assert matches_reference(pd.DataFrame({"player_name": ["B"], "goals": [6]}), ref, "top")
    assert not matches_reference(pd.DataFrame({"player_name": ["C"], "goals": [5]}), ref, "top")


def test_all_match_is_scale_invariant_and_needs_every_entity():
    ref = pd.DataFrame({"team_name": ["X", "Y", "Z"], "v": [0.10, 0.12, 0.08]})
    assert matches_reference(pd.DataFrame({"team_name": ["Z", "X", "Y"], "pct": [8.0, 10.0, 12.0]}), ref, "all")
    assert not matches_reference(pd.DataFrame({"team_name": ["X", "Y"], "pct": [10.0, 12.0]}), ref, "all")
    assert not matches_reference(pd.DataFrame({"team_name": ["X", "Y", "Z"], "pct": [12.0, 8.0, 10.0]}), ref, "all")


def test_failed_query_is_not_correct():
    ref = pd.DataFrame({"player_name": ["A"], "v": [1]})
    assert not matches_reference(None, ref, "top")


def test_ollama_failure_raises_instead_of_falling_back(monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionRefusedError("down")
    monkeypatch.setattr(urllib.request, "urlopen", down)
    with pytest.raises(ConnectionRefusedError):
        call_ollama("SELECT")
    assert not hasattr(text_to_sql, "_fallback_sql")


def test_every_question_has_reference_queries():
    assert len(TEST_SET) == 8
    for question, check, references in TEST_SET:
        assert check in ("top", "all")
        assert references and all(r.startswith("SELECT") for r in references)
