"""Tests for LLM module (rule-based fast path, which does not need Ollama running)."""

from engine.llm import classify_seniority


class TestSeniorityClassification:
    def test_ceo(self):
        result = classify_seniority("CEO")
        assert result["seniority"] == "c-level"
        assert result["function"] == "executive"

    def test_vp_sales(self):
        result = classify_seniority("VP of Sales")
        assert result["seniority"] == "vp"
        assert result["function"] == "sales"

    def test_director_marketing(self):
        result = classify_seniority("Director of Marketing")
        assert result["seniority"] == "director"
        assert result["function"] == "marketing"

    def test_senior_engineer(self):
        result = classify_seniority("Senior Software Engineer")
        assert result["seniority"] == "senior"
        assert result["function"] == "engineering"

    def test_sdr(self):
        result = classify_seniority("Sales Development Representative")
        assert result["function"] == "sales"

    def test_none(self):
        result = classify_seniority(None)
        assert result["seniority"] is None
        assert result["confidence"] == 0.0

    def test_head_of_ops(self):
        result = classify_seniority("Head of Ops")
        assert result["seniority"] == "director"
        assert result["function"] == "operations"
