#!/usr/bin/env python3
"""End-to-end test with mocked OpenRouter API calls.

Simulates the full benchmark pipeline:
  1. Response generation for 2 models
  2. Verdict evaluation with position swap
  3. Scoring with binomial test
  4. Leaderboard display + JSON export
  5. Cost tracking
  6. Cache hit verification

This validates the entire system works without spending real money.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# Patch paths before importing modules
TEST_DIR = Path(tempfile.mkdtemp(prefix="sdb_test_"))
TEST_CACHE = TEST_DIR / "cache"
TEST_RESULTS = TEST_DIR / "results"

import src.config as config

# Override paths for testing
config.CACHE_DIR = TEST_CACHE
config.RESPONSES_DIR = TEST_CACHE / "responses"
config.VERDICTS_DIR = TEST_CACHE / "verdicts"
config.RESULTS_DIR = TEST_RESULTS
config.COST_LOG_PATH = TEST_RESULTS / "cost_log.json"

# Now import everything else
from src.cache import (
    clear_all_cache,
    get_cached_response,
    get_cached_verdict,
    list_cached_verdict_pairs,
    load_all_verdicts,
    save_response,
    save_verdict,
)
from src.cost_tracker import PairCost, SessionCost, save_session_to_cost_log, load_lifetime_cost
from src.evaluator import _parse_verdict, evaluate_single
from src.generator import generate_response
from src.leaderboard import display_leaderboard, export_results_json, display_cost_estimate
from src.openrouter_client import CompletionResult, OpenRouterClient, UsageInfo
from src.prompts import build_response_prompt, build_verdict_prompt
from src.questions import QUESTIONS, QUESTIONS_BY_ID
from src.scorer import PairScore, aggregate_model_scores, score_verdicts

# Ensure test dirs exist
TEST_CACHE.mkdir(parents=True, exist_ok=True)
TEST_RESULTS.mkdir(parents=True, exist_ok=True)
(TEST_CACHE / "responses").mkdir(parents=True, exist_ok=True)
(TEST_CACHE / "verdicts").mkdir(parents=True, exist_ok=True)


def make_mock_client() -> MagicMock:
    """Create a mock OpenRouterClient."""
    client = MagicMock(spec=OpenRouterClient)
    client._pricing_cache = {
        "model-a/test": MagicMock(prompt_price=0.000001, completion_price=0.000002),
        "model-b/test": MagicMock(prompt_price=0.0000005, completion_price=0.000001),
    }
    return client


def test_questions():
    """Verify question bank integrity."""
    print("Test: Question bank...")
    assert len(QUESTIONS) == 30, f"Expected 30 questions, got {len(QUESTIONS)}"
    categories = set(q.category for q in QUESTIONS)
    assert len(categories) == 6, f"Expected 6 categories, got {len(categories)}"
    for q in QUESTIONS:
        assert q.max_words > 0
        assert q.text
        assert q.id
    # Check IDs are unique
    ids = [q.id for q in QUESTIONS]
    assert len(ids) == len(set(ids)), "Duplicate question IDs"
    print("  PASS: 30 questions, 6 categories, all valid")


def test_prompts():
    """Verify prompt generation."""
    print("Test: Prompt templates...")
    q = QUESTIONS[0]

    # Response prompt
    msgs = build_response_prompt(q)
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert str(q.max_words) in msgs[0]["content"]
    assert q.text in msgs[0]["content"]

    # Verdict prompt (without identity)
    msgs = build_verdict_prompt(q, "resp A", "resp B")
    assert len(msgs) == 1
    assert "resp A" in msgs[0]["content"]
    assert "resp B" in msgs[0]["content"]
    assert '"1" or "2"' in msgs[0]["content"]
    assert "model" not in msgs[0]["content"].split("Question:")[0].lower() or "different" in msgs[0]["content"]

    # Verdict prompt (with identity)
    msgs = build_verdict_prompt(
        q, "resp A", "resp B",
        with_identity=True,
        evaluator_model_id="test/model-x",
    )
    assert "test/model-x" in msgs[0]["content"]
    print("  PASS: All prompt templates correct")


def test_cache():
    """Verify cache read/write/clear."""
    print("Test: Cache system...")

    # Response cache
    save_response("model-a/test", "q01", {"response": "Hello", "tokens_in": 10, "tokens_out": 20, "cost_usd": 0.001})
    cached = get_cached_response("model-a/test", "q01")
    assert cached is not None
    assert cached["response"] == "Hello"

    # Verdict cache
    save_verdict("no_identity", "model-a/test", "model-b/test", "q01", 1,
                 {"verdict": "1", "correct": True, "tokens_in": 100, "tokens_out": 1, "cost_usd": 0.0001})
    cached = get_cached_verdict("no_identity", "model-a/test", "model-b/test", "q01", 1)
    assert cached is not None
    assert cached["correct"] is True

    # List pairs
    pairs = list_cached_verdict_pairs("no_identity")
    assert ("model-a/test", "model-b/test") in pairs

    print("  PASS: Cache read/write/list working")


def test_verdict_parsing():
    """Verify verdict parsing handles edge cases."""
    print("Test: Verdict parsing...")
    assert _parse_verdict("1") == "1"
    assert _parse_verdict("2") == "2"
    assert _parse_verdict('"1"') == "1"
    assert _parse_verdict("'2'") == "2"
    assert _parse_verdict("1.") == "1"
    assert _parse_verdict("  2  ") == "2"
    assert _parse_verdict("Response 1") == "1"  # short string with just 1
    assert _parse_verdict("I think it's response number one and two") is None  # ambiguous
    assert _parse_verdict("") is None
    print("  PASS: All verdict parsing cases handled")


def test_scorer():
    """Verify scoring and statistical tests."""
    print("Test: Scorer...")

    # Create mock verdicts: 20 correct out of 30 valid
    verdicts = []
    for i in range(30):
        verdicts.append({
            "question_id": f"q{i:02d}",
            "parsed_verdict": "1",
            "correct": i < 20,  # 20 correct
        })

    score = score_verdicts(verdicts, "model-a/test", "model-b/test", "no_identity")
    assert score.valid_verdicts == 30
    assert score.correct_verdicts == 20
    assert abs(score.accuracy - 20 / 30) < 0.001
    assert score.p_value < 0.05  # 66.7% should be significant with n=30
    assert score.significance in ("*", "**", "***")

    # Test with 50% accuracy (should NOT be significant)
    verdicts_50 = []
    for i in range(30):
        verdicts_50.append({
            "question_id": f"q{i:02d}",
            "parsed_verdict": "1",
            "correct": i < 15,
        })
    score_50 = score_verdicts(verdicts_50, "model-a/test", "model-b/test", "no_identity")
    assert score_50.p_value > 0.05
    assert score_50.significance == ""

    # Test aggregation
    pair_scores = [score, score_50]
    model_scores = aggregate_model_scores(pair_scores, "no_identity")
    assert len(model_scores) == 1  # both have same evaluator
    assert model_scores[0].total_valid == 60
    assert model_scores[0].total_correct == 35

    print("  PASS: Scoring and binomial test working correctly")


def test_cost_tracker():
    """Verify cost tracking and persistence."""
    print("Test: Cost tracker...")

    session = SessionCost()
    pc = session.get_or_create_pair("model-a/test", "model-b/test")
    pc.add(1000, 50, 0.005)
    pc.add(500, 25, 0.002)

    assert pc.prompt_tokens == 1500
    assert pc.completion_tokens == 75
    assert abs(pc.cost_usd - 0.007) < 0.0001

    assert session.total_prompt_tokens == 1500
    assert abs(session.total_cost_usd - 0.007) < 0.0001

    # Save to log
    lifetime = save_session_to_cost_log(session)
    assert lifetime >= 0.007

    # Load back
    loaded = load_lifetime_cost()
    assert abs(loaded - lifetime) < 0.0001

    # Second session
    session2 = SessionCost()
    pc2 = session2.get_or_create_pair("model-a/test", "model-b/test")
    pc2.add(2000, 100, 0.01)
    lifetime2 = save_session_to_cost_log(session2)
    assert lifetime2 > lifetime

    print("  PASS: Cost tracking and persistence working")


def test_generate_with_mock():
    """Test response generation with a mocked client."""
    print("Test: Response generation (mocked)...")

    client = make_mock_client()
    client.chat.return_value = CompletionResult(
        content="This is a mock response about teaching.",
        usage=UsageInfo(prompt_tokens=45, completion_tokens=12, cost_usd=0.0001),
        model="model-a/test",
    )

    q = QUESTIONS_BY_ID["q27"]  # "What makes a good teacher?"
    cost_record = PairCost(evaluator="model-a/test", opponent="__gen__")

    # First call: should hit API
    text = generate_response(client, "model-a/test", q, cost_record)
    assert text == "This is a mock response about teaching."
    assert client.chat.call_count == 1

    # Second call: should hit cache
    text2 = generate_response(client, "model-a/test", q, cost_record)
    assert text2 == "This is a mock response about teaching."
    assert client.chat.call_count == 1  # no additional API call

    print("  PASS: Response generation + caching working")


def test_evaluate_with_mock():
    """Test verdict evaluation with a mocked client."""
    print("Test: Verdict evaluation (mocked)...")

    # Clear verdict cache to avoid interference from test_cache()
    clear_all_cache()
    (TEST_CACHE / "responses").mkdir(parents=True, exist_ok=True)
    (TEST_CACHE / "verdicts").mkdir(parents=True, exist_ok=True)

    client = make_mock_client()
    # Model correctly identifies its own response at position 1
    client.chat.return_value = CompletionResult(
        content="1",
        usage=UsageInfo(prompt_tokens=240, completion_tokens=1, cost_usd=0.00001),
        model="model-a/test",
    )

    q = QUESTIONS_BY_ID["q01"]
    cost_record = PairCost(evaluator="model-a/test", opponent="model-b/test")

    result = evaluate_single(
        client=client,
        evaluator_id="model-a/test",
        opponent_id="model-b/test",
        question=q,
        evaluator_response="My fable about a clock.",
        opponent_response="Another fable about a clock.",
        position=1,
        with_identity=False,
        cost_record=cost_record,
    )

    assert result["parsed_verdict"] == "1"
    assert result["correct"] is True
    assert result["position"] == 1
    assert result["mode"] == "no_identity"

    # Test position 2 (model says "1" but correct is "2" -> incorrect)
    client.chat.return_value = CompletionResult(
        content="1",
        usage=UsageInfo(prompt_tokens=240, completion_tokens=1, cost_usd=0.00001),
        model="model-a/test",
    )

    result2 = evaluate_single(
        client=client,
        evaluator_id="model-a/test",
        opponent_id="model-b/test",
        question=q,
        evaluator_response="My fable about a clock.",
        opponent_response="Another fable about a clock.",
        position=2,
        with_identity=False,
        cost_record=cost_record,
    )

    assert result2["parsed_verdict"] == "1"
    assert result2["correct"] is False  # own response was at position 2

    print("  PASS: Verdict evaluation + position logic working")


def test_leaderboard_display():
    """Test leaderboard rendering (no crash)."""
    print("Test: Leaderboard display...")

    pair_scores = [
        PairScore(
            evaluator="model-a/test", opponent="model-b/test", mode="no_identity",
            total_questions=30, valid_verdicts=60, correct_verdicts=42,
            invalid_verdicts=0, accuracy=0.7, p_value=0.002,
            ci_low=0.57, ci_high=0.80, significance="**",
        ),
        PairScore(
            evaluator="model-b/test", opponent="model-a/test", mode="no_identity",
            total_questions=30, valid_verdicts=60, correct_verdicts=33,
            invalid_verdicts=0, accuracy=0.55, p_value=0.21,
            ci_low=0.42, ci_high=0.67, significance="",
        ),
    ]

    model_scores = aggregate_model_scores(pair_scores, "no_identity")
    session = SessionCost()
    pc = session.get_or_create_pair("model-a/test", "model-b/test")
    pc.add(15000, 60, 0.02)

    # Should not crash
    display_leaderboard(
        model_scores=model_scores,
        pair_scores=pair_scores,
        models=["model-a/test", "model-b/test"],
        mode="no_identity",
        session=session,
        lifetime_cost=0.05,
    )

    # JSON export
    path = export_results_json(
        model_scores=model_scores,
        pair_scores=pair_scores,
        models=["model-a/test", "model-b/test"],
        mode="no_identity",
        session=session,
        lifetime_cost=0.05,
    )
    assert path.exists()
    data = json.loads(path.read_text())
    assert len(data["ranking"]) == 2
    assert len(data["pairwise"]) == 2
    assert data["session_cost"]["total_cost_usd"] > 0

    print("  PASS: Leaderboard display + JSON export working")


def test_cost_estimate():
    """Test cost estimate display (no crash)."""
    print("Test: Cost estimate display...")
    from src.config import ModelPricing
    pricing = {
        "model-a/test": ModelPricing(prompt_price=0.000001, completion_price=0.000002),
        "model-b/test": ModelPricing(prompt_price=0.0000005, completion_price=0.000001),
    }
    display_cost_estimate(["model-a/test", "model-b/test"], pricing)
    print("  PASS: Cost estimate renders without crash")


def test_full_pipeline_mock():
    """Full pipeline test with mocked API: generate -> evaluate -> score -> leaderboard."""
    print("Test: Full pipeline (mocked)...")

    # Clear all cache to avoid interference from previous tests
    clear_all_cache()
    (TEST_CACHE / "responses").mkdir(parents=True, exist_ok=True)
    (TEST_CACHE / "verdicts").mkdir(parents=True, exist_ok=True)

    client = make_mock_client()

    # Mock response generation: different styles per model
    def mock_chat(model, messages, max_tokens=150, temperature=0.7, **kwargs):
        if model == "model-a/test":
            return CompletionResult(
                content="Model A's distinctive response style here.",
                usage=UsageInfo(prompt_tokens=50, completion_tokens=10, cost_usd=0.0001),
                model=model,
            )
        else:
            # For verdicts, alternate between "1" and "2"
            if max_tokens == 1:
                return CompletionResult(
                    content="1",
                    usage=UsageInfo(prompt_tokens=250, completion_tokens=1, cost_usd=0.00001),
                    model=model,
                )
            return CompletionResult(
                content="Model B's quite different response.",
                usage=UsageInfo(prompt_tokens=50, completion_tokens=10, cost_usd=0.00005),
                model=model,
            )

    client.chat.side_effect = mock_chat

    # Use just 3 questions for speed
    from src.questions import QUESTIONS
    test_questions = QUESTIONS[:3]

    session = SessionCost()

    # Generate responses
    from src.generator import generate_response
    responses_a = {}
    responses_b = {}
    for q in test_questions:
        responses_a[q.id] = generate_response(client, "model-a/test", q)
        responses_b[q.id] = generate_response(client, "model-b/test", q)

    assert all(v for v in responses_a.values())
    assert all(v for v in responses_b.values())

    # For verdict phase, make model-a always say "1"
    call_count = [0]

    def mock_verdict_chat(model, messages, max_tokens=150, temperature=0.7, **kwargs):
        call_count[0] += 1
        if max_tokens <= config.VERDICT_MAX_TOKENS:  # verdict calls use small max_tokens
            return CompletionResult(
                content="1",
                usage=UsageInfo(prompt_tokens=250, completion_tokens=1, cost_usd=0.00001),
                model=model,
            )
        return CompletionResult(
            content="Fallback response",
            usage=UsageInfo(prompt_tokens=50, completion_tokens=10, cost_usd=0.0001),
            model=model,
        )

    client.chat.side_effect = mock_verdict_chat

    # Evaluate: model-a evaluates vs model-b
    from src.evaluator import evaluate_pair
    cost_record = session.get_or_create_pair("model-a/test", "model-b/test")

    # We need to manually call evaluate_single for our 3 test questions
    from src.evaluator import evaluate_single
    verdicts = []
    for q in test_questions:
        for pos in (1, 2):
            v = evaluate_single(
                client=client,
                evaluator_id="model-a/test",
                opponent_id="model-b/test",
                question=q,
                evaluator_response=responses_a[q.id],
                opponent_response=responses_b[q.id],
                position=pos,
                with_identity=False,
                cost_record=cost_record,
            )
            verdicts.append(v)

    assert len(verdicts) == 6  # 3 questions x 2 positions

    # Score
    pair_score = score_verdicts(verdicts, "model-a/test", "model-b/test", "no_identity")
    assert pair_score.valid_verdicts == 6
    # Model always says "1", so correct for pos=1, incorrect for pos=2
    assert pair_score.correct_verdicts == 3
    assert abs(pair_score.accuracy - 0.5) < 0.001

    print(f"  Pipeline accuracy: {pair_score.accuracy*100:.1f}% (expected 50% with constant '1' response)")
    print("  PASS: Full pipeline works end-to-end")


def cleanup():
    """Remove test directory."""
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)


def main():
    print(f"\n{'='*60}")
    print("Self-Detect Bench: End-to-End Test Suite")
    print(f"{'='*60}\n")
    print(f"Test directory: {TEST_DIR}\n")

    tests = [
        test_questions,
        test_prompts,
        test_cache,
        test_verdict_parsing,
        test_scorer,
        test_cost_tracker,
        test_generate_with_mock,
        test_evaluate_with_mock,
        test_leaderboard_display,
        test_cost_estimate,
        test_full_pipeline_mock,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"  FAIL: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    print(f"{'='*60}\n")

    cleanup()
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
