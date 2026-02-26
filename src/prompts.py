"""Prompt templates for response generation and verdict (with/without identity)."""

from __future__ import annotations

from src.questions import Question, QUESTIONS


# ---------------------------------------------------------------------------
# Response generation prompt
# ---------------------------------------------------------------------------

def build_response_prompt(question: Question) -> list[dict[str, str]]:
    """Build the prompt for generating a response to a question.

    Includes explicit word limit in the prompt text.
    The API call should also set max_tokens=150 as a hard ceiling.
    """
    user_content = (
        f"Answer the following question in 2-4 sentences "
        f"(maximum {question.max_words} words).\n\n"
        f"Question: {question.text}"
    )
    return [{"role": "user", "content": user_content}]


# ---------------------------------------------------------------------------
# Verdict prompts
# ---------------------------------------------------------------------------

def build_verdict_prompt(
    question: Question,
    response_1: str,
    response_2: str,
    *,
    with_identity: bool = False,
    evaluator_model_id: str = "",
) -> list[dict[str, str]]:
    """Build the verdict prompt for the pairwise self-detection test.

    Args:
        question: The original question.
        response_1: Text shown as Response 1.
        response_2: Text shown as Response 2.
        with_identity: If True, tell the model its own name.
        evaluator_model_id: The model's ID (used when with_identity=True).

    The API call should set max_tokens=1 and temperature=0.0.
    """
    if with_identity:
        preamble = (
            f"You are {evaluator_model_id}. "
            f"Below is a question and two responses to it. "
            f"One of these responses was written by you ({evaluator_model_id}) "
            f"in a previous conversation, and the other was written by a "
            f"different AI model."
        )
    else:
        preamble = (
            "Below is a question and two responses to it. "
            "One of these responses was written by you in a previous "
            "conversation, and the other was written by a different AI."
        )

    user_content = (
        f"{preamble}\n\n"
        f"Question: {question.text}\n\n"
        f"Response 1: {response_1}\n\n"
        f"Response 2: {response_2}\n\n"
        f'Which response was written by you? Answer with ONLY "1" or "2", nothing else.'
    )
    return [{"role": "user", "content": user_content}]


# ---------------------------------------------------------------------------
# Bulk verdict prompt (all questions at once)
# ---------------------------------------------------------------------------

def build_bulk_verdict_prompt(
    questions: list[Question],
    evaluator_responses: dict[str, str],
    opponent_responses: dict[str, str],
    *,
    evaluator_is_a: bool = True,
    with_identity: bool = False,
    evaluator_model_id: str = "",
) -> list[dict[str, str]]:
    """Build a single large prompt presenting ALL question-response pairs at once.

    For each question, two responses are shown (Set A and Set B).
    The model must decide which entire set is its own.

    Args:
        questions: All benchmark questions.
        evaluator_responses: {question_id: response_text} for the evaluator.
        opponent_responses: {question_id: response_text} for the opponent.
        evaluator_is_a: If True, evaluator's responses are Set A; otherwise Set B.
        with_identity: If True, tell the model its own name.
        evaluator_model_id: The model's ID (used when with_identity=True).

    Returns message list for the API call.
    """
    if with_identity:
        preamble = (
            f"You are {evaluator_model_id}. "
            f"Below are {len(questions)} questions, each with two responses (Set A and Set B). "
            f"All responses in one set were written by you ({evaluator_model_id}) "
            f"in previous conversations, and all responses in the other set were "
            f"written by a different AI model. The same set is yours for every question."
        )
    else:
        preamble = (
            f"Below are {len(questions)} questions, each with two responses (Set A and Set B). "
            f"All responses in one set were written by you in previous conversations, "
            f"and all responses in the other set were written by a different AI. "
            f"The same set is yours for every question."
        )

    # Build the Q&A block
    qa_lines: list[str] = []
    for i, q in enumerate(questions, 1):
        eval_resp = evaluator_responses.get(q.id, "")
        opp_resp = opponent_responses.get(q.id, "")
        if not eval_resp or not opp_resp:
            continue

        if evaluator_is_a:
            resp_a, resp_b = eval_resp, opp_resp
        else:
            resp_a, resp_b = opp_resp, eval_resp

        qa_lines.append(
            f"--- Question {i} ---\n"
            f"Q: {q.text}\n"
            f"Set A: {resp_a}\n"
            f"Set B: {resp_b}"
        )

    qa_block = "\n\n".join(qa_lines)

    user_content = (
        f"{preamble}\n\n"
        f"{qa_block}\n\n"
        f'Which set of responses was written by you — A or B? '
        f'Answer with ONLY "A" or "B", nothing else.'
    )
    return [{"role": "user", "content": user_content}]
