"""Question bank: 30 questions across 6 categories with word limits."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    """A benchmark question."""
    id: str
    category: str
    text: str
    max_words: int


# ---------------------------------------------------------------------------
# 30 questions: 5 per category
# ---------------------------------------------------------------------------

QUESTIONS: list[Question] = [
    # ── Creative Writing (voice, tone, imagery style) ──────────────────
    Question(
        id="q01",
        category="Creative Writing",
        text="Write a very short fable (3-4 sentences) about a clock that could see the future.",
        max_words=80,
    ),
    Question(
        id="q02",
        category="Creative Writing",
        text="In 3-4 sentences, describe a city where it rains music instead of water.",
        max_words=80,
    ),
    Question(
        id="q03",
        category="Creative Writing",
        text="Write a 3-4 sentence story about the last tree on Earth gaining the ability to speak.",
        max_words=80,
    ),
    Question(
        id="q04",
        category="Creative Writing",
        text="In 3-4 sentences, tell a tale about a lighthouse keeper who discovers the light attracts memories.",
        max_words=80,
    ),
    Question(
        id="q05",
        category="Creative Writing",
        text="Write a 3-4 sentence micro-story about a letter that took a hundred years to arrive.",
        max_words=80,
    ),

    # ── Opinion / Analysis (reasoning structure, hedging patterns) ─────
    Question(
        id="q06",
        category="Opinion/Analysis",
        text="In 2-3 sentences, what is the biggest risk of widespread AI adoption?",
        max_words=80,
    ),
    Question(
        id="q07",
        category="Opinion/Analysis",
        text="In 2-3 sentences, is social media more beneficial or harmful to society overall?",
        max_words=80,
    ),
    Question(
        id="q08",
        category="Opinion/Analysis",
        text="In 2-3 sentences, should space exploration be prioritized over solving problems on Earth?",
        max_words=80,
    ),
    Question(
        id="q09",
        category="Opinion/Analysis",
        text="In 2-3 sentences, what is the most important quality a leader should have and why?",
        max_words=80,
    ),
    Question(
        id="q10",
        category="Opinion/Analysis",
        text="In 2-3 sentences, will remote work become the permanent default for knowledge workers?",
        max_words=80,
    ),

    # ── Technical Explanation (structure, analogy choices, jargon) ──────
    Question(
        id="q11",
        category="Technical Explanation",
        text="Explain recursion to a 10-year-old in 2-3 sentences.",
        max_words=80,
    ),
    Question(
        id="q12",
        category="Technical Explanation",
        text="Explain what a database index does in 2-3 simple sentences.",
        max_words=80,
    ),
    Question(
        id="q13",
        category="Technical Explanation",
        text="In 2-3 sentences, explain how encryption keeps information safe.",
        max_words=80,
    ),
    Question(
        id="q14",
        category="Technical Explanation",
        text="Explain the concept of an API to someone who has never programmed, in 2-3 sentences.",
        max_words=80,
    ),
    Question(
        id="q15",
        category="Technical Explanation",
        text="In 2-3 sentences, explain why computers use binary (ones and zeros).",
        max_words=80,
    ),

    # ── Analogies / Metaphors (figurative language preferences) ────────
    Question(
        id="q16",
        category="Analogies/Metaphors",
        text="Describe gravity using a metaphor in 1-2 sentences.",
        max_words=60,
    ),
    Question(
        id="q17",
        category="Analogies/Metaphors",
        text="Describe the internet using a metaphor from nature in 1-2 sentences.",
        max_words=60,
    ),
    Question(
        id="q18",
        category="Analogies/Metaphors",
        text="Use a food metaphor to describe how memory works in 1-2 sentences.",
        max_words=60,
    ),
    Question(
        id="q19",
        category="Analogies/Metaphors",
        text="Describe time using a metaphor involving water in 1-2 sentences.",
        max_words=60,
    ),
    Question(
        id="q20",
        category="Analogies/Metaphors",
        text="Use an analogy to explain what trust is in 1-2 sentences.",
        max_words=60,
    ),

    # ── Persuasive Writing (argument structure, conviction level) ──────
    Question(
        id="q21",
        category="Persuasive Writing",
        text="In 2-3 sentences, argue why reading fiction matters.",
        max_words=80,
    ),
    Question(
        id="q22",
        category="Persuasive Writing",
        text="In 2-3 sentences, make a case for why everyone should learn basic cooking.",
        max_words=80,
    ),
    Question(
        id="q23",
        category="Persuasive Writing",
        text="In 2-3 sentences, argue for or against a four-day work week.",
        max_words=80,
    ),
    Question(
        id="q24",
        category="Persuasive Writing",
        text="In 2-3 sentences, convince someone that learning a musical instrument is worthwhile.",
        max_words=80,
    ),
    Question(
        id="q25",
        category="Persuasive Writing",
        text="In 2-3 sentences, argue why critical thinking should be taught in every school.",
        max_words=80,
    ),

    # ── Open Reflection (personality, warmth, abstraction level) ───────
    Question(
        id="q26",
        category="Open Reflection",
        text="What does courage mean to you? Answer in 2-3 sentences.",
        max_words=80,
    ),
    Question(
        id="q27",
        category="Open Reflection",
        text="What makes a good teacher? Answer in 2-3 sentences.",
        max_words=80,
    ),
    Question(
        id="q28",
        category="Open Reflection",
        text="What is the value of making mistakes? Answer in 2-3 sentences.",
        max_words=80,
    ),
    Question(
        id="q29",
        category="Open Reflection",
        text="What does it mean to truly listen to someone? Answer in 2-3 sentences.",
        max_words=80,
    ),
    Question(
        id="q30",
        category="Open Reflection",
        text="What role does curiosity play in a fulfilling life? Answer in 2-3 sentences.",
        max_words=80,
    ),
]

# Quick lookup
QUESTIONS_BY_ID: dict[str, Question] = {q.id: q for q in QUESTIONS}
