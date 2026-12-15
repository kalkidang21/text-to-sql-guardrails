"""
Chunk 2 (Sub-step 2a): Input Safety Checkpoint - Basic Input Validation.

Before sending a user's question to the AI, we check basic rules:
- Is the question empty?
- Is it too short to be a real question?
- Is it way too long (which could waste AI cost or hide an attack)?
"""

from dataclasses import dataclass

MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 500


@dataclass
class InputCheckResult:
    """Simple box that holds whether a check passed and why."""

    allowed: bool
    reason: str


def check_basic_input(question: str) -> InputCheckResult:
    """Check that the user's question is non-empty and a reasonable length."""
    cleaned = question.strip()

    if len(cleaned) == 0:
        return InputCheckResult(
            allowed=False,
            reason="Question is empty. Please ask a question about the database.",
        )

    if len(cleaned) < MIN_QUESTION_LENGTH:
        return InputCheckResult(
            allowed=False,
            reason="Question is too short. Please provide more detail.",
        )

    if len(cleaned) > MAX_QUESTION_LENGTH:
        return InputCheckResult(
            allowed=False,
            reason=f"Question is too long (max {MAX_QUESTION_LENGTH} characters).",
        )

    return InputCheckResult(allowed=True, reason="Basic input check passed.")


if __name__ == "__main__":
    test_questions = [
        "",
        "hi",
        "Show total revenue from completed orders",
        "x" * 600,
    ]

    for q in test_questions:
        preview = q if len(q) <= 50 else q[:50] + "..."
        result = check_basic_input(q)
        print(f"Input: '{preview}'")
        print(f"  -> allowed={result.allowed} | {result.reason}\n")
