"""Accuracy metrics for document question answering."""

from collections.abc import Sequence

ANLS_THRESHOLD = 0.5


def normalize(text: str) -> str:
    """
    The goal of this function is to make the comparison of two answers
    insensitive to case and to repeated whitespace

    Arguments:
        -text: str: The answer to normalize
    Returns:
        -normalized: str: The normalized answer
    """
    return " ".join(text.lower().split())


def levenshtein(first: str, second: str) -> int:
    """
    The goal of this function is to count the minimum number of character
    insertions, deletions and substitutions between two strings

    Arguments:
        -first: str: The first string
        -second: str: The second string
    Returns:
        -distance: int: The edit distance
    """
    previous = list(range(len(second) + 1))
    for i, char_first in enumerate(first, start=1):
        current = [i]
        for j, char_second in enumerate(second, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_first != char_second),
                )
            )
        previous = current
    return previous[-1]


def anls(
    prediction: str, answers: Sequence[str], threshold: float = ANLS_THRESHOLD
) -> float:
    """
    The goal of this function is to score one prediction with the ANLS
    (Average Normalized Levenshtein Similarity), the official DocVQA metric.
    It tolerates small reading mistakes, but gives 0 to an answer whose
    normalized distance to every reference reaches the threshold. The dataset
    score is the mean over the questions

    Arguments:
        -prediction: str: The answer of the model
        -answers: Sequence[str]: The accepted answers, the best match is kept
        -threshold: float: The normalized distance from which the score is 0
    Returns:
        -score: float: The score, between 0 and 1
    """
    if not answers:
        raise ValueError("At least one reference answer is required")

    predicted = normalize(prediction)
    best = 0.0
    for answer in map(normalize, answers):
        longest = max(len(predicted), len(answer))
        distance = levenshtein(predicted, answer) / longest if longest else 0.0
        if distance < threshold:
            best = max(best, 1.0 - distance)
    return best


def exact_match(prediction: str, answers: Sequence[str]) -> float:
    """
    The goal of this function is to check whether a prediction is equal to
    one of the accepted answers, after normalization

    Arguments:
        -prediction: str: The answer of the model
        -answers: Sequence[str]: The accepted answers
    Returns:
        -score: float: 1.0 if an answer matches, 0.0 otherwise
    """
    if not answers:
        raise ValueError("At least one reference answer is required")
    return float(normalize(prediction) in map(normalize, answers))
