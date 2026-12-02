"""Tests for the matching logic.

They use a tiny fake embedder (word counts hashed into a small vector),
so they run in under a second and never download a model.
"""

import zlib

import numpy as np
import pytest

from llm import is_busy_error
from matcher import clean_text, match, semantic_score, skill_score, split_into_chunks
from skills import find_skills


def fake_embed(texts):
    """Bag-of-words vectors: same words -> same vector."""
    out = np.zeros((len(texts), 64))
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, zlib.crc32(word.encode()) % 64] += 1.0
    return out


RESUME = (
    "Built a churn model in Python with scikit-learn and pandas.\n"
    "Wrote SQL queries to clean and join customer tables.\n"
    "Forecasted Sensex prices with ARIMA time series models."
)
JD = (
    "Build machine learning models in Python with scikit-learn.\n"
    "Write SQL queries to prepare customer data.\n"
    "Deploy models to AWS and monitor them in production."
)


# ---------- cleaning and splitting ----------

def test_clean_text_turns_bullets_into_lines_and_squeezes_spaces():
    raw = "Skills:• Python   and\tSQL\n\n\n● pandas"
    assert clean_text(raw) == "Skills:\n Python and SQL\n pandas"


def test_split_drops_short_lines():
    chunks = split_into_chunks("GitHub\nBuilt a churn model in Python")
    assert chunks == ["Built a churn model in Python"]


def test_split_cuts_long_lines():
    long_line = " ".join(f"w{i}" for i in range(130))
    chunks = split_into_chunks(long_line, max_words=60)
    assert [len(c.split()) for c in chunks] == [60, 60, 10]


# ---------- skills ----------

def test_find_skills_understands_other_spellings():
    assert find_skills("I use sklearn, Python and SQL") == {"Scikit-learn", "Python", "SQL"}


def test_find_skills_does_not_match_inside_words():
    assert "SQL" not in find_skills("I used MySQLite once")  # no word boundary
    assert "Git" not in find_skills("digital marketing")


def test_skill_score_splits_matched_missing_extra():
    score, matched, missing, extra = skill_score(RESUME, JD)
    assert "Python" in matched and "SQL" in matched
    assert "AWS" in missing
    assert "Pandas" in extra
    assert score == pytest.approx(100 * len(matched) / (len(matched) + len(missing)))


def test_skill_score_is_zero_when_jd_lists_no_skills():
    assert skill_score(RESUME, "Be friendly and on time.")[0] == 0.0


# ---------- meaning match ----------

def test_semantic_score_is_100_for_identical_text():
    chunks = split_into_chunks(JD)
    score, per_line = semantic_score(chunks, chunks, fake_embed)
    assert score == pytest.approx(100.0)
    assert len(per_line) == len(chunks)


def test_semantic_score_is_zero_for_empty_input():
    assert semantic_score([], split_into_chunks(JD), fake_embed) == (0.0, [])


# ---------- full match ----------

def test_match_mixes_the_two_scores_with_the_weight():
    result = match(RESUME, JD, fake_embed, w_semantic=0.5)
    expected = 0.5 * result.semantic_score + 0.5 * result.skill_score
    assert result.final_score == pytest.approx(expected, abs=0.1)
    assert 0 <= result.final_score <= 100


def test_match_lists_weakest_jd_lines_first():
    result = match(RESUME, JD, fake_embed)
    sims = [s for _, s in result.weak_jd_lines]
    assert len(sims) <= 5
    assert sims == sorted(sims)


# ---------- LLM helper ----------

@pytest.mark.parametrize("message", ["503 UNAVAILABLE", "429 RESOURCE_EXHAUSTED"])
def test_busy_errors_are_recognised(message):
    assert is_busy_error(message)


def test_other_errors_are_not_busy():
    assert not is_busy_error("400 INVALID_ARGUMENT")
