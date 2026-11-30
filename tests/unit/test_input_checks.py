import json
from pathlib import Path

import pytest

from shared.input_checks import MIN_ESSAY_SHARE, MIN_QUESTION_SHARE, UnreadableText, english_share, require_readable
from tests.support.product import DRAFT

SAMPLE = json.loads((Path(__file__).resolve().parents[2] / "data/ms3/demo-request.json").read_text())
WEAK = ("I think children learn language is good. Because they young and brain is fast. My cousin learn english "
        "when he small and now he speak very good. But some people say it is too much for children and they tired.")

UNREADABLE = {
    "keyboard": "fdgfhjgujk jkfchgmn bvgyjfjkxzdf hasdfdtyhgjn vghdyjugmf cgtdefghj hygtfrds dfghjm",
    "placeholder": "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt.",
    "french": "Les villes ont des budgets limités, elles doivent donc décider quels services méritent le plus de soutien.",
    "symbols": "1234 5678 9999 0000 !!!! ???? 3.14 42",
}


@pytest.mark.parametrize("text", [SAMPLE["essay"], DRAFT, WEAK])
def test_real_essays_including_weak_english_pass(text):
    assert english_share(text) >= MIN_ESSAY_SHARE + 0.2
    require_readable(SAMPLE["prompt"], text)


@pytest.mark.parametrize("name", UNREADABLE)
def test_unreadable_essays_are_rejected(name):
    assert english_share(UNREADABLE[name]) < MIN_ESSAY_SHARE
    with pytest.raises(UnreadableText, match="essay"):
        require_readable(SAMPLE["prompt"], UNREADABLE[name])


def test_unreadable_question_is_rejected():
    assert english_share(SAMPLE["prompt"]) >= MIN_QUESTION_SHARE + 0.2
    with pytest.raises(UnreadableText, match="question"):
        require_readable(UNREADABLE["keyboard"], SAMPLE["essay"])


def test_empty_essay_is_left_to_the_request_schema():
    require_readable(SAMPLE["prompt"], "")
    assert english_share("") == 0.0


def test_share_counts_words_with_punctuation_and_contractions():
    assert english_share("The. AND, it's (because)") == 1.0
