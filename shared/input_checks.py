"""Reject text that is not readable English before it reaches the scorer or Gemini.

The MoE returns four bands for any input, including random letters. Real English, even weak
learner writing, is full of short function words ("the", "and", "to", "is"). Keyboard mashing,
random characters and other languages contain almost none. The check therefore measures the
share of words that are common English words and rejects text below a floor that real IELTS
essays and questions clear with a wide margin (see tests/unit/test_input_checks.py).
"""
import re

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")

COMMON_WORDS = frozenset('''
a about above after again against all also although am an and any are as at be because been
before being below between both but by can could did do does doing down during each either
even every few for from further had has have having he her here hers him his how however i if
in into is it its itself just less like many may me might more most much must my no nor not
now of off on once one only or other others our ours out over own people same she should since
so some such than that the their theirs them themselves then there these they this those
though through thus to too under until up upon us very was we well were what when where
whether which while who whom whose why will with within without would yet you your yours
think believe agree disagree because therefore moreover furthermore example instance reason
reasons important good bad new many lot lots way ways time life world government society
children young old work make get give take help need use there's it's don't can't
'''.split())

# Calibrated on 8,049 IELTS Task 2 essays and their 1,970 questions (MS3 raw data). Every essay
# with a band above 0 scored at least 0.33; the median was 0.56. Only two essays fell below 0.20:
# a keyboard mash (0.02) and a pasted essay template (0.17), both marked band 0 by the rater.
# Every question scored at least 0.40.
MIN_ESSAY_SHARE = 0.20
MIN_QUESTION_SHARE = 0.20


class UnreadableText(ValueError):
    pass


def english_share(text):
    """Share of whitespace-separated pieces that are common English words."""
    pieces = text.lower().split()
    if not pieces:
        return 0.0
    common = 0
    for piece in pieces:
        words = WORD.findall(piece)
        if words and words[0] in COMMON_WORDS:
            common += 1
    return common / len(pieces)


def require_readable(prompt, essay=''):
    """Raise UnreadableText with a learner-facing message if either text is not readable English.

    An empty essay is left to the request schema: a reference essay may start from a position only.
    """
    if english_share(prompt) < MIN_QUESTION_SHARE:
        raise UnreadableText('The question does not look like readable English. Please paste the IELTS question.')
    if essay.strip() and english_share(essay) < MIN_ESSAY_SHARE:
        raise UnreadableText('The essay does not look like readable English, so it cannot be scored. '
                             'Please paste your essay text.')
