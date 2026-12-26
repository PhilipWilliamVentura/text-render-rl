import pytest

from eval.metrics import char_accuracy, ocr_reward, score


def test_perfect_read():
    assert ocr_reward("OPEN LATE", "OPEN LATE") == 1.0


def test_two_swapped_letters():
    # "OPEN LATE" -> 8 chars once spaces are dropped; swapping E/N costs 2 edits.
    assert ocr_reward("OPNE LATE", "OPEN LATE") == pytest.approx(1 - 2 / 8)


def test_case_and_spaces_ignored():
    assert ocr_reward("openlate", "OPEN LATE") == 1.0


def test_extra_text_is_free_for_the_reward_but_not_for_exact():
    s = score("WELCOME OPEN LATE TODAY", "OPEN LATE")
    assert s["reward"] == 1.0 and s["contains"] == 1.0
    assert s["exact"] == 0.0
    assert s["char_acc"] < 1.0


def test_empty_read_scores_zero():
    assert ocr_reward("", "OPEN LATE") == 0.0


def test_reward_never_negative():
    assert ocr_reward("x" * 200, "HI") == 0.0
    assert char_accuracy("x" * 200, "HI") == 0.0


def test_empty_target_is_an_error():
    with pytest.raises(ValueError):
        ocr_reward("anything", "   ")
