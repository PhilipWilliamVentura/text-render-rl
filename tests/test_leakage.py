"""Prove the train/test split is clean instead of assuming it.

Run `python scripts/split_train.py` first to build the clean files.
"""
from eval.data import DATA, leak_key, load_jsonl


def keys(records):
    return {leak_key(r["target"]) for r in records}


def test_clean_train_shares_no_target_with_test():
    shared = keys(load_jsonl(DATA / "train_clean.jsonl")) & keys(load_jsonl(DATA / "test.jsonl"))
    assert not shared, f"{len(shared)} test targets leak into train_clean, e.g. {sorted(shared)[:5]}"


def test_unseen_subset_never_appears_in_original_train():
    shared = keys(load_jsonl(DATA / "test_unseen.jsonl")) & keys(load_jsonl(DATA / "train.jsonl"))
    assert not shared, f"{len(shared)} 'unseen' targets are in train, e.g. {sorted(shared)[:5]}"


def test_val_shares_no_target_with_train_or_test():
    val = keys(load_jsonl(DATA / "val.jsonl"))
    assert not val & keys(load_jsonl(DATA / "train_clean.jsonl")), "val targets leak into training"
    assert not val & keys(load_jsonl(DATA / "test.jsonl")), "val targets overlap the test set"


def test_test_set_is_untouched():
    # The test set must stay comparable to the Flow-GRPO paper.
    assert len(load_jsonl(DATA / "test.jsonl")) == 1018


def test_ids_are_unique():
    for name in ["train_clean", "val", "test"]:
        ids = [r["id"] for r in load_jsonl(DATA / f"{name}.jsonl")]
        assert len(ids) == len(set(ids)), f"duplicate ids in {name}"


def test_every_target_is_non_empty():
    for name in ["train_clean", "val", "test"]:
        assert all(leak_key(r["target"]) for r in load_jsonl(DATA / f"{name}.jsonl")), f"empty target in {name}"
