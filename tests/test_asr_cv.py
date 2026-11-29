"""CV fold construction (eval/cv_personal.py): sentence-disjoint, deterministic, stable, stratified."""

import random

import pandas as pd

from eval import cv_personal as cv

CATS = ["needs", "feelings", "names", "questions", "numbers"]


def _items(n=35):
    return [(f"s{i:03d}", CATS[i % len(CATS)], 1 + (i % 2)) for i in range(n)]


def test_deterministic_and_order_independent():
    a = cv.assign_folds(_items())
    b = cv.assign_folds(list(reversed(_items())))
    shuffled = _items()
    random.Random(1).shuffle(shuffled)
    assert a == b == cv.assign_folds(shuffled)


def test_every_sentence_in_exactly_one_fold_and_balanced():
    items = _items()
    f = cv.assign_folds(items)
    assert set(f) == {s for s, _, _ in items} and set(f.values()) == set(range(cv.K))
    sizes = [list(f.values()).count(k) for k in range(cv.K)]
    assert max(sizes) - min(sizes) <= 1
    for c in CATS:  # stratified: each category spread over folds within 1
        n = [sum(1 for s, cc, _ in items if cc == c and f[s] == k) for k in range(cv.K)]
        assert max(n) - min(n) <= 1


def test_existing_assignments_never_change_when_sentences_are_added():
    f1 = cv.assign_folds(_items(35))
    f2 = cv.assign_folds(_items(45), existing=f1)
    assert all(f2[s] == k for s, k in f1.items())
    assert len(f2) == 45


def test_takes_of_a_sentence_share_a_fold_and_dev_is_sentence_disjoint():
    rows = []
    for sid, cat, n in _items():
        rows += [{"path": f"{sid}_{j}.wav", "sentence_id": sid, "category": cat, "reference": sid} for j in range(n)]
    t = pd.DataFrame(rows)
    f = cv.assign_folds(_items())
    t["fold"] = t["sentence_id"].map(f)
    for k in range(cv.K):
        test, train = t[t.fold == k], t[t.fold != k]
        assert not set(test.sentence_id) & set(train.sentence_id)
        tr, dv = cv.split_train_dev(train, k)
        assert not set(tr.sentence_id) & set(dv.sentence_id) and not set(dv.sentence_id) & set(test.sentence_id)
        assert len(tr) + len(dv) == len(train) and 0 < dv.sentence_id.nunique() < tr.sentence_id.nunique()
        tr2, dv2 = cv.split_train_dev(train, k)
        assert list(dv.path) == list(dv2.path)


def test_real_folds_file_is_consistent_if_present():
    import json

    if not cv.FOLDS_FILE.exists():
        return
    d = json.loads(cv.FOLDS_FILE.read_text(encoding="utf-8"))
    assert d["sha256"] == cv.folds_hash(d) and d["k"] == 5
