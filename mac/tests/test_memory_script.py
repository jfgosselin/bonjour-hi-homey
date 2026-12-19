import json
from collections import Counter
from pathlib import Path

SCRIPT = json.loads((Path(__file__).parent.parent / "bench" / "cases" / "memory_script.json").read_text())
SESSIONS = SCRIPT["sessions"]


def first_session_with(text: str) -> int:
    """Index of the first session with a turn that holds the text, case ignored."""
    return next(i for i, s in enumerate(SESSIONS) if any(text.casefold() in t["content"].casefold() for t in s["turns"]))


def test_counts():
    assert Counter(q["kind"] for q in SCRIPT["questions"]) == {"stable": 8, "changed": 6, "said": 6, "cross": 3, "forget": 1}
    kinds = Counter(s["kind"] for s in SESSIONS)
    assert kinds["fact"] == 5 and kinds["change"] == 3 and kinds["forget"] == 1 and 28 <= kinds["filler"] <= 32
    assert all(6 <= len(s["turns"]) <= 10 for s in SESSIONS if s["kind"] == "filler")
    assert len(SCRIPT["forgets"]) == 1


def test_sessions_are_in_date_order_with_unique_ids():
    dates = [s["date"] for s in SESSIONS]
    ids = [s["id"] for s in SESSIONS]
    assert dates == sorted(dates) and len(set(ids)) == len(ids)
    assert all(f["after"] in ids for f in SCRIPT["forgets"])


def test_every_expected_string_is_said_in_a_session():
    for q in SCRIPT["questions"]:
        if q["kind"] != "forget":
            assert q["must_contain"], q["query"]
            for s in q["must_contain"]:
                first_session_with(s)  # StopIteration: no session says it


def test_changed_questions_forbid_the_old_value_said_before_the_new_one():
    for q in SCRIPT["questions"]:
        if q["kind"] == "changed":
            assert q["must_not_contain"], q["query"]
            for old in q["must_not_contain"]:
                assert all(first_session_with(old) < first_session_with(new) for new in q["must_contain"]), q["query"]


def test_the_forgotten_value_is_said_in_the_forget_session_only():
    forgotten = next(q for q in SCRIPT["questions"] if q["kind"] == "forget")
    assert forgotten["must_contain"] == []
    for value in forgotten["must_not_contain"]:
        holders = [s["id"] for s in SESSIONS if any(value in t["content"] for t in s["turns"])]
        assert holders == [SCRIPT["forgets"][0]["after"]]
