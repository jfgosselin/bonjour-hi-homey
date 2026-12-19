from bench.memory_bench import score


class Fake:
    name, store = "fake", []  # class-level store: survives a new instance, like a file on disk

    def reset(self):
        Fake.store = []

    def add_conversation(self, session_id, date, turns):
        Fake.store += [t["content"] for t in turns]

    def forget(self, query):
        Fake.store = [s for s in Fake.store if query not in s]

    def recall(self, query):
        return "\n".join(Fake.store)


SCRIPT = {"sessions": [{"id": "s1", "date": "2026-01-05", "turns": [{"role": "user", "content": "I am 42. My dog is Rex."}]},
                       {"id": "s2", "date": "2026-02-01", "turns": [{"role": "user", "content": "My code is 9981."}]}],
          "forgets": [{"after": "s2", "query": "9981"}],
          "questions": [{"kind": "stable", "query": "How old am I?", "must_contain": ["42"], "must_not_contain": []},
                        {"kind": "stable", "query": "Where do I live?", "must_contain": ["Montréal"], "must_not_contain": []},
                        {"kind": "forget", "query": "What is my code?", "must_contain": [], "must_not_contain": ["9981"]}]}


def test_score():
    r = score(Fake, SCRIPT, answer=lambda question, recalled: recalled)
    assert round(r["recall_rate"], 2) == 0.67 and r["recall_s_median"] >= 0 and r["add_s_per_conversation"] >= 0
    assert r["recall_by_kind"] == {"stable": "1/2", "forget": "1/1"}
    assert [d["ok"] for d in r["details"]] == [True, False, True]


def test_conversations_a_store_failed_to_keep_are_counted():
    class Lossy(Fake):
        lost = 0

        def add_conversation(self, session_id, date, turns):
            Lossy.lost += 1  # a store that drops what it cannot process must not look complete

    assert score(Lossy, SCRIPT, answer=lambda question, recalled: recalled)["conversations_lost"] == 2
    assert score(Fake, SCRIPT, answer=lambda question, recalled: recalled)["conversations_lost"] == 0


def test_required_strings_ignore_case_and_forbidden_ones_fail():
    script = {"sessions": SCRIPT["sessions"], "forgets": [],
              "questions": [{"kind": "stable", "query": "dog?", "must_contain": ["REX"], "must_not_contain": []},
                            {"kind": "changed", "query": "age?", "must_contain": ["43"], "must_not_contain": []},
                            {"kind": "changed", "query": "code?", "must_contain": ["9981"], "must_not_contain": ["rex"]}]}
    r = score(Fake, script, answer=lambda question, recalled: recalled)
    assert [d["ok"] for d in r["details"]] == [True, False, False]
