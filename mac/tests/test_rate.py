from bench.rate import aggregate, llm_items, make_trials, summary, tts_items


def test_trials_are_shuffled_and_repeatable():
    items = [{"candidate": c, "n": n} for c in "ab" for n in range(10)]
    t = make_trials(items, seed=1)
    assert sorted(t, key=lambda x: (x["candidate"], x["n"])) == items and t != items
    assert make_trials(items, seed=1) == t


def test_aggregate_means():
    rows = [{"candidate": "a", "lang": "fr", "likeness": 4, "naturalness": 2},
            {"candidate": "a", "lang": "fr", "likeness": 2, "naturalness": 4}]
    assert aggregate(rows, ["candidate", "lang"], ["likeness", "naturalness"]) == {
        ("a", "fr"): {"likeness": 3.0, "naturalness": 3.0}}


def test_audio_items_find_the_original_and_keep_the_voice_name_out_of_the_tracked_id(tmp_path):
    (tmp_path / "tts_out" / "omnivoice").mkdir(parents=True)
    (tmp_path / "tts_out" / "omnivoice" / "fr__claire__2.wav").write_bytes(b"x")
    (item,) = tts_items(tmp_path)
    assert item["candidate"] == "omnivoice" and item["lang"] == "fr"
    assert item["original"] == str(tmp_path / "voices" / "fr" / "claire.wav") and "claire" not in item["id"]


def test_text_items_skip_the_per_request_files(tmp_path):
    (tmp_path / "llm_out").mkdir()
    (tmp_path / "llm_out" / "omlx__m.jsonl").write_text('{"prompt_id": "p1", "lang": "fr", "prompt": "Salut", "text": "Bonjour."}\n')
    (tmp_path / "llm_out" / "omlx__m.cases.jsonl").write_text('{"utterance": "allume"}\n')
    (item,) = llm_items(tmp_path)
    assert item["id"] == "omlx__m#p1" and item["candidate"] == "omlx__m" and item["text"] == "Bonjour."


def test_summary_prints_the_averages_per_candidate_and_language(tmp_path):
    from bench.report import append_result
    for likeness in (4, 2):
        append_result("tts_ratings", {"id": str(likeness), "candidate": "a", "lang": "fr", "likeness": likeness, "naturalness": 3}, tmp_path)
    assert summary("tts", tmp_path) == ["a fr: likeness 3.00, naturalness 3.00"]
