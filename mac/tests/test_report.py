from bench.report import append_result, did_not_run, render


def test_append_and_render(tmp_path):
    append_result("llm", {"engine": "omlx", "ttft_s": 0.31, "command": "x --y"}, root=tmp_path)
    append_result("llm", {"engine": "ollama", "status": "did not run", "command": "z"}, root=tmp_path)
    out = render("llm", "LLM engines", ["engine", "ttft_s", "status"], root=tmp_path)
    text = out.read_text()
    assert out == tmp_path / "llm.md"
    assert "| engine | ttft_s | status |" in text
    assert "| omlx | 0.31 | n/a |" in text
    assert "| ollama | n/a | did not run |" in text
    assert "x --y" in text


def test_a_reason_with_a_line_break_stays_in_one_table_row(tmp_path):
    append_result("stt", {"candidate": "x", "reason": "first line\nsecond | line"}, root=tmp_path)
    text = render("stt", "Recognizers", ["candidate", "reason"], root=tmp_path).read_text()
    assert "| x | first line second / line |" in text


def test_did_not_run_keeps_the_error_text_out_of_the_tracked_row(tmp_path, capsys):
    assert did_not_run("tts", {"candidate": "x"}, "FileNotFoundError", tmp_path, "/Users/someone/voice.wav") == 1
    row = (tmp_path / "raw" / "tts.jsonl").read_text()
    assert '"status": "did not run"' in row and '"reason": "FileNotFoundError"' in row and "someone" not in row
    assert "someone" in capsys.readouterr().out
