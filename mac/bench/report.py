"""Result rows (one JSON line per run) and the Markdown tables rendered from them."""
import datetime
import json
from pathlib import Path

ROOT = Path("../private/benchmarks")


def append_result(component: str, row: dict, root: Path = ROOT) -> None:
    raw = Path(root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / f"{component}.jsonl", "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def did_not_run(component: str, row: dict, reason: str, root: Path = ROOT, detail: str = "") -> int:
    """Record a candidate that could not run. `detail` is only printed: an error text can hold paths and names."""
    append_result(component, {**row, "status": "did not run", "reason": reason}, root)
    print(f"did not run: {reason}" + (f": {detail}" if detail else ""))
    return 1


def load_results(component: str, root: Path = ROOT) -> list[dict]:
    path = Path(root) / "raw" / f"{component}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _cell(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".") if value % 1 else str(int(value))
    return " ".join(str(value).split()).replace("|", "/")  # a line break or a bar would split the table row


def render(component: str, title: str, columns: list[str], root: Path = ROOT) -> Path:
    rows = load_results(component, root)
    lines = [f"# {title}", "", f"Rendered {datetime.date.today().isoformat()} from `raw/{component}.jsonl`.", "",
             "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_cell(r.get(c)) for c in columns) + " |" for r in rows]
    commands = list(dict.fromkeys(r["command"] for r in rows if r.get("command")))
    lines += ["", "## Commands", ""] + [f"- `{c}`" for c in commands]
    out = Path(root) / f"{component}.md"
    out.write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Render one results table.")
    ap.add_argument("component")
    ap.add_argument("title")
    ap.add_argument("columns", nargs="+")
    a = ap.parse_args()
    print(render(a.component, a.title, a.columns))
