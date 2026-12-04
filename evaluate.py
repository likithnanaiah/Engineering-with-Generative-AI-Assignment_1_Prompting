import argparse
import json
from pathlib import Path
from typing import Any

VALID_CONFLICT_TYPES = {
    "contradictory results",
    "methodological disagreement",
    "replication failure",
    "definition / scope mismatch",
    "effect-size disagreement",
    "outdated information",
}

REQUIRED_GOLD_KEYS = {
    "pair_id",
    "domain",
    "paper_a",
    "paper_b",
    "conflicting_claim",
    "conflict_type",
    "evidence_a",
    "evidence_b",
    "explanation",
}


def normalize_label(label: str | None) -> str:
    if not label:
        return ""
    return " ".join(label.strip().lower().replace("_", " ").split())


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_gold_labels(gold_dir: Path) -> list[str]:
    errors: list[str] = []
    for i in (1, 2, 3):
        path = gold_dir / f"pair{i}.json"
        if not path.exists():
            errors.append(f"Missing gold file: {path}")
            continue
        data = load_json(path)
        missing = REQUIRED_GOLD_KEYS - set(data.keys())
        if missing:
            errors.append(f"{path.name}: missing keys {sorted(missing)}")
        ctype = data.get("conflict_type")
        if normalize_label(ctype) not in VALID_CONFLICT_TYPES:
            errors.append(f"{path.name}: invalid conflict_type '{ctype}'")
        for side in ("paper_a", "paper_b"):
            paper = data.get(side)
            if not isinstance(paper, dict) or not paper.get("title"):
                errors.append(f"{path.name}: '{side}' missing or lacking title")
    return errors


def count_sentences(text: str) -> int:
    if not text.strip():
        return 0
    cleaned = text.replace("!", ".").replace("?", ".")
    return len([s for s in cleaned.split(".") if s.strip()])


def compare_predictions(gold_dir: Path, pred_dir: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    dry_run_count = 0
    if not pred_dir.exists():
        return rows, dry_run_count

    for pred_file in sorted(pred_dir.glob("*.json")):
        payload = load_json(pred_file)
        if payload.get("dry_run") is True:
            dry_run_count += 1
            continue

        pair_id = payload.get("pair_id", "")
        strategy = payload.get("strategy", pred_file.stem)
        pred = payload.get("prediction", payload)

        matched_num = None
        for n in ("1", "2", "3"):
            if f"pair{n}" in pair_id.lower() or f"pair{n}" in pred_file.stem.lower():
                matched_num = n
                break

        gold_data = load_json(gold_dir / f"pair{matched_num}.json") if matched_num else {}
        gold_type = gold_data.get("conflict_type", "")
        pred_type = pred.get("conflict_type", "") if isinstance(pred, dict) else ""

        type_match = normalize_label(gold_type) == normalize_label(pred_type)
        pred_claim = pred.get("conflicting_claim", "") if isinstance(pred, dict) else ""
        pred_expl = pred.get("explanation", "") if isinstance(pred, dict) else ""

        rows.append(
            {
                "file": pred_file.name,
                "pair": f"pair{matched_num}" if matched_num else pair_id,
                "strategy": strategy,
                "gold_type": gold_type,
                "pred_type": pred_type,
                "type_match": type_match,
                "has_claim": bool(str(pred_claim).strip()),
                "expl_sentences": count_sentences(str(pred_expl)),
            }
        )
    return rows, dry_run_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate gold labels and evaluate model outputs.")
    parser.add_argument("--gold-dir", type=Path, default=Path("Gold-label JSON"))
    parser.add_argument("--pred-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    errors = validate_gold_labels(args.gold_dir)
    if errors:
        print("Gold label validation issues:")
        for err in errors:
            print(f"  - {err}")
    else:
        print(f"All 3 gold-label JSON files in '{args.gold_dir}' passed schema and label checks.")

    rows, dry_run_count = compare_predictions(args.gold_dir, args.pred_dir)
    if dry_run_count and not rows:
        print(
            f"\nFound {dry_run_count} dry-run file(s) in '{args.pred_dir}' and no live predictions yet. "
            "Set GEMINI_API_KEY and run 'python run_experiments.py' to generate live outputs."
        )
        return

    if not rows:
        print(f"\nNo prediction files found in '{args.pred_dir}' yet.")
        return

    print("\nEvaluation Summary:")
    for r in rows:
        print(
            f"  [{r['pair']} | {r['strategy']}] "
            f"type_match={r['type_match']} (gold='{r['gold_type']}', pred='{r['pred_type']}') | "
            f"has_claim={r['has_claim']} | sentences={r['expl_sentences']}"
        )

    matched = sum(1 for r in rows if r["type_match"])
    print(f"\nConflict-type accuracy: {matched}/{len(rows)} ({matched / len(rows):.1%})")


if __name__ == "__main__":
    main()
