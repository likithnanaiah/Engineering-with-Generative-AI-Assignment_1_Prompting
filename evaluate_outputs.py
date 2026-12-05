import json
import re
from pathlib import Path


def count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return len(parts)


def main():
    gold_dir = Path("data/gold")
    out_dir = Path("outputs")
    predictions_file = out_dir / "all_predictions.json"

    if not predictions_file.exists():
        raise FileNotFoundError(f"Run run_experiments.py first; missing {predictions_file}")

    predictions = json.loads(predictions_file.read_text(encoding="utf-8"))
    gold_by_id = {}
    for idx, pair_key in enumerate(["pair_1", "pair_2", "pair_3"], start=1):
        g_path = gold_dir / f"{pair_key}.json"
        if g_path.exists():
            g_data = json.loads(g_path.read_text(encoding="utf-8"))
            gold_by_id[g_data.get("pair_id", pair_key)] = g_data
            gold_by_id[pair_key] = g_data
            gold_by_id[f"pair_{idx}"] = g_data

    rows = [
        "| Pair ID | Strategy | Model | Gold Type | Pred Type | Type Match | Sentence Count (2-4) | Explanation Score (1-5) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for item in predictions:
        pair_id = item["pair_id"]
        strategy = item["strategy"]
        model_name = item.get("model", "N/A")
        pred = item["output"]
        gold = gold_by_id.get(pair_id, {})

        gold_type = gold.get("conflict_type", "N/A")
        pred_type = pred.get("conflict_type", "")
        type_match = "Yes" if gold_type == pred_type else "No"
        sent_count = count_sentences(pred.get("explanation", ""))

        print("=" * 72)
        print(f"Pair: {pair_id} | Strategy: {strategy} | Model: {model_name}")
        print(f"  GOLD conflict_type : {gold_type}")
        print(f"  PRED conflict_type : {pred_type} (Match: {type_match})")
        print(f"  GOLD claim         : {gold.get('conflicting_claim', 'N/A')}")
        print(f"  PRED claim         : {pred.get('conflicting_claim', '')}")
        print(f"  PRED explanation ({sent_count} sentences): {pred.get('explanation', '')}")
        print(f"  GOLD explanation   : {gold.get('explanation', 'N/A')}")

        rows.append(
            f"| {pair_id} | {strategy} | {model_name} | {gold_type} | {pred_type} | {type_match} | {sent_count} | _[fill 1-5]_ |"
        )

    table_path = out_dir / "evaluation_table.md"
    table_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("=" * 72)
    print(f"Saved draft evaluation table to {table_path}")


if __name__ == "__main__":
    main()