import argparse
import json
import os
from pathlib import Path
from groq import Groq
from prompts import ConflictAnalysis, STRUCTURED_FEW_SHOT_PROMPT, ZERO_SHOT_PROMPT

STRATEGIES = {
    "zero_shot": ZERO_SHOT_PROMPT,
    "structured_few_shot": STRUCTURED_FEW_SHOT_PROMPT,
}


def load_paper_text(papers_path: Path, pair_id: str, side: str) -> str:
    txt_file = papers_path / f"{pair_id}_{side}.txt"
    if not txt_file.exists():
        raise FileNotFoundError(f"Missing paper text file: {txt_file}")
    text = txt_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Paper text file is empty: {txt_file}")
    return text


def load_gold_label(gold_path: Path, pair_id: str) -> dict | None:
    gold_file = gold_path / f"{pair_id}.json"
    if gold_file.exists():
        return json.loads(gold_file.read_text(encoding="utf-8"))
    return None


def build_strict_schema() -> dict:
    schema = ConflictAnalysis.model_json_schema()
    schema["additionalProperties"] = False
    return schema


def run_pair_strategy(
    client: Groq,
    model: str,
    pair_id: str,
    strategy_name: str,
    prompt_template: str,
    paper_a_text: str,
    paper_b_text: str,
    seed: int = 42,
) -> dict:
    prompt = prompt_template.format(
        paper_a_text=paper_a_text,
        paper_b_text=paper_b_text,
    )
    schema = build_strict_schema()

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            seed=seed,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "conflict_analysis",
                    "strict": True,
                    "schema": schema,
                },
            },
        )
    except Exception:
        # Fallback to JSON object mode if a specific Groq model rejects strict JSON schema
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return valid JSON only with keys: conflicting_claim, "
                        "conflict_type, and explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            seed=seed,
            response_format={"type": "json_object"},
        )

    content = completion.choices[0].message.content or "{}"
    parsed = ConflictAnalysis.model_validate_json(content).model_dump()
    return {
        "pair_id": pair_id,
        "strategy": strategy_name,
        "provider": "groq",
        "model": model,
        "seed": seed,
        "output": parsed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run prompting strategies on paper pairs via Groq and save JSON outputs."
    )
    parser.add_argument(
        "--model",
        default="openai/gpt-oss-20b",
        help="Groq model ID (e.g., openai/gpt-oss-20b or openai/gpt-oss-120b)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for reproducibility")
    parser.add_argument("--papers-dir", default="data/papers", help="Directory with .txt paper files")
    parser.add_argument("--gold-dir", default="data/gold", help="Directory with gold-label JSON files")
    parser.add_argument("--out-dir", default="outputs", help="Directory to write JSON results")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["pair_1", "pair_2", "pair_3"],
        help="Paper pair prefixes to process",
    )
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY environment variable is not set.")

    client = Groq()
    papers_path = Path(args.papers_dir)
    gold_path = Path(args.gold_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_results = []
    for pair_id in args.pairs:
        paper_a_text = load_paper_text(papers_path, pair_id, "a")
        paper_b_text = load_paper_text(papers_path, pair_id, "b")
        gold_data = load_gold_label(gold_path, pair_id)
        gold_pair_id = gold_data.get("pair_id", pair_id) if gold_data else pair_id

        for strategy_name, template in STRATEGIES.items():
            record = run_pair_strategy(
                client=client,
                model=args.model,
                pair_id=gold_pair_id,
                strategy_name=strategy_name,
                prompt_template=template,
                paper_a_text=paper_a_text,
                paper_b_text=paper_b_text,
                seed=args.seed,
            )
            all_results.append(record)
            file_out = out_path / f"{pair_id}_{strategy_name}.json"
            file_out.write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(f"Wrote {file_out}")

    combined_out = out_path / "all_predictions.json"
    combined_out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Wrote combined output to {combined_out}")


if __name__ == "__main__":
    main()