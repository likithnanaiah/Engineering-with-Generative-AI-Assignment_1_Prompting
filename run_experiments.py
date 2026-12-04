import argparse
import json
import os
from pathlib import Path
from google import genai
from google.genai import types
from prompts import ConflictAnalysis, STRUCTURED_FEW_SHOT_PROMPT, ZERO_SHOT_PROMPT

STRATEGIES = {
    "zero_shot": ZERO_SHOT_PROMPT,
    "structured_few_shot": STRUCTURED_FEW_SHOT_PROMPT,
}


def run_pair_strategy(
    client: genai.Client,
    model: str,
    pair_id: str,
    strategy_name: str,
    prompt_template: str,
    paper_a_text: str,
    paper_b_text: str,
    seed: int = 42,
) -> dict:
    prompt = prompt_template.format(
        paper_a_text=paper_a_text.strip(),
        paper_b_text=paper_b_text.strip(),
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            seed=seed,
            response_mime_type="application/json",
            response_schema=ConflictAnalysis,
        ),
    )
    parsed = json.loads(response.text)
    return {
        "pair_id": pair_id,
        "strategy": strategy_name,
        "model": model,
        "seed": seed,
        "output": parsed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run prompting strategies on paper pairs and save JSON outputs."
    )
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model ID")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed for reproducibility")
    parser.add_argument("--papers-dir", default="data/papers", help="Directory with paper text files")
    parser.add_argument("--out-dir", default="outputs", help="Directory to write JSON results")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["pair_1", "pair_2", "pair_3"],
        help="Paper pair prefixes to process",
    )
    args = parser.parse_args()

    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client()
    papers_path = Path(args.papers_dir)
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_results = []
    for pair_id in args.pairs:
        paper_a_text = (papers_path / f"{pair_id}_a.txt").read_text(encoding="utf-8")
        paper_b_text = (papers_path / f"{pair_id}_b.txt").read_text(encoding="utf-8")

        for strategy_name, template in STRATEGIES.items():
            record = run_pair_strategy(
                client=client,
                model=args.model,
                pair_id=pair_id,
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
