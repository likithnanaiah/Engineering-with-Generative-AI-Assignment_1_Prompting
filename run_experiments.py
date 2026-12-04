import argparse
import json
import os
from pathlib import Path
from pypdf import PdfReader

VALID_CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition / scope mismatch",
    "effect-size disagreement",
    "outdated information",
]


def extract_pdf_text(pdf_path: Path, max_chars: int = 9000) -> str:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    parts: list[str] = []
    used = 0
    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        block = f"[Page {idx + 1}]\n{text}\n"
        if used + len(block) > max_chars:
            parts.append(block[: max_chars - used])
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def prompt_zero_shot(paper_a: str, paper_b: str) -> str:
    types_str = ", ".join(f'"{t}"' for t in VALID_CONFLICT_TYPES)
    return f"""Compare Paper A and Paper B and identify the main scientific disagreement between them.

Respond with ONLY valid JSON containing these exact keys:
- "conflicting_claim": string (the core claim on which the two papers disagree)
- "conflict_type": string (choose one from: {types_str})
- "explanation": string (2 to 4 sentences explaining the disagreement)

PAPER A:
{paper_a}

PAPER B:
{paper_b}
"""


def prompt_structured_comparison(paper_a: str, paper_b: str) -> str:
    types_str = ", ".join(f'"{t}"' for t in VALID_CONFLICT_TYPES)
    few_shot_example = {
        "conflicting_claim": "Adding step-by-step reasoning always improves accuracy over direct answering.",
        "conflict_type": "definition / scope mismatch",
        "explanation": (
            "Paper A reports strong gains on structured multi-step tasks, whereas Paper B observes drops on tasks "
            "where deliberation conflicts with task structure. The difference arises from task properties and "
            "evaluation conditions rather than direct contradiction. Identifying these scope conditions clarifies "
            "when the method helps or hurts."
        ),
    }
    return f"""You are evaluating two scientific papers for conflict detection.
First compare their research questions, experimental setups/metrics, and findings, then classify the disagreement.

Choose "conflict_type" from: {types_str}

Example output format:
{json.dumps(few_shot_example, indent=2)}

Return ONLY valid JSON with keys "conflicting_claim", "conflict_type", and "explanation" (2 to 4 sentences).

PAPER A:
{paper_a}

PAPER B:
{paper_b}
"""


def call_gemini(prompt: str, model: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Set GEMINI_API_KEY in your environment before running without --dry-run.")
    from google import genai

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    raw = response.text or ""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw_response": raw}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompting strategies on paper pairs.")
    parser.add_argument("--papers-dir", type=Path, default=Path("Papers"))
    parser.add_argument("--gold-dir", type=Path, default=Path("Gold-label JSON"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--dry-run", action="store_true", help="Verify PDF reading and prompt building without API calls")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("pair1", "1.1.pdf", "1.2.pdf"),
        ("pair2", "2.1.pdf", "2.2.pdf"),
        ("pair3", "3.1.pdf", "3.2.pdf"),
    ]
    strategies = {
        "zero_shot": prompt_zero_shot,
        "structured_comparison": prompt_structured_comparison,
    }

    for pair_id, file_a, file_b in pairs:
        text_a = extract_pdf_text(args.papers_dir / file_a)
        text_b = extract_pdf_text(args.papers_dir / file_b)

        for strat_name, build_fn in strategies.items():
            prompt = build_fn(text_a, text_b)
            if args.dry_run:
                output_data = {
                    "pair_id": pair_id,
                    "strategy": strat_name,
                    "dry_run": True,
                    "prompt_length_chars": len(prompt),
                }
            else:
                prediction = call_gemini(prompt, args.model)
                output_data = {
                    "pair_id": pair_id,
                    "strategy": strat_name,
                    "model": args.model,
                    "prediction": prediction,
                }

            out_path = args.out_dir / f"{pair_id}_{strat_name}.json"
            out_path.write_text(json.dumps(output_data, indent=2), encoding="utf-8")
            print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
