# Assignment 1: Detecting Scientific Conflicts with Prompting

This repository runs two prompting strategies (`zero_shot` and `structured_few_shot`) via the Groq API across three pairs of scientific papers to detect and explain substantive disagreements.

## Project Structure

- `prompts.py`: Pydantic output schema and prompt templates (`ZERO_SHOT_PROMPT`, `STRUCTURED_FEW_SHOT_PROMPT`).
- `run_experiments.py`: Executes both prompting strategies across paper pairs and writes JSON outputs.
- `evaluate_outputs.py`: Compares model predictions against gold-label JSON files and generates a draft evaluation table.
- `data/papers/`: Abstract text files (`pair_1_a.txt` through `pair_3_b.txt`).
- `data/gold/`: Reference gold-label JSON files (`pair_1.json` through `pair_3.json`).
- `data/pdfs/`: Full paper PDFs kept for Assignment 2 (RAG).
- `outputs/`: Generated JSON predictions and evaluation summary.

## Setup

1. Create and activate a virtual environment in the project root:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Set your Groq API key in your shell environment (do not hardcode it in code or commit it to Git):
   ```powershell
   $env:GROQ_API_KEY="your_groq_api_key_here"
   ```

## Reproduce the JSON Outputs

Run both prompting strategies across all three paper pairs with fixed `temperature=0.0` and `--seed 42`:

```powershell
python run_experiments.py --model openai/gpt-oss-20b --seed 42
```

This produces:
- Individual JSON files per pair and strategy in `outputs/` (for example, `outputs/pair_1_zero_shot.json` and `outputs/pair_1_structured_few_shot.json`).
- A combined output file at `outputs/all_predictions.json`.

To run on a specific pair (such as `pair_1`):

```powershell
python run_experiments.py --pairs pair_1 --model openai/gpt-oss-20b --seed 42
```

## Evaluate Against Gold Labels

```powershell
python evaluate_outputs.py
```

This prints a side-by-side comparison against `data/gold/` and saves a starter table to `outputs/evaluation_table.md`.
