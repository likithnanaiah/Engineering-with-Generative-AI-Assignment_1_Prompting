Assignment 1: Detecting Scientific Conflicts with Prompting

Setup

Create and activate a virtual environment from the project root:

python -m venv .venv
.\.venv\Scripts\Activate.ps1


Install dependencies:

pip install -r requirements.txt


Set your Groq API key in your environment:

$env:GROQ_API_KEY="gsk_your_actual_groq_api_key_here"


Expected Files

data/papers/pair_1_a.txt .. data/papers/pair_3_b.txt: Input text (abstracts) for each paper pair.

data/gold/pair_1.json .. data/gold/pair_3.json: Reference gold-label JSON files.

prompts.py: Prompting strategies and Pydantic output schema.

run_experiments.py: Runs the prompting strategies and writes JSON outputs.

evaluate_outputs.py: Compares model outputs against the gold labels.

Reproducing the JSON Outputs

Run both prompting strategies (zero_shot and structured_few_shot) across all three paper pairs with fixed temperature=0.0 and --seed 42:

python run_experiments.py --model openai/gpt-oss-20b --seed 42


This creates the JSON outputs in outputs/:

Individual files: outputs/<pair>_<strategy>.json

Combined file: outputs/all_predictions.json

To compare the generated JSON outputs against your gold labels and generate a draft evaluation table:

python evaluate_outputs.py
