# Scientific Conflict Detection — Assignment 1

Code, gold-label annotations, and evaluation script for detecting and classifying scientific conflicts across three research paper pairs.

## Repository Structure

- `Gold-label JSON/`: Gold-label files (`pair1.json`, `pair2.json`, `pair3.json`) and bibliographic details for the three paper pairs.
- `Papers/`: PDFs for all three paper pairs (`1_1.pdf`, `1_2.pdf`, `2_1.pdf`, `2_2.pdf`, `3_1.pdf`, `3_2.pdf`).
- `evaluate.py`: Extracts text from the PDFs, prompts the model with an inline template, computes evaluation metrics against the gold labels, and saves prediction JSON outputs.
- `outputs/`: Automatically generated directory containing model output JSON files.

## Setup

Install dependencies and set your API key:

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"

