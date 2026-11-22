# FinQA distillation: a 3B financial analyst that runs on a laptop

Distil a 32B model into 3B and 1.5B students for numerical reasoning over company annual reports
([FinQA](https://github.com/czyssrs/FinQA)). Students write the calculation; Python executes it safely.

**Status:** Week 1, data pipeline and baselines.

## Results

| Model | Mode | Dev accuracy | Tokens/s | Hardware |
|---|---|---|---|---|
| Qwen2.5-32B (teacher) | calc | – | – | Kaggle 2× T4 |
| Qwen2.5-3B, untuned | calc | – | – | RTX 3050 6 GB |
| Qwen2.5-3B, untuned | direct | – | – | RTX 3050 6 GB |
| Qwen2.5-1.5B, untuned | calc | – | – | RTX 3050 6 GB |

Same 200 dev questions and same prompts for every model. Accuracy = executed answer within 1% of the
gold answer (ratio and percentage forms both accepted).

## Week 1 checklist

- [ ] **Day 1:** set up the laptop, download FinQA, read 20 examples (`scripts/inspect_examples.py`)
- [ ] **Day 2:** run the tests, then hand-check `finqa/answers.py` on 10 real examples
- [ ] **Day 3:** small-model baselines on the laptop (3B and 1.5B, `calc` and `direct`)
- [ ] **Day 4–5:** teacher baseline on Kaggle (`notebooks/kaggle_week1_teacher.ipynb`)
- [ ] **Day 6:** read 20 wrong answers per model and note the error types; fill in the table above
- [ ] **Day 7:** commit, push, and write a short "Week 1 findings" section in this README

## Laptop setup (Windows, RTX 3050 6 GB)

1. Install **Python 3.11**, **Git** and **Ollama for Windows** (ollama.com).
2. In PowerShell:
   ```powershell
   git clone https://github.com/YOUR-GITHUB-USERNAME/finqa-distill.git
   cd finqa-distill
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python -m pytest -q                 # 32 tests, no GPU or internet needed
   python scripts/download_data.py     # clones FinQA and prints split sizes
   python scripts/inspect_examples.py --n 3
   ```
3. Pull the students (4-bit, about 1–2 GB each, fits your 6 GB GPU):
   ```powershell
   ollama pull qwen2.5:3b
   ollama pull qwen2.5:1.5b
   ```
4. Run baselines (start with `--limit 20` to check everything works):
   ```powershell
   python -m finqa.evaluate --model qwen2.5:3b   --split dev --limit 200
   python -m finqa.evaluate --model qwen2.5:3b   --split dev --limit 200 --mode direct
   python -m finqa.evaluate --model qwen2.5:1.5b --split dev --limit 200
   ```
   Each run writes `results/<split>_<model>_<mode>.jsonl` (every answer) and a `.summary.json`.
   Interrupted runs resume where they stopped.

**Tip:** if your 3050 runs out of memory with long reports, lower the context:
`--num-ctx 4096 --max-tokens 2500`, and use the same settings for every model you compare.

## Kaggle (teacher only)

Push this repo to GitHub, then open `notebooks/kaggle_week1_teacher.ipynb` on Kaggle with
**GPU T4 x2** and **Internet on**. It installs Ollama, pulls `qwen2.5:32b`, and runs the same evaluation.
Download the `.jsonl` and `.summary.json` files from `/kaggle/working/results` into `results/`.

## How it works

| File | Job |
|---|---|
| `finqa/data.py` | Loads FinQA, turns the table and report text into plain text, counts calculation steps |
| `finqa/prompts.py` | The two prompt styles: `calc` (reasoning + expression) and `direct` (final number only) |
| `finqa/calc.py` | Safe calculator: numbers, `+ - * /`, brackets and one comparison. Never `eval()` |
| `finqa/answers.py` | Parses the model's output and checks it against the gold answer |
| `finqa/llm.py` | Ollama client (sets `num_ctx`, temperature 0, seed 0) |
| `finqa/evaluate.py` | Runs a model on a split, saves every answer, writes a summary with accuracy by step count |

## Decisions to record as you go

- **Answer tolerance:** 1% relative. Report it in the results.
- **Length filter:** examples longer than ~3,000 tokens are skipped. Report how many.
- **Test set:** use `dev` while developing. Run `test` once, at the end, for the final table.

## Coming next

- Week 2: generate teacher reasoning on `train`, keep only correct ones, fine-tune 3B and 1.5B students with QLoRA (Unsloth)
- Week 3: GGUF export, laptop benchmark, error analysis, Hugging Face model card
