# FinQA distillation: a 3B financial analyst that runs on a laptop

I distilled **Qwen2.5-32B** into **Qwen2.5-3B** for numerical reasoning over company annual reports
([FinQA](https://github.com/czyssrs/FinQA)). The student reads a report extract, says which numbers it
needs and where they are, and writes the calculation as `CALC: <expression>`. A safe calculator runs it.

**Result on the held-out test set: 46.3% → 68.0% (+21.7 points)** at the same Q6_K precision, on 300 questions
never used for any decision. On dev the student scores 66.0% against the teacher's 76.0%, closing about **two thirds of the gap**.
The student is a 2.5 GB model that runs at ~49 tokens/s on a 6 GB RTX 3050 laptop GPU.

### Test set (300 questions, final result)

| Model | Accuracy | 1-step | 2-step | 3+ steps | Unparsed | Speed |
|---|---|---|---|---|---|---|
| **Qwen2.5-3B distilled, Q6_K** | **68.0%** | 69.7 | 67.0 | 60.0 | 1 | 49 tok/s |
| Qwen2.5-3B untuned, Q6_K | 46.3% | 48.6 | 45.0 | 36.0 | 4 | 51 tok/s |
| Qwen2.5-3B untuned, Q4_K_M | 47.0% | 49.1 | 45.0 | 40.0 | 5 | 64 tok/s |
| Qwen2.5-1.5B untuned, Q4_K_M | 18.7% | 14.3 | 26.0 | 20.0 | 91 | 107 tok/s |

The teacher has not been run on test yet.

### Dev set (200 questions, used during development)

| Model (200 dev questions) | Accuracy | 1-step | 2-step | 3+ steps | Size | Speed | Hardware |
|---|---|---|---|---|---|---|---|
| Qwen2.5-32B teacher | **76.0%** | 80.7 | 75.0 | 38.5 | ~19 GB | 10.8 tok/s | Kaggle 2× T4 |
| **Qwen2.5-3B distilled (this project)** | **66.0%** | 70.6 | 63.2 | 38.5 | 2.5 GB (Q6_K) | 46.7 tok/s | RTX 3050 6 GB |
| Qwen2.5-3B untuned, same precision | 47.5% | 51.3 | 45.6 | 23.1 | 2.5 GB (Q6_K) | 51 tok/s | RTX 3050 6 GB |
| Qwen2.5-3B untuned | 45.5% | 44.5 | 48.5 | 38.5 | 1.9 GB (Q4_K_M) | 64 tok/s | RTX 3050 6 GB |
| Qwen2.5-3B untuned, answer only (no CALC) | 19.5% | 26.1 | 11.8 | 0.0 | 1.9 GB | 70 tok/s | RTX 3050 6 GB |
| Qwen2.5-1.5B untuned | 16.5% | 13.5 | 23.5 | 7.7 | 1.0 GB | 109 tok/s | RTX 3050 6 GB |

Every model got the same questions, the same prompt, temperature 0, and the same scorer. An answer
counts as correct if the calculated value is within 1% of the gold answer (both the ratio and the
percentage form are accepted).

## What changed after distillation

Here the distilled 3B is compared question by question with the untuned 3B at the same precision (Q6_K) and the teacher:

- **49 questions fixed, 12 broken.** That's a net gain of 37 correct answers out of 200.
- **Prompt copying: 8 answers → 0.** The untuned 3B sometimes wrote the prompt's example expression
  `(5829 - 5735) / 5735` in place of real numbers, or repeated the instructions back. At Q4_K_M this happened
  in 37 answers, so 4-bit rounding also hurt instruction following.
- **Unparsed answers: 3 → 1.** It learned the output format and stops after the `CALC:` line.
- **It beats the teacher on 9 questions** that the teacher got wrong. The teacher still wins on 29.
- **Hard questions improved on test, though they're still the weakest.** On the 25 test questions with 3+ steps, it goes from
  36% to 60% (9 → 15 correct). On dev there are only 13 such questions (23.1% → 38.5%, the same as the teacher), too few to
  read much into. Only 92 of the 1,528 training examples were 3+ step, because the teacher solves only ~55% of them.

![Training loss](docs/training_loss.png)

Validation loss fell from 0.237 to 0.193 and never rose again, so there was no overfitting after 2 epochs.

## How it works

1. **Prompt.** The model sees the report text and table, then the question. It answers in 2–5
   sentences naming the numbers it needs, then gives `CALC: <arithmetic expression>`. For yes/no questions it writes a comparison.
2. **Safe calculator** (`finqa/calc.py`). It walks the Python syntax tree and allows only numbers, `+ - * /`,
   brackets and one comparison. It never uses `eval()`.
3. **Teacher data.** Qwen2.5-32B answered 2,000 random train questions on Kaggle (76.4% correct).
   `scripts/build_sft.py` keeps only answers that are correct, have a working CALC line, don't copy the prompt
   and aren't too long. That leaves **1,528 examples** (1,452 train, 76 validation).
4. **Training.** QLoRA with Unsloth on one Kaggle T4: rank 16 on all attention and MLP layers, 2 epochs,
   learning rate 2e-4, effective batch 8. The loss is computed on the answer only. It took 71 minutes, and 0.96% of the weights were trained.
5. **Export.** I merged the adapter into a **16-bit** copy of the base model, converted it with llama.cpp, quantized
   it **once** to Q6_K, and **tested it on 20 dev questions before downloading** (see below for why).

## Findings, including the bugs that taught me something

**Writing the calculation more than doubles small-model accuracy.** The untuned 3B scores 45.5% with
a CALC line and 19.5% answering directly. On 2-step questions the gap is 48.5% vs 11.8%. Letting Python do the
arithmetic is what makes a 3B model usable for this task at all.

**Small models mostly misread tables rather than choosing the wrong formula.** On the test set, 125 of the
untuned 3B's 154 wrong but parsed answers used wrong or missing numbers. Only 29 used the right numbers with the
wrong formula, often answering a "share of total" question as a percentage change.

**A parser bug hid 12 correct teacher answers.** The teacher sometimes wrote `2. CALC: ...` inside a numbered
list, and my regex only matched `CALC:` at the start of a line. Fixing it and re-scoring the saved answers moved
the teacher from 70% to 76%. Since then, every result file stores the raw output, so `scripts/rescore.py`
can re-mark old runs without calling a model again.

**Strict vs lenient scoring separates format from reasoning.** The lenient scorer repairs slips like
`(a + b) / 2 = 704.25`, `* 100%` and "million". The untuned 1.5B goes from 16.5% to 27.5% with repairs, so much
of its problem is format. The 3B barely moves (45.5% → 45.5%), so its errors are real reasoning errors.

**The first export erased the fine-tuning (18% on dev).** On Kaggle the trained model matched the teacher on
28/40 held-out questions, but the GGUF on my laptop scored 18%. It never wrote a `CALC:` line, produced LaTeX and
"The final Answer is…" like the base model, and had some garbled text. Testing the same model at
different precisions on 20 dev questions isolated the cause:

| Same fine-tuned model | Accuracy (20 dev) | Size |
|---|---|---|
| 16-bit (F16) | 65% | 6.2 GB |
| Q8_0 | 60% | 3.3 GB |
| **Q6_K (shipped)** | **60%** | **2.5 GB** |
| Q4_K_M | 5%, garbled | 1.9 GB |

The base `qwen2.5:3b` works fine at Q4_K_M, but this fine-tuned model collapsed at 4 bits. My guess is that the
LoRA update is a small, precise change that 4-bit rounding wipes out or distorts. Q6_K keeps it at a 30% larger
size. The first export also merged the adapter into the 4-bit training copy of the model and then quantized
again, so the fixed pipeline merges into a 16-bit base and quantizes only once. The lesson: **evaluate the exact file
you ship, not just the model you trained.**

**Practical lessons from free GPUs:**
- Kaggle commits can sit in the GPU queue for hours, and an open interactive session can block them.
- A model download that printed a progress bar 10 times a second flooded the log, and the run died silently. The
  fix was to download quietly through the Ollama API with retries.
- Ollama's newest version imports safetensors folders through its MLX engine, which doesn't support Qwen2.
  Converting to GGUF with llama.cpp first avoids that.
- Running two teacher requests in parallel cut the time per question by about a third on the 2× T4.

**FinQA has label noise.** For example, one gold value is 0.00543 while its answer text says "43.7%". So no model
reaches 100%.

## Reproduce it

### Laptop (Windows, RTX 3050 6 GB)

```powershell
git clone https://github.com/AviPant/finqa-distill.git
cd finqa-distill
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q                     # 46 tests, no GPU or internet needed
python scripts/download_data.py         # clones FinQA
ollama pull qwen2.5:3b
python -m finqa.evaluate --model qwen2.5:3b --split dev --limit 200   # untuned baseline
```

Use `python -m pip`, not `pip`, inside the venv. Otherwise packages can land in the system Python.

### Teacher data (Kaggle, GPU T4 x2, Internet on, code uploaded as a dataset)

`notebooks/kaggle_week2_teacher_train.ipynb`: run it with **Save Version → Save & Run All**, once with
`START = 0` and once with `START = 1000`. Each run takes about 3 hours. The same thing from a command line:
```
python -m finqa.evaluate --model qwen2.5:32b --split train --seed 42 --start 0 --limit 1000 --workers 2 \
    --out results/teacher_train_0000.jsonl
```

### Training and export (Kaggle, GPU T4 x2)

`notebooks/kaggle_week2_train_student.ipynb`, with the code dataset and the teacher files attached as inputs.
Run it with `SMOKE = True` first (about 15 minutes), then with `SMOKE = False`. It builds the training set, trains,
merges into 16-bit, converts with llama.cpp to Q6_K, and tests both versions on 20 dev questions. Download
`qwen2.5-3b-finqa-Q6_K.gguf` and `Modelfile`. For a 2.7 GB file, Kaggle's sidebar download can fail, so bundle
the files into one zip or upload them to Hugging Face from the notebook.

### Evaluate the student

```powershell
cd Models
ollama create qwen2.5-3b-finqa -f Modelfile
cd ..
python -m finqa.evaluate --model qwen2.5-3b-finqa --split dev --limit 200 --out results/dev_qwen3b-finqa-q6_calc.jsonl
```

## Project layout

| File | Job |
|---|---|
| `finqa/data.py` | Loads FinQA, turns tables and report text into plain text, counts calculation steps |
| `finqa/prompts.py` | The `calc` prompt (reasoning + expression) and the `direct` prompt (number only) |
| `finqa/calc.py` | Safe calculator, never `eval()` |
| `finqa/answers.py` | Parses outputs (strict and lenient) and checks them against the gold answer |
| `finqa/llm.py` | Ollama client: temperature 0, seed 0, fixed context size |
| `finqa/evaluate.py` | Runs a model on a split (fixed shuffle, chunks, parallel requests, resume) and writes a summary by step count |
| `scripts/build_sft.py` | Filters the teacher's answers into the chat-format training set |
| `scripts/rescore.py` | Re-marks saved results with the current scorer |
| `notebooks/` | Kaggle notebooks: teacher baseline, teacher on train, student training and export |
| `results/` | Summaries and the training log (answer files are git-ignored) |

## Limitations and next steps

A detailed plan with exact steps is in [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md).


- **Teacher on test:** the teacher was only run on dev, so the share of the teacher gap closed is a dev number.
- **Hard questions:** 3+ step questions didn't improve. Ideas: sample the teacher several times on hard train
  questions and keep correct answers, or train on all ~6,000 train questions instead of 2,000.
- **Other students:** the 1.5B student, and a 7B student, which should still fit a 6 GB GPU at 4–5 bits.
- **Publish** the GGUF and LoRA adapter on Hugging Face with a model card.
