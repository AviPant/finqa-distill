# FinQA distillation: status and next steps

*Saved 1 December 2026. Paste this file into a new chat to pick up where we left off.*

## Where things stand

| Model | Dev (200) | Test (300) | Notes |
|---|---|---|---|
| Qwen2.5-32B teacher (Q4_K_M, Kaggle) | 76.0% | not run | 2,000 train answers generated, 76.4% correct |
| **Qwen2.5-3B distilled, Q6_K** | **66.0%** | **68.0%** | 2.5 GB, ~49 tok/s on RTX 3050 6 GB |
| Qwen2.5-3B untuned, Q6_K | 47.5% | 46.3% | same-precision baseline |
| Qwen2.5-3B untuned, Q4_K_M | 45.5% | 47.0% | |

**Training setup that worked:** 1,528 kept teacher answers (1,452 train / 76 val), QLoRA rank 16 on all
attention and MLP layers, 2 epochs, learning rate 2e-4, effective batch 8, loss on the answer only. It took 71 minutes on one
Kaggle T4. Validation loss went from 0.237 to 0.193 and never rose again.

**Export that worked:** merge the LoRA adapter into a **16-bit** base, convert with llama.cpp, and quantize **once to
Q6_K**. Q4_K_M breaks this fine-tuned model (5% vs 65% at 16-bit on 20 dev questions). Notebook cells 7–9 do this,
then test 20 dev questions before you download.

**Files to keep:** `Models/qwen2.5-3b-finqa-Q6_K.gguf` + `Modelfile`, `lora/` (the adapter backup, inside
`finqa_outputs.zip`), `results/teacher_train_0000.jsonl` and `teacher_train_1000.jsonl`, and the Kaggle datasets
`finqa-distill-code-1`, `finqa-teacher-data` and `finqa-teacher-data-v2`.

## Before any improvements

- [ ] Push to GitHub. `.gitignore` must include `Models/`, `*.gguf`, `data/FinQA/` and `results/*.jsonl`.
- [ ] Check the README renders on GitHub, including `docs/training_loss.png`.
- [ ] Add the project to your resume and LinkedIn.

## Improvements, in the suggested order

### 1. More teacher data (likely the biggest gain)
Only 2,000 of FinQA's ~6,250 train questions have been used so far.
1. In the Kaggle notebook **week 2** (teacher on train), set `START = 2000` and use **Save Version → Save & Run All**.
   Repeat with `START = 3000`, `4000`, `5000`, and `6000` (the last chunk is partial). Keep `SEED = 42`, so chunks never overlap.
   Each run takes about 3 hours plus queue time. Expect about 4,500+ usable examples in total.
2. Upload the new `teacher_train_*.jsonl` files to a teacher dataset and attach all of them to `finqa-train-student`.
3. Retrain with the same notebook (`SMOKE = False`). With about 3× the data, expect about 3× the training time (~3.5 h); consider
   1 epoch if validation loss flattens early.
4. Evaluate on dev, then on test, with a new output name (e.g. `dev_qwen3b-finqa-v2_calc.jsonl`).

### 2. More hard examples (for 3+ step questions)
Only 92 of the 1,528 training examples are 3+ step. For train questions the teacher got wrong, ask it 3–5 more
times with temperature ~0.7 and keep any correct answer. This needs a small new script (`--temperature` and a
"retry wrong ones" mode in `finqa/evaluate.py`).

### 3. A 7B student
In `finqa-train-student`, set `BASE = "unsloth/Qwen2.5-7B-Instruct"` and `NAME = "qwen2.5-7b-finqa"`. Training
takes roughly 2–3× longer. Export at Q5_K_M or Q6_K (about 5–6 GB), and check it fits the 6 GB RTX 3050. Test Q5 vs Q6 with
notebook cell 9 first.

### 4. Smaller items
- Run the teacher on the 300 test questions (one Kaggle run, ~1 h) to complete the test table.
- The 1.5B student: same notebook with `BASE = "unsloth/Qwen2.5-1.5B-Instruct"`.
- Publish the GGUF and adapter on Hugging Face with a model card.

## Gotchas learned the hard way
- Kaggle: use **Save & Run All** for long runs. Stop interactive sessions, or commits stay queued. Large files may not
  download from the sidebar, so zip them, split them, or upload them to Hugging Face. `/kaggle/working` holds about 20 GB.
- Ollama on Kaggle: download models through `/api/pull` with retries (progress-bar output floods the log). Newer Ollama
  can't import Qwen2 safetensors, so convert to GGUF with llama.cpp first.
- Laptop: use `python -m pip` inside `.venv`. Always use a **new** `--out` file name for a new model, or
  `evaluate.py` resumes the old run.
