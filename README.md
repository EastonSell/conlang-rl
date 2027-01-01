# conlang-rl

Reinforcement learning on translation puzzles in invented languages, with no fixed dataset: every step draws brand-new
puzzles from the [conlang puzzle generator](https://huggingface.co/datasets/EastonS/conlang-translation-puzzles), and
the generator's exact checker is the reward. Training starts from
[EastonS/qwen3-1.7b-conlang@v1-sft](https://huggingface.co/EastonS/qwen3-1.7b-conlang/tree/v1-sft) (Qwen3-1.7B
fine-tuned on reasoning traces; 11.0% on the benchmark; the repo's `main` branch already has run 2's RL merged in) and trains a new LoRA adapter on top.

Two methods, identical except for the reward:

- `grpo`: a correct answer earns 1 and anything else 0, so only puzzles with both right and wrong answers among
  their 8 teach anything. An answer still reasoning when its 3,072-token budget runs out is told it is out of time
  and writes a short reply, which is graded like any other. (Penalties for no answer and for a forced answer are
  available, `--no-answer-reward` and `--forced-penalty`, but run 1 below shows what they did.)
- `grad-ot`: the same, plus the Grad-OT bonus from
  [Training Algorithmic Creativity with Policy-Gradient Optimal Transport](https://gradient-compass-lab.lovable.app/)
  (see [How Grad-OT is used here](#how-grad-ot-is-used-here)).

Progress is measured on the 240 puzzles of the Kaggle benchmark
[Conlang Translation Puzzles](https://www.kaggle.com/benchmarks/eastonsell/conlang-translation-puzzles), graded
exactly as the Kaggle notebooks graded the fine-tuned models.

## The models

Small Qwen3 models trained to translate languages they have never seen, from a grammar, a word list and a few examples.
**[Try the live demo](https://huggingface.co/spaces/EastonS/read-an-invented-language)**, or see
[all of them in one place](https://huggingface.co/collections/EastonS/conlang-small-models-that-read-invented-languages-6b32dbf20444e0ac9af36de8).

| Model | 240-puzzle benchmark | 2,176 new puzzles | Small files for Ollama and llama.cpp |
|---|---|---|---|
| [Qwen3-4B Conlang](https://huggingface.co/EastonS/qwen3-4b-conlang) | **24.8%** ± 4.7 | **26.2%** ± 1.7 | [GGUF](https://huggingface.co/EastonS/qwen3-4b-conlang-GGUF) |
| [Qwen3-1.7B Conlang v3](https://huggingface.co/EastonS/qwen3-1.7b-conlang-v3) | 17.7% ± 4.2 | 21.7% ± 1.6 | [GGUF](https://huggingface.co/EastonS/qwen3-1.7b-conlang-v3-GGUF) |
| [Qwen3-1.7B Conlang v2](https://huggingface.co/EastonS/qwen3-1.7b-conlang-v2) | 14.2% ± 3.8 | 17.9% ± 1.4 | |
| [Qwen3-1.7B Conlang v1](https://huggingface.co/EastonS/qwen3-1.7b-conlang) | 14.6% ± 4.0 | | |
| Qwen3-1.7B, before training | 0.4% | | |

± is a 95% confidence interval over puzzles. v3 and the 4B came from longer runs than the ones described below, with newer
code that is not in this branch yet; their model pages say how they were made.

## Each step

1. Draw 16 fresh puzzles from the generator. Puzzles of the benchmark's word-order and case combinations (the test
   split's) are never drawn, so the benchmark stays unseen; `tests/test_core.py` checks this.
2. Sample 8 answers to each with vLLM, using the newest adapter. Answers that reach the reasoning budget get the line
   "I am out of time, so I will give my best answer now." and the end of the reasoning appended, then up to 384
   tokens to answer. The appended tokens are not the model's, so they are left out of training.
3. Grade every answer with the benchmark's checker: the last `<answer>` after the reasoning.
4. Turn rewards into advantages within each puzzle's group of 8. Groups where all 8 got the same reward teach nothing
   and are skipped.
5. Take one optimizer step on the LoRA adapter, then save it; vLLM loads it for the next step.

Puzzles are drawn from 12 buckets (grammar or olympiad, Latin, Hebrew or Arabic letters, into the language or into
English). Each bucket's chance follows how often the model half-solves it, so effort goes where there's something to
learn, while every bucket keeps a minimum share. With the default starting model, the estimates start from its
benchmark accuracy per bucket (from 48% for grammar puzzles in Latin letters into English to 0% for all olympiad
puzzles), so olympiad puzzles start at about a fifth of the draws instead of half; `--no-bucket-prior` starts
every bucket as unknown.

## Hardware

Made for an RTX 5070 Ti (16 GB) plus an RTX 2070 Super (8 GB):

| GPU | Job |
|---|---|
| 5070 Ti | training and answer sampling, sharing the card: vLLM sleeps while the trainer runs, and the trainer moves its copy of the model to CPU memory while vLLM samples, so vLLM gets nearly all of the card |
| 2070 Super | scoring checkpoints on the benchmark while training continues |

Plug your monitor into the 2070 Super so the 5070 Ti's memory stays free. One GPU also works: run training, then score
the checkpoints afterwards.

## Setup

Linux, or Windows with WSL2 (Ubuntu):

- **Windows:** run `wsl --install` in PowerShell, restart, open Ubuntu, and do everything below inside it. Keep the
  repository in your Linux home folder (`~/`), not under `/mnt/c`, which is much slower. The normal Windows NVIDIA
  driver provides the GPU inside WSL; don't install a Linux driver there.
- **Driver:** NVIDIA 580 or newer (CUDA 13). Check with `nvidia-smi`.
- **Compiler:** Triton builds small kernels at startup, so it needs gcc and the Python headers: `sudo apt install -y build-essential python3-dev`.

```bash
git clone https://github.com/EastonSell/conlang-rl.git
cd conlang-rl
./setup.sh
```

`setup.sh` installs [uv](https://docs.astral.sh/uv/) if needed, builds `.venv` with the pinned packages in
`requirements.lock` (vLLM 0.35.0, PyTorch 2.14, transformers 5.25, peft 0.22), and checks both GPUs. It downloads
about 6 GB.

## Run

Train (stop with Ctrl+C at any time; the same command resumes from the last checkpoint, saved every 10 steps):

```bash
.venv/bin/python -m conlang_rl.train --out runs/grpo
```

In a second terminal, score the starting model, then each new checkpoint, on the 2070 Super:

```bash
.venv/bin/python -m conlang_rl.evaluate --watch runs/grpo
```

Then the same with Grad-OT, for comparison:

```bash
.venv/bin/python -m conlang_rl.train --method grad-ot --out runs/grad-ot
```

```bash
.venv/bin/python -m conlang_rl.evaluate --watch runs/grad-ot
```

Compare the runs:

```bash
.venv/bin/python -m conlang_rl.report runs/grpo runs/grad-ot
```

Each step prints a line like
`step 12 | pass 0.231 | answered 0.97 | cut off 0.40 | forced right 0.05 | 2,350 tok | informative 12/16 | pg -0.0123 | gnorm 0.310 | gen 3.1m (2,100 tok/s) train 1.2m`:
the share of answers that were right, that gave an answer, and that reached the budget; how many of those forced
answers were right; mean answer length; how many puzzles had mixed results (only those train); the loss and gradient
norm; and the minutes spent sampling (with tokens per second) and training.

## What gets written

| path | contents |
|---|---|
| `runs/<name>/metrics.jsonl` | one line per step: pass rate overall and per bucket, lengths, loss, timing, Grad-OT diagnostics |
| `runs/<name>/samples.jsonl` | a few full answers at step 1 and every 10 steps, to read what the model writes |
| `runs/<name>/checkpoints/step_N/` | the adapter, optimizer state and puzzle-stream state |
| `runs/<name>/eval/step_N.json` | benchmark score of checkpoint N (`step_0` is the starting model), with every answer next to it |

To use a trained adapter elsewhere, load `runs/<name>/checkpoints/step_N/adapter` with peft on top of
`EastonS/qwen3-1.7b-conlang`, `revision="v1-sft"`. On the `main` branch it would apply run 2's update twice.

## Settings worth knowing

| flag | default | notes |
|---|---|---|
| `--steps` | 0 (until stopped) | |
| `--puzzles-per-step`, `--group-size` | 16, 8 | 128 answers per step |
| `--max-new-tokens` | 3072 | the reasoning budget; the benchmark allows 7,168. 3,072 made steps 23% faster than 4,096 with as many informative groups |
| `--no-stop-loops` | off | by default an answer that repeats a 1- to 64-token pattern 6 times in a row is stopped and forced to answer, like one that runs out of budget |
| `--answer-tokens` | 384 | room for the forced reply when the budget runs out; 0 turns forcing off (such answers then count as no answer) |
| `--forced-penalty`, `--no-answer-reward` | 0, 0 | penalties for a forced answer and for no answer; run 1 shows what -0.5 and 0.3 did |
| `--lr` | 1e-5 | LoRA rank 32, alpha 64 |
| `--temperature`, `--top-p`, `--top-k` | 0.6, 0.95, 20 | the benchmark's sampling settings; at 1.0 / 1.0 / none the model was right on 0.8% of answers instead of about 10%, so few groups had anything to teach. The trainer's log-probabilities use the same temperature |
| `--advantage` | `rank` | `rank`: the Grad-OT writeup's quantile ranks; `grpo`: (reward - mean) / std |
| `--kl-coef` | 0 | the writeup used 0.015; costs one more forward pass per answer |
| `--vllm-memory` | all free memory less 1.5 GB | share of the 5070 Ti that vLLM takes while sampling; memory the display uses is left alone |
| `--kv-cache-dtype` | `fp8` on RTX 40 series and newer, else `auto` | `fp8` stores the answers in progress at half the size: 1.9 times the tokens per second on the 5070 Ti, with no difference in accuracy over 256 sampled answers. Its kernel is compiled on first use (about a minute, then cached) with the CUDA compiler that came with the pinned packages. `auto` keeps the model's own type |
| `--model` | `EastonS/qwen3-1.7b-conlang@v1-sft` | any Qwen3 model, e.g. `Qwen/Qwen3-0.6B`; `repo@version` picks a branch, tag or commit |

If you run out of GPU memory, lower `--vllm-memory` (e.g. 0.7) or `--max-new-tokens`, or add `--enforce-eager`.

## How Grad-OT is used here

As in the writeup, each answer becomes a point on a 512-dimensional sphere. The point is the gradient of the answer's
mean log-probability with respect to the top 4 layers' attention projection weights, CountSketched to 512 numbers and
normalized. "Creative" answers are the correct ones and "routine" answers are the rest. Exact optimal transport under
cosine cost pairs routine with creative answers across the whole step, the smaller set repeated to match the larger.
The pairs give a direction from routine toward creative. Each correct answer gets the bonus
`0.25 * clip(cos(its point, that direction), -0.5, 1)` added to its reward. With rank advantages, the bonus reorders the
correct answers within their group, as in the writeup.

Differences from the writeup: "creative" means correct here, where the writeup meant beating a starter program's score;
wrong and unanswered ones get 0, as every routine attempt did in the writeup; there is no White Circle
taste multiplier; and Qwen3 has no Mamba in/out projections, so only q/k/v/o are sketched (`--ot-modules all` adds the
MLP).

The writeup reports few tasks and seeds, so treat Grad-OT as an experiment: compare its benchmark scores against
`grpo` at the same step counts before trusting it.

## Worked solutions

`conlang_rl/worked.py` writes step-by-step solutions to fresh puzzles, as data for supervised fine-tuning. A program
writes them from the generator's own rules, on the CPU, with no model and no API calls:

```bash
.venv/bin/python -m conlang_rl.worked --count 10000 --out data/worked.jsonl
```

```bash
.venv/bin/python -m conlang_rl.worked --show 7000003 --mode olympiad --direction to_language
```

They are meant for the puzzles RL cannot reach: the starting model was fine-tuned on 50 olympiad solutions and has
never solved an olympiad puzzle on the benchmark, so those groups give no signal. A solution argues only from its
prompt. In olympiad mode each root, affix, sound change and order rule is cited from an example sentence that shows it,
and each affix from a second word too; about 9% of olympiad puzzles are dropped because their examples leave a form
open. The first command spreads its puzzles evenly over the 12 buckets and never uses a language of the benchmark's
kind. Over 29,019 puzzles, all 27,752 solutions passed the benchmark's checker. Median length is 270 to 590 tokens by
bucket, and the longest measured was 1,716.

Fine-tune a new adapter on them, then score it on new puzzles:

```bash
.venv/bin/python -m conlang_rl.sft --data data/worked.jsonl --out runs/sft-1
```

```bash
.venv/bin/python -m conlang_rl.evaluate --gpu largest --fresh 240 --n 2 --adapter runs/sft-1/checkpoints/step_625/adapter --out runs/sft-1/fresh
```

`--fresh 240` draws puzzles with the benchmark's balance and its held-out kind of language, but none of its puzzles, so
models can be compared without choosing on the benchmark. `worked --olympiad 0.7` makes 70% of the solutions olympiad.

## Results so far

**Run 1 made the model worse.** `train --out runs/grpo-1 --steps 120` with the defaults of commit aebb398, scored
on the benchmark's 240 puzzles (2 samples each, 7,168 tokens) and paired by puzzle against the starting model:

| | accuracy | change (95% CI) | median answer tokens | at the token limit |
|---|---|---|---|---|
| start | 0.110 | | 3,333 | 24% |
| step 40 | 0.090 | -2.1 pts (-4.0 to -0.2) | 1,619 | 7% |
| step 80 | 0.085 | -2.5 pts (-5.2 to +0.2) | 965 | 1% |
| step 120 | 0.079 | -3.1 pts (-5.4 to -0.9) | 902 | 0% |

The cause is the reward. Advantages use only the order of rewards within a group of 8, not their size, and a
wrong answer that finished on its own (0) outranked a forced one (-0.3) and no answer (-0.5). Most groups had no
right answer, so most of the signal said "finish sooner": within about 60 steps the model stopped needing forced
answers and its answers shrank to a third, while the share of right answers in training stayed flat. Shorter
reasoning cost accuracy, most of it on grammar puzzles (0.221 to 0.158).

**Without the penalties the collapse is gone, but there is no clear gain yet.** Same scoring, from the same start
(0.110):

| run | change from run 1 | step 40 | step 80 |
|---|---|---|---|
| run 2 | `--no-answer-reward 0 --forced-penalty 0` (now the default) | 0.123 | 0.121 (+1.0 pts, 95% CI -1.6 to +3.7) |
| run 3 | run 2 plus `--partial-credit 0.5 --shaping-weight 1.5 --shaping-advantage centered` | 0.115 | 0.108 |

Run 2 kept its answer length. Run 3's partial credit made 15 of 16 groups informative instead of 5 or 6, but exact
answers did not improve. No run has solved an olympiad puzzle on the benchmark (0 of 240).

**Run 2 continued to step 231: the best checkpoint so far, still inside its confidence interval.** Same settings,
resumed from step 80:

| run 2 checkpoint | accuracy | change from start (95% CI) | puzzles better / worse | median answer tokens | at the token limit |
|---|---|---|---|---|---|
| step 160 | 0.121 | +1.0 pts (-0.9 to +3.0) | 11 / 6 | 2,698 | 11% |
| step 230 | 0.133 | +2.3 pts (-0.2 to +4.8) | 21 / 9 | 5,021 | 31% |

Step 230's adapter is in the `run2-step230` release of this repository. Its answers are longer than the starting
model's, so it gains under an unlimited budget and may not under a tight one. The run was meant to reach step 240,
but from step 232 the sampler returned garbage (pass 0.000, about 90% of answers stopped as loops, 212 tokens/s
instead of about 3,300). The trainer skipped those steps, so the adapter saved at step 240 is the step-231 adapter
and is healthy; the fault was in the sampling engine, most likely after the GPU was shared with another program, and
has not been reproduced. Until a run shows a gain outside its confidence interval, treat the speed figures below as
speed only.

**On fresh puzzles, run 2's gain mostly disappears, and worked solutions do about as well with far shorter answers.**
All three models on the same 240 fresh puzzles, 2 samples each, 7,168 tokens, `--kv-cache-dtype fp8`:

| | `v1-sft` | run 2, step 230 (merged) | `v1-sft` + worked solutions |
|---|---|---|---|
| accuracy (95% CI) | 0.102 (± 0.035) | 0.108 (± 0.035) | 0.125 (± 0.039) |
| grammar, right answers of 240 | 49 | 51 | 54 |
| olympiad, right answers of 240 | 0 | 1 | 6 |
| at the token limit | 21% | 28% | 0% |
| median answer tokens | 3,349 | 4,676 | 394 |

Paired by puzzle, run 2 is +0.6 points over `v1-sft` (95% CI -2.4 to +3.6), so part of its benchmark gain probably came
from choosing step 230 on the benchmark. The third model is one pass over 10,000 worked solutions, 70% of them olympiad
(625 steps of 16, learning rate 1e-4, 55 minutes on the 5070 Ti). It is +2.3 points over `v1-sft` (-1.4 to +6.0) and
+1.7 over run 2 (-2.1 to +5.5): not a proven gain overall. Its 6 olympiad answers come from 5 puzzles, all in Latin
letters and into English. It has not been scored on the benchmark.

## Speed

One step at the defaults (16 puzzles x 8 answers, `grpo`) on the 5070 Ti, under WSL2 with about 1.3 GB of its
memory held by Windows. Step 1 of each run:

| version | vLLM memory | answers in progress fit (tokens) | sampling | tokens/s | informative groups | whole step |
|---|---|---|---|---|---|---|
| first version, temperature 1.0 | 55% | 36,352 | 6.3 min | 1,283 | 5 of 16 | 7.3 min |
| first version, temperature 0.6 | 55% | 36,352 | 4.6 min | 1,387 | 14 of 16 | 6.4 min |
| now, 4,096-token budget | 83% | 77,396 | 3.6 min | 1,777 | 14 of 16 | 5.3 min |
| now, 3,072-token budget | 83% | 77,813 | 2.6 min | 2,118 | 15 of 16 | 4.1 min |
| now, 4,096-token budget, `--kv-cache-dtype fp8` | 83% | 141,553 | 1.9 min | 3,354 | 11 of 16 | 3.4 min |
| now, defaults (3,072-token budget, fp8, loops stopped, bucket priors) | | 140,369 | 1.3 min | 3,537 | 14 of 16 | 2.5 min |

That last row is `python -m conlang_rl.train --out runs/check` with nothing else set. Its step 1 had 16% right
answers, against 0.8% in the first row; part of that comes from the bucket priors drawing more of the puzzles the
model can solve. In a sampling-only test of 256 answers (32 puzzles x 8, 4,096 tokens), fp8 gave 4,076 tokens/s
against 2,097 with the same pass rate within noise, and stopping looping answers ended 25 of them early, none of
which were right.

The trainer itself peaks at about 5 GB. Each new token reads the stored context of every answer in progress, so
speed depends mostly on how many bytes those contexts take: fp8 halves them, and the shorter budget and stopping
looping answers shorten them. Steps with `--method grad-ot` take longer: one extra backward pass per answer for the gradient sketches.

On a Kaggle T4 the same changes made no difference: vLLM has no fast attention kernel for that GPU, so it is limited
by computation, not memory.

Scoring 240 puzzles at 7,168 tokens on the 2070 Super will likely take 2 to 3 hours per checkpoint, which is why the
scorer skips ahead to the newest one.

## Tests

```bash
.venv/bin/python -m pytest -q tests/
```

These run on the CPU: grading, the puzzle stream, advantages, the Grad-OT math, and two RL steps end to end with a
tiny random model.

## Files

- `conlang_rl/conlang_gen.py`: the puzzle generator, copied unchanged from `generator/conlang.py` in
  [EastonS/conlang-translation-puzzles](https://huggingface.co/datasets/EastonS/conlang-translation-puzzles).
- `conlang_rl/conlang_gen2.py`: version two of the generator, with 90 scripts, real-language grammars and about 1,000 words; see [V2.md](V2.md).
- `conlang_rl/train_head.py`: trains a network that reads a document about a language and writes a LoRA for it; see [TRAIN_HEAD.md](TRAIN_HEAD.md).
  `head.py`: the network. `adapt.py`: use it on a document of your own.
- `conlang_rl/train.py`: the RL loop. `policy.py`: the LoRA model, log-probabilities, gradient sketches and updates.
  `rollout.py`: vLLM sampling with the adapter hot-loaded each step. `grad_ot.py`, `advantages.py`, `grading.py`,
  `puzzles.py`: the pieces above.
- `conlang_rl/worked.py`: worked solutions. `sft.py`: fine-tuning on them. `models.py`: the starting
  model and its version.
- `conlang_rl/evaluate.py`: benchmark scoring. `report.py`: run comparison. `check.py`: GPU check.
