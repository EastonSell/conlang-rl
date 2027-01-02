# Training a network that writes LoRAs

The idea: a network (the head) reads a document about a language and writes a LoRA. The frozen starting model,
[R6](https://huggingface.co/EastonS/qwen3-1.7b-conlang-r6), puts it on and speaks the language without seeing the document again.

It trains on right answers, not with RL. Without the grammar the model gets almost nothing right, so a reward would nearly always be zero.
An answer gives an error at every token. R6's own weights never change; only the head learns.

It trains in two stages:

1. **Learning to read.** For 4,000 languages (`--read-first`) the head only names each grammar's rules: word order, where adjectives go, how plural is
   marked, 29 in all. The generator knows the right values. R6 does no tasks, so a language costs one look at its document.
2. **Learning to write LoRAs.** R6 wears each LoRA and does the language's tasks, and the error trains the head. Some tasks need only the words and some
   only the grammar. Naming the rules stays on as a small part of the error (`--rules`).

Most languages come as twins that differ in one rule. At the one word where twins' answers to the same sentence part, the head is also trained to choose its
own language's next word over its twin's (`--fork`). Without that it learns to write one LoRA for every language, because spelling pays far more in
the ordinary error than grammar does.

## Run it

```bash
# 1. The score to beat: R6 with the document in its prompt. Once.
.venv/bin/python -m conlang_rl.train_head --out runs/head-1 --baseline

# 2. Can it learn at all? Eight languages over and over. The loss should fall steadily.
.venv/bin/python -m conlang_rl.train_head --out runs/head-check --fixed-languages 8 --steps 300

# 3. The real run: new languages every step, until you press Ctrl+C. The same command carries on.
.venv/bin/python -m conlang_rl.train_head --out runs/head-1
```

The first stage runs by itself at the start of step 2 and of step 3 and is saved as `reader.pt`. For a quick check, add `--read-first 0`. If you stop during it,
it starts over.

It starts with small languages (about 30 words) in Latin letters, which cost the fewest tokens. Once those work, use a new `--out` with
`--scripts cheap`, then `--size 2` or `4`, then `--scripts all`.

**Memory.** R6 takes about 3.5 GB, and a pass of 1,536 tokens about 4 GB more. That was worked out from R6's shapes, not measured on a GPU. If memory runs
out, add `--tokens-per-pass 768`: slower, same result.

## Reading the scores

Every 250 steps it scores held-out languages and prints one line:

| | means |
|---|---|
| right | the LoRA from the language's own document |
| none | no LoRA: guessing |
| wrong document | the LoRA from another language's document |
| only words / only grammar | tasks that ask for words from the glossary, and translations whose words are given |
| where twins part | how often a LoRA takes its own language's way rather than its twin's. **50% means it ignores the document** |
| English | plain English tasks with and without the LoRA |
| rules named | how many of these languages' rules the head names right; guessing the commonest gets about half |

- **rules named stays near half:** the head cannot read yet. Nothing after that can work. Raise `--read-first`.
- **right is no better than wrong document:** the head ignores what it reads.
- **where twins part stays at 50%:** it does not steer by the rules yet. This is the first number that should move. In the small test below it took a few hundred steps.
- **English with the LoRA falls below without:** raise `--english`.

Everything is in `runs/<name>/metrics.jsonl`.

## Use it

```bash
.venv/bin/python -m conlang_rl.adapt --head runs/head-1 --document my_language.txt --out adapters/my_language
.venv/bin/python -m conlang_rl.adapt --head runs/head-1 --document my_language.txt --ask "Translate into Vasniv: The king sleeps."
```

The folder is a normal peft LoRA for R6, so vLLM and peft load it.

## The head

About 30 million weights by default. R6 reads the document up to layer 16 of 28, and the head looks at its hidden states there through four attention
blocks. 29 slots have to name the grammar's rules. The LoRA goes on `q_proj`, `v_proj` and `down_proj`, and its 8 ranks come in three kinds:

- **4 shared ranks** are the same for every language. They are an ordinary LoRA, trained directly.
- **2 ranks are written from the named rules** and nothing else.
- **2 ranks are written from everything found in the document**, which the words need.

The last two are written from how far a document is from the usual one, because documents have far more in common than not. It begins by writing an empty LoRA. This is the approach of Sakana AI's
[Text-to-LoRA](https://arxiv.org/abs/2506.06105) and [Doc-to-LoRA](https://pub.sakana.ai/doc-to-lora/), pointed at whole languages.

## What testing showed

All on a CPU. Nothing here says how well R6 will translate: no full run has been done yet.

**With R6 itself: which layer to read.** A small head read 65 twin pairs and named the rules of 21 pairs it had never seen. Guessing the commonest
value gets 48.7%.

| layer | rules named right, by random start | average |
|---|---|---|
| 4 | 59.6 | 59.6% |
| 8 | 66.3, 59.3 | 62.8% |
| 12 | 69.1, 66.9 | 68.0% |
| **16** | 78.9, 66.0, 71.8 | **72.2%** |
| 20 | 74.5, 71.3, 66.6 | 70.8% |
| 24 | 54.4, 62.5 | 58.5% |
| 28 (last) | 51.6, 52.1 | 51.9% |
| 12 and 16 | 64.2, 67.0 | 65.6% |
| 16 and 20 | 68.8 | 68.8% |
| 8, 16, 24 and 28 | 56.4 | 56.4% |

The middle is best, and 12 to 20 are too close to separate at two or three starts each. The last layers are the worst, and adding layers did not help. The head used to read four
depths including the last. Reading only to 16 also saves R6 the work of the last 12 layers.

**With R6 itself: can it learn to read new grammars?** Yes, for small languages in Latin letters. This is the full-size head on layer 16, trained only to name
rules, and tested on 80 languages in 40 twin pairs that it never trained on. Guessing gets 49%. "Twins" counts the one rule that differs in a pair,
right for both languages.

| languages trained on | steps of 8 | rules named right | twins |
|---|---|---|---|
| 120 | 150 | 88.4% | 18 of 34 |
| 440 | 150 | 90.5% | 27 of 34 |
| 472 (another random start) | 240 | 97.0% | 32 of 34 |
| 472 (the same run, finished) | 320 | 98.6% | 33 of 34 |

The first two runs were cut short. With few languages the head memorized them; with more it learned to tell twins apart. Naming a rule is not yet using it: whether
the LoRAs translate well is the next question.

**With a small model: do the LoRAs steer languages it has never seen?** It has started to. This used SmolLM2 (135 million weights), one vocabulary, and six
rules that vary. It trained on 116 combinations of those rules and was scored on 12 others, with sentences' words given. "Shift" is how far swapping in the
twin's LoRA moves the choice where the twins part (log odds); 0 means no steering.

| step | shift | takes its own way |
|---|---|---|
| 40 | 0.1 | 52% |
| 80 | 0.4 | 57% |
| 120 | 0.4 | 54% |
| 160 | 1.1 | 61% |
| 200 | 1.1 | 62% |
| 240 | 1.5 | 60% |
| 280 | 1.9 | 57% |
| 320 | 2.8 | 73% |

The run was stopped there, still improving. It is one random start and 116 choices per score, so single percentages are rough; the steady rise of the shift is
the better evidence. On just one pair of twins, with a version that had only the rule-written ranks, it took its own way 86 to 94% of the time after 20 to 40 steps.

What did not work on the way, each run for 50 to 140 steps: the ordinary error alone, preferring the whole answer over the twin's, and ranks that saw
the rules mixed with everything else. None moved off 50% or its equivalent. Learning new words from a document is **not** shown yet.

**Earlier tests with the small model.** These came before the head had to name rules or read one middle layer:

- **Step size.** At first one step changed the LoRA about 90 times more than an ordinary LoRA step, and the model was wrecked by step 3. `REACH` in
  `head.py` fixes the scale. If the loss jumps around, lower `--lr` first.
- **Reading.** Attention that starts by averaging the document could not read rules: on languages it had not trained on it named 29 to 30% of them, and
  always guessing the commonest gives 33%. Attention that starts out picky got 35 to 56% over 14 short runs, mostly around 40%.
- **More languages help.** About 33% with 50 twin pairs (guessing: 30%), about 41% with 125 (guessing: 33%).
- **Twins.** On four fixed languages it learned the words first. The LoRAs of twins came apart after about 70 steps: loss 0.002 with a language's own
  LoRA against 0.15 with its twin's.
