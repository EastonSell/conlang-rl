# Training a network that writes LoRAs

The idea: a network (the head) reads a document about a language and writes a LoRA. The frozen starting model,
[R6](https://huggingface.co/EastonS/qwen3-1.7b-conlang-r6), puts it on and speaks the language without seeing the document again.

It trains on right answers, not with RL. Without the grammar the model gets almost nothing right, so a reward would nearly always be zero.
An answer gives an error at every token. R6's own weights never change; only the head learns.

## Run it

```bash
# 1. The score to beat: R6 with the document in its prompt. Once.
.venv/bin/python -m conlang_rl.train_head --out runs/head-1 --baseline

# 2. Can it learn at all? Eight languages over and over. The loss should fall steadily.
.venv/bin/python -m conlang_rl.train_head --out runs/head-check --fixed-languages 8 --steps 300

# 3. The real run: new languages every step, until you press Ctrl+C. The same command carries on.
.venv/bin/python -m conlang_rl.train_head --out runs/head-1
```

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
| own / twin | sentences where one rule matters, with the LoRA of the language itself or of a twin that differs in that rule |
| English | plain English tasks with and without the LoRA |

- **right is no better than wrong document:** the head ignores what it reads.
- **right beats wrong, but own is no better than twin:** it has learned words, not rules.
- **English with the LoRA falls below without:** raise `--english`.

Everything is in `runs/<name>/metrics.jsonl`.

## Use it

```bash
.venv/bin/python -m conlang_rl.adapt --head runs/head-1 --document my_language.txt --out adapters/my_language
.venv/bin/python -m conlang_rl.adapt --head runs/head-1 --document my_language.txt --ask "Translate into Vasniv: The king sleeps."
```

The folder is a normal peft LoRA for R6, so vLLM and peft load it.

## The head

About 29 million weights by default. R6 reads the document, and the head looks at its hidden states at four depths. One learned slot per layer, matrix
and rank (28 x 3 x 8) reads them through four attention blocks, and becomes one row of the LoRA's A and B on `q_proj`, `v_proj` and `down_proj`.
It begins by writing an empty LoRA. This is the approach of Sakana AI's
[Text-to-LoRA](https://arxiv.org/abs/2506.06105) and [Doc-to-LoRA](https://pub.sakana.ai/doc-to-lora/), pointed at whole languages.

## What testing showed

All on a CPU with a 135-million-weight model (SmolLM2), except one training step with R6 itself. Nothing here says how well R6 will do.

- **Step size.** At first one step changed the LoRA about 90 times more than an ordinary LoRA step, and the model was wrecked by step 3. `REACH` in
  `head.py` fixes the scale. If the loss jumps around, lower `--lr` first.
- **Reading.** Attention that starts by averaging the document could not read rules: on languages it had not trained on it named 29 to 30% of them, and
  always guessing the commonest gives 33%. Attention that starts out picky got 35 to 56% over 14 short runs, mostly around 40%.
- **More languages help.** About 33% with 50 twin pairs (guessing: 30%), about 41% with 125 (guessing: 33%).
- **Twins.** On four fixed languages it learned the words first. The LoRAs of twins came apart after about 70 steps: loss 0.002 with a language's own
  LoRA against 0.15 with its twin's.

So expect `right` to pull away from `wrong document` first, and `own` from `twin` much later.
