"""Turn a document about a language into a LoRA, with a head that train_head trained.

    python -m conlang_rl.adapt --head runs/head-1 --document my_language.txt --out adapters/my_language
    python -m conlang_rl.adapt --head runs/head-1 --document my_language.txt --ask "Translate into Vasniv: The king sleeps."

The document should look like the ones it trained on: a grammar, a glossary and examples. `python -m conlang_rl.conlang_gen2 lessons` writes some.
The folder it makes is a normal peft LoRA for the starting model; peft and vLLM load it.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", type=Path, required=True, help="a train_head run folder, or one of its checkpoints")
    ap.add_argument("--document", type=Path, required=True, help="a text file")
    ap.add_argument("--out", type=Path, help="where to write the LoRA")
    ap.add_argument("--ask", help="a question to answer with the LoRA on")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if not args.out and not args.ask:
        ap.error("give --out, --ask or both")
    import torch

    from .conlang_gen2 import CLOSED_BOOK
    from .head import AdaptedModel, load_head, save_lora
    from .train_head import latest_checkpoint

    checkpoint = args.head if (args.head / "state.json").exists() else latest_checkpoint(args.head)
    if checkpoint is None:
        raise SystemExit(f"No checkpoint in {args.head}")
    head, settings = load_head(checkpoint, args.device)
    model = AdaptedModel(settings["model"], args.device, torch.bfloat16 if args.device == "cuda" else torch.float32, tuple(settings["head"]["shapes"]))
    with torch.no_grad():
        adapter = model.write(head, args.document.read_text(encoding="utf-8").strip())
    if args.out:
        save_lora(adapter, args.out, settings["model"])
        print(f"Wrote the LoRA to {args.out}")
    if args.ask:
        model.adapter = adapter
        print(model.generate([f"{args.ask}\n\n{CLOSED_BOOK}"], max_new_tokens=300)[0])


if __name__ == "__main__":
    main()
