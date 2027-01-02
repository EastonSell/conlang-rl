"""A network that reads a document about a language and writes a LoRA for it.

The frozen model reads the document. The head looks at what a middle layer made of it, and fills in one vector for every (layer, matrix,
rank) slot of the LoRA. It starts by writing an empty LoRA, so step 0 is exactly the model you started from. Further slots have to name the
language's grammar rules, which teaches the head to read.

One network writes every layer's part: each slot starts from the sum of a layer, a matrix and a rank embedding, and a small set of
per-layer gains adapts the result to that layer.
"""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MATRICES = ("q_proj", "v_proj", "down_proj")  # attention for using a word in place, down_proj for storing what it means
SHARPNESS = 20.0
REACH = 48.0  # how far one training step moves the LoRA
SHARED_RATE = 10.0  # the shared ranks are an ordinary LoRA and learn this many times faster than the network: 3e-3 against 3e-4


def find_matrices(model, names=MATRICES) -> dict[tuple[int, str], nn.Linear]:
    """The model's linear layers the LoRA attaches to: {(layer, name): module}."""
    found = {}
    for number, layer in enumerate(model.model.layers):
        for path, module in layer.named_modules():
            name = path.rsplit(".", 1)[-1]
            if name in names:
                found[(number, name)] = module
    return found


def even_out(states: torch.Tensor) -> torch.Tensor:
    """Scale each word's features to a typical size of 3 and clip at 10. A handful of features in these models are so large that they
    would otherwise drown out the rest."""
    typical = states.abs().median(-1, keepdim=True).values
    return (3 * states / (typical + 1e-6)).clamp(-10, 10)


class Attention(nn.Module):
    """Attention that starts out picky: queries and keys are normalized and the match is sharpened, so that each slot looks at a few
    words. Plain attention starts by averaging the whole document, and one changed rule disappears in the average."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.sharpness = nn.Parameter(torch.full((1, heads, 1, 1), SHARPNESS))
        self.q, self.kv, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, width)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(1, x.shape[0], self.heads, -1).transpose(1, 2)

    def forward(self, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        key, value = self.kv(source).chunk(2, dim=-1)
        query, key = F.normalize(self.split(self.q(x)), dim=-1) * self.sharpness, F.normalize(self.split(key), dim=-1)
        mixed = F.scaled_dot_product_attention(query, key, self.split(value), scale=1.0)
        return self.out(mixed.transpose(1, 2).reshape(x.shape))


def middle(layers: int) -> list[int]:
    """The layer a grammar is easiest to read from: 16 of R6's 28 (TRAIN_HEAD.md has the comparison)."""
    return [round(layers * 4 / 7)]


class Block(nn.Module):
    """The slots read the document, then each other, then think."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.read_norm, self.read = nn.LayerNorm(width), Attention(width, heads)
        self.talk_norm, self.talk = nn.LayerNorm(width), Attention(width, heads)
        self.think = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, slots: torch.Tensor, document: torch.Tensor) -> torch.Tensor:
        slots = slots + self.read(self.read_norm(slots), document)
        normed = self.talk_norm(slots)
        slots = slots + self.talk(normed, normed)
        return slots + self.think(slots)


class Head(nn.Module):
    def __init__(self, hidden: int, layers: int, shapes: dict[str, tuple[int, int]], rank: int = 8, width: int = 512, depth: int = 4,
                 heads: int = 8, taps: list[int] | None = None, rules: dict[str, list] | None = None):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "shapes": {k: list(v) for k, v in shapes.items()}, "rank": rank, "width": width,
                       "depth": depth, "heads": heads, "taps": taps or middle(layers), "rules": rules or {}}
        self.names, self.layers, self.rank = list(shapes), layers, rank
        # The LoRA's ranks come in three kinds: shared ones, the same for every language, which are an ordinary LoRA; ones written only from
        # the rules that the head has named; and ones written from everything it finds in the document, which the words need.
        self.shared = rank // 2
        self.ruled = (rank - self.shared) // 2 if rules else 0
        self.tap_layers = self.config["taps"]  # it reads the model's hidden states after these layers
        self.taps = nn.ModuleList(nn.Linear(hidden, width) for _ in self.tap_layers)
        self.document_norm = nn.LayerNorm(width)
        self.layer_slots = nn.Parameter(torch.randn(layers, 1, 1, width) * 0.5)
        self.matrix_slots = nn.Parameter(torch.randn(1, len(shapes), 1, width) * 0.5)
        self.rank_slots = nn.Parameter(torch.randn(1, 1, rank - self.shared, width) * 0.5)
        # One more slot per grammar rule. It has to name the language's value for that rule, and the LoRA's slots can ask it.
        self.rules = rules or {}
        self.rule_slots = nn.Parameter(torch.randn(len(self.rules), width) * 0.8)
        self.name_rule = nn.ModuleDict({name: nn.Linear(width, len(values)) for name, values in self.rules.items()})
        if self.rules:  # what it makes of the rules goes straight to every slot of the LoRA, and each slot works out what that means for it
            self.tell = nn.Linear(sum(len(values) for values in self.rules.values()), width)
            nn.init.normal_(self.tell.weight, std=len(self.rules) ** -0.5)
            self.settle = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        # Documents have far more in common than not, and a LoRA made from all of it hardly differs between languages (5%, and 0.7% between
        # twins). So the head keeps track of what it usually finds, and writes a language's own ranks from how far this document is from that.
        self.register_buffer("usual", torch.zeros(layers * len(shapes) * (rank - self.shared), width))
        self.register_buffer("spread", torch.ones(layers * len(shapes) * (rank - self.shared), 1))
        self.write_a = nn.ModuleDict({name: nn.Linear(width, size[0], bias=False) for name, size in shapes.items()})
        self.write_b = nn.ModuleDict({name: nn.Linear(width, size[1], bias=False) for name, size in shapes.items()})
        self.shared_a = nn.ParameterDict({name: nn.Parameter(torch.randn(layers, self.shared, size[0]) * size[0] ** -0.5) for name, size in shapes.items()})
        self.shared_b = nn.ParameterDict({name: nn.Parameter(torch.zeros(layers, self.shared, size[1])) for name, size in shapes.items()})
        self.gain_a = nn.ParameterDict({name: nn.Parameter(torch.ones(layers, 1, size[0])) for name, size in shapes.items()})
        self.gain_b = nn.ParameterDict({name: nn.Parameter(torch.ones(layers, 1, size[1])) for name, size in shapes.items()})
        for name in shapes:
            nn.init.normal_(self.write_a[name].weight)
            nn.init.zeros_(self.write_b[name].weight)  # an empty LoRA to begin with
        # Every number in a LoRA is a sum over `width` weights that Adam moves together, so without these factors one step would change
        # the LoRA hundreds of times more than a step of ordinary LoRA training, and wreck the model within three.
        self.scale_a = {name: (width * size[0]) ** -0.5 for name, size in shapes.items()}
        self.scale_b = REACH / width

    def places(self) -> torch.Tensor:
        """What tells the slots of a language's own ranks apart: [layers, matrices, ranks, width]."""
        return self.layer_slots + self.matrix_slots + self.rank_slots

    def think(self, states: list[torch.Tensor], only_rules: bool = False) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Read a document, given its hidden states [tokens, hidden] at each tap. Returns the finished slots of the LoRA and of the rules."""
        document = self.document_norm(sum(tap(even_out(state)) for tap, state in zip(self.taps, states)))
        slots = self.rule_slots if only_rules else torch.cat([self.places()[:, :, self.ruled:].flatten(0, 2), self.rule_slots])
        for block in self.blocks:
            slots = block(slots, document)
        cut = len(slots) - len(self.rules)
        slots, rule_slots = slots[:cut], self.norm(slots[cut:])
        if only_rules:
            return None, rule_slots
        if self.rules:
            named = [layer(slot).float().softmax(-1) for slot, layer in zip(rule_slots, self.name_rule.values())]
            places = self.places()
            slots = torch.cat([places[:, :, :self.ruled], slots.view(self.layers, len(self.names), -1, places.shape[-1])], dim=2).flatten(0, 2)
            slots = slots + self.tell(torch.cat(named).detach())
            slots = slots + self.settle(slots)
        return self.norm(slots), rule_slots

    def rule_error(self, slots: torch.Tensor, typology: dict) -> tuple[torch.Tensor, dict[str, bool]]:
        """How badly the rule slots name a language's rules (mean cross-entropy), and which they name right."""
        errors, right = [], {}
        for slot, (name, values) in zip(slots, self.rules.items()):
            if typology.get(name) in values:
                scores = self.name_rule[name](slot).float()
                errors.append(nn.functional.cross_entropy(scores, torch.tensor(values.index(typology[name]), device=scores.device)))
                right[name] = int(scores.argmax()) == values.index(typology[name])
        return torch.stack(errors).mean(), right

    def forward(self, states: list[torch.Tensor]) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        return self.lora(self.think(states)[0])

    def lora(self, slots: torch.Tensor) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        """(A, B) per (layer, matrix), of shape [rank, inputs] and [rank, outputs]; the LoRA adds (x @ A.T) @ B."""
        unusual = ((slots.float() - self.usual) / self.spread).view(self.layers, len(self.names), self.rank - self.shared, -1)
        slots = self.places() + unusual
        out = {}
        for i, name in enumerate(self.names):
            a = self.write_a[name](slots[:, i]) * self.gain_a[name] * self.scale_a[name]
            b = self.write_b[name](unusual[:, i]) * self.gain_b[name] * self.scale_b
            a, b = torch.cat([self.shared_a[name], a], dim=1), torch.cat([self.shared_b[name], b], dim=1)
            for layer in range(self.layers):
                out[(layer, name)] = (a[layer], b[layer])
        return out

    def groups(self) -> list[dict]:
        """The weights for an optimizer, each group with its share of the learning rate."""
        shared = [*self.shared_a.values(), *self.shared_b.values()]
        ids = {id(p) for p in shared}
        return [{"params": [p for p in self.parameters() if id(p) not in ids], "share": 1.0}, {"params": shared, "share": SHARED_RATE}]

    @torch.no_grad()
    def remember(self, slots: torch.Tensor, weight: float = 0.02) -> None:
        """Update what is usual with one more document's slots, or set it from a stack of them [documents, slots, width]."""
        slots = slots.float()
        if slots.dim() == 3:
            self.usual.copy_(slots.mean(0))
            self.spread.copy_((slots - self.usual).pow(2).mean((0, 2)).sqrt()[:, None] + 1e-4)
        else:
            squared = (slots - self.usual).pow(2).mean(1, keepdim=True)
            self.spread.copy_((self.spread ** 2 * (1 - weight) + squared * weight).sqrt())
            self.usual.lerp_(slots, weight)


class Patch:
    """Adds the current LoRA to one linear layer's output."""

    def __init__(self, model: "AdaptedModel", place: tuple[int, str]):
        self.model, self.place = model, place

    def __call__(self, module, inputs, output):
        if self.model.adapter is None:
            return output
        a, b = self.model.adapter[self.place]
        x = inputs[0]
        return output + (x @ a.to(x.dtype).T) @ b.to(x.dtype)


class ReadEnough(Exception):
    """Stops the model once the layers that are read have run."""


class AdaptedModel:
    """The frozen model, able to wear one LoRA at a time."""

    def __init__(self, name: str, device: str, dtype: torch.dtype, matrices=MATRICES):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .models import split_model

        repo, revision = split_model(name)
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        self.model.requires_grad_(False)
        self.device, self.dtype, self.adapter = torch.device(device), dtype, None
        self.matrices = find_matrices(self.model, matrices)
        for place, module in self.matrices.items():
            module.register_forward_hook(Patch(self, place))
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def new_head(self, **options) -> Head:
        shapes = {name: (module.in_features, module.out_features) for (_, name), module in self.matrices.items()}
        config = self.model.config
        return Head(config.hidden_size, config.num_hidden_layers, shapes, **options).to(self.device)

    @torch.no_grad()
    def read(self, document: str, taps: list[int]) -> list[torch.Tensor]:
        """What the unchanged model makes of a document: its hidden states after the given layers. It stops at the deepest of them."""
        worn, self.adapter = self.adapter, None
        ids = torch.tensor([self.tok(document, add_special_tokens=False)["input_ids"]], device=self.device)
        states = {}

        def keep(number, module, inputs, output):
            states[number] = (output[0] if isinstance(output, tuple) else output)[0].float()
            if number == max(taps):
                raise ReadEnough

        hooks = [self.model.model.layers[number - 1].register_forward_hook(partial(keep, number)) for number in set(taps)]
        try:
            self.model.model(input_ids=ids, use_cache=False)
        except ReadEnough:
            pass
        finally:
            self.adapter = worn
            for hook in hooks:
                hook.remove()
        return [states[number] for number in taps]

    def think(self, head: Head, document: str, only_rules: bool = False) -> tuple[torch.Tensor | None, torch.Tensor]:
        """The head's finished slots for a document: the LoRA's and the rules'."""
        states = self.read(document, head.tap_layers)
        with self.half():
            return head.think(states, only_rules)

    def half(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def write(self, head: Head, document: str) -> dict:
        """The LoRA the head writes for a document."""
        return self.lora(head, self.think(head, document)[0])

    def lora(self, head: Head, slots: torch.Tensor) -> dict:
        with self.half():
            adapter = head.lora(slots)
        return {place: (a.float(), b.float()) for place, (a, b) in adapter.items()}

    def chat(self, prompt: str, thinking: bool = False) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int = 128, batch_size: int = 32, thinking: bool = False, temperature: float = 0.0) -> list[str]:
        """Replies to prompts, wearing the current LoRA."""
        replies = []
        ends = [self.tok.convert_tokens_to_ids("<|im_end|>"), self.pad]
        for start in range(0, len(prompts), batch_size):
            rows = [self.tok(self.chat(p, thinking), add_special_tokens=False)["input_ids"] for p in prompts[start:start + batch_size]]
            longest = max(len(row) for row in rows)
            ids = torch.tensor([[self.pad] * (longest - len(row)) + row for row in rows], device=self.device)
            mask = torch.tensor([[0] * (longest - len(row)) + [1] * len(row) for row in rows], device=self.device)
            sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95, "top_k": 20} if temperature else {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
            out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, eos_token_id=ends, pad_token_id=self.pad, **sampling)
            replies += self.tok.batch_decode(out[:, longest:], skip_special_tokens=True)
        return replies


def save_lora(adapter: dict, folder: Path, base: str) -> None:
    """Write a LoRA as a normal peft folder, which peft and vLLM load."""
    from peft import LoraConfig
    from safetensors.torch import save_file

    from .models import split_model

    folder.mkdir(parents=True, exist_ok=True)
    rank = next(iter(adapter.values()))[0].shape[0]
    names = sorted({name for _, name in adapter})
    repo, revision = split_model(base)
    LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=names, task_type="CAUSAL_LM", base_model_name_or_path=repo,
               revision=revision, inference_mode=True).save_pretrained(folder)
    tensors = {}
    for (layer, name), (a, b) in adapter.items():
        part = "mlp" if name in ("gate_proj", "up_proj", "down_proj") else "self_attn"
        stem = f"base_model.model.model.layers.{layer}.{part}.{name}"
        tensors[f"{stem}.lora_A.weight"] = a.detach().cpu().contiguous().clone()
        tensors[f"{stem}.lora_B.weight"] = b.detach().cpu().T.contiguous().clone()
    save_file(tensors, folder / "adapter_model.safetensors")


def load_head(checkpoint: Path, device: str) -> tuple[Head, dict]:
    """A trained head and the run's settings, from a checkpoint folder."""
    settings = json.loads((checkpoint / "state.json").read_text(encoding="utf-8"))
    head = Head(**settings["head"])
    head.load_state_dict(torch.load(checkpoint / "head.pt", map_location="cpu", weights_only=True))
    return head.to(device).eval(), settings
