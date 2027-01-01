"""A network that reads a document about a language and writes a LoRA for it.

The frozen model reads the document. The head looks at what the model made of it at a few depths, and fills in one vector for every
(layer, matrix, rank) slot of the LoRA. It starts by writing an empty LoRA, so step 0 is exactly the model you started from.

One network writes every layer's part: each slot starts from the sum of a layer, a matrix and a rank embedding, and a small set of
per-layer gains adapts the result to that layer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MATRICES = ("q_proj", "v_proj", "down_proj")  # attention for using a word in place, down_proj for storing what it means
SHARPNESS = 20.0
REACH = 16.0  # how far one training step moves the LoRA: at the default learning rate, a few times an ordinary LoRA step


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
                 heads: int = 8, taps: int = 4):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "shapes": {k: list(v) for k, v in shapes.items()}, "rank": rank, "width": width,
                       "depth": depth, "heads": heads, "taps": taps}
        self.names, self.layers, self.rank = list(shapes), layers, rank
        self.tap_layers = [round((i + 1) * layers / taps) for i in range(taps)]  # hidden states after these layers
        self.taps = nn.ModuleList(nn.Linear(hidden, width) for _ in range(taps))
        self.document_norm = nn.LayerNorm(width)
        self.layer_slots = nn.Parameter(torch.randn(layers, 1, 1, width) * 0.5)
        self.matrix_slots = nn.Parameter(torch.randn(1, len(shapes), 1, width) * 0.5)
        self.rank_slots = nn.Parameter(torch.randn(1, 1, rank, width) * 0.5)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.write_a = nn.ModuleDict({name: nn.Linear(width, size[0], bias=False) for name, size in shapes.items()})
        self.write_b = nn.ModuleDict({name: nn.Linear(width, size[1], bias=False) for name, size in shapes.items()})
        self.gain_a = nn.ParameterDict({name: nn.Parameter(torch.ones(layers, 1, size[0])) for name, size in shapes.items()})
        self.gain_b = nn.ParameterDict({name: nn.Parameter(torch.ones(layers, 1, size[1])) for name, size in shapes.items()})
        for name in shapes:
            nn.init.normal_(self.write_a[name].weight)
            nn.init.zeros_(self.write_b[name].weight)  # an empty LoRA to begin with
        # Every number in a LoRA is a sum over `width` weights that Adam moves together, so without these factors one step would change
        # the LoRA hundreds of times more than a step of ordinary LoRA training, and wreck the model within three.
        self.scale_a = {name: (width * size[0]) ** -0.5 for name, size in shapes.items()}
        self.scale_b = REACH / width

    def forward(self, states: list[torch.Tensor]) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        """`states` holds the document's hidden states [tokens, hidden] at each tap. Returns (A, B) per (layer, matrix), of shape
        [rank, inputs] and [rank, outputs]; the LoRA adds (x @ A.T) @ B."""
        document = self.document_norm(sum(tap(even_out(state)) for tap, state in zip(self.taps, states)))
        slots = (self.layer_slots + self.matrix_slots + self.rank_slots).flatten(0, 2)
        for block in self.blocks:
            slots = block(slots, document)
        slots = self.norm(slots).view(self.layers, len(self.names), self.rank, -1)
        out = {}
        for i, name in enumerate(self.names):
            a = self.write_a[name](slots[:, i]) * self.gain_a[name] * self.scale_a[name]
            b = self.write_b[name](slots[:, i]) * self.gain_b[name] * self.scale_b
            for layer in range(self.layers):
                out[(layer, name)] = (a[layer], b[layer])
        return out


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
        """What the unchanged model makes of a document: its hidden states after the given layers."""
        worn, self.adapter = self.adapter, None
        ids = torch.tensor([self.tok(document, add_special_tokens=False)["input_ids"]], device=self.device)
        states = self.model.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        self.adapter = worn
        return [states[i][0].float() for i in taps]

    def write(self, head: Head, document: str) -> dict:
        """The LoRA the head writes for a document."""
        states = self.read(document, head.tap_layers)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            adapter = head(states)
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
