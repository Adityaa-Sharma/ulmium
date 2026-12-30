"""Reads what GGUF models need for images and sound, which llama.cpp keeps in a file of its own.

Its name usually starts with mmproj. Projector gives its tensors the names and shapes that they have
in MLX, so that the towers in vision.py can load them like those of any other model.
"""

import re
import struct
from pathlib import Path

import numpy as np

from . import gguf
from .errors import EngineError

TYPES = {gguf.F32, gguf.F16, gguf.BF16, gguf.Q8_0}
FAMILIES = {  # the architecture of the language model for each kind of projector
    "gemma3": ("gemma3",),
    "gemma4v": ("gemma4",),
    "gemma4a": ("gemma4",),
    "gemma4uv": ("gemma4",),
    "gemma4ua": ("gemma4",),
    "qwen3vl_merger": ("qwen35", "qwen35moe", "qwen4exp"),
    "pixtral": ("llama",),
}
PIECE = 640  # samples that Gemma 4 12B hears as one token
EPS = 1e-6  # older files of Gemma 4 have a wrong one


def patches_last(a):
    """Puts the colors of a pixel next to each other, as in MLX."""
    return a.transpose(0, 2, 3, 1)


def flat(a):
    return patches_last(a).reshape(len(a), -1)


def scalar(a):
    return a.reshape(())


class Projector(gguf.File):
    """The part of a model in GGUF format that sees or hears. It can stand in for a Checkpoint."""

    def __init__(self, path: str | Path, model: gguf.File):
        path = Path(path)
        self.settings, self.tensors, self.paths = {}, {}, [path]
        try:
            self._read(0, path)
        except (struct.error, ValueError, OverflowError, IndexError, MemoryError) as error:
            raise EngineError(f"{path} is damaged, or not all of it is there") from error
        except OSError as error:
            raise EngineError(f"cannot read {path}: {error}") from None
        self.path, self.model = path, model
        if self.settings.get("general.architecture") != "clip":
            raise EngineError(f"{path} has no part for images or sound, but a model of its own")
        self.names = {}  # those of MLX, with the name in this file and how to change the tensor
        text = model.config()
        self.text = text["hidden_size"]
        self.config = {"text_config": text}
        found = [self._load(what) for what in ("vision", "audio")]
        if not any(found):
            raise EngineError(f"{path} has no part for images or sound")
        self.config |= self._tokens()

    # What the file has

    def _get(self, name: str, default=None):
        return self.settings.get("clip." + name, default)

    def _need(self, name: str):
        value = self._get(name)
        if value is None:
            raise EngineError(f"{self.path} has no clip.{name}")
        return value

    def _load(self, what: str) -> bool:
        if not self.settings.get(f"clip.has_{what}_encoder"):
            return False
        kind = self.settings.get(f"clip.{what}.projector_type") or self._get("projector_type")
        if kind not in FAMILIES:
            raise EngineError(f"{self.path} has a projector of type {kind!r}, which is unsupported")
        if self.model.kind not in FAMILIES[kind]:
            raise EngineError(
                f"{self.path} belongs to another model: it is for {FAMILIES[kind][0]}, and "
                f"{self.model.path} is {self.model.kind}"
            )
        size = self._get(f"{what}.projection_dim", self.text)
        if size != self.text:
            raise EngineError(
                f"{self.path} belongs to another model: it makes vectors with {size} numbers, and "
                f"{self.model.path} has {self.text}"
            )
        getattr(self, "_" + kind)()
        return True

    def _size(self, name: str) -> int:
        value = self._need(name)
        if not isinstance(value, int) or not 0 < value < 1 << 20:
            raise EngineError(f"{self.path} has {value} for clip.{name}")
        return value

    def _sizes(self, what: str) -> tuple[int, int, int, int]:
        names = "embedding_length", "attention.head_count", "feed_forward_length", "block_count"
        dim, heads, mlp, layers = (self._size(f"{what}.{name}") for name in names)
        if dim % heads:
            raise EngineError(f"{self.path} has {heads} heads for {dim} numbers")
        return dim, heads, mlp, layers

    def _add(self, name: str, theirs: str, shape: tuple, change=None):
        """Says where a tensor is, and which shape it must have there."""
        if theirs not in self.tensors:
            raise EngineError(f"{self.path} has no {theirs}")
        t = self.tensors[theirs]
        if t.type not in TYPES:
            raise EngineError(
                f"{theirs} in {self.path} is quantized in a way that is not supported for images "
                "and sound. Files with BF16, F16, F32 and Q8_0 work"
            )
        if t.shape[::-1] != shape or 0 in shape:
            raise EngineError(f"{theirs} in {self.path} has the shape {t.shape[::-1]}, not {shape}")
        self.names[name] = theirs, change

    def _add_matrix(self, name, theirs, outputs, inputs, bias=False, change=None):
        self._add(name + ".weight", theirs + ".weight", (outputs, inputs), change)
        if bias:
            self._add(name + ".bias", theirs + ".bias", (outputs,))

    def _add_norm(self, name, theirs, size, bias=False):
        for x in ("weight", "bias")[: 1 + bias]:
            self._add(f"{name}.{x}", f"{theirs}.{x}", (size,))

    def _add_ranges(self, name, theirs):
        for x in ("input_min", "input_max", "output_min", "output_max"):
            self._add(f"{name}.{x}", f"{theirs}.{x}", (1,), scalar)

    # The kinds of projectors

    def _gemma3(self):
        dim, heads, mlp, layers = self._sizes("vision")
        image, patch = self._size("vision.image_size"), self._size("vision.patch_size")
        side, scale = image // patch, self._get("vision.projector.scale_factor", 4)
        if not isinstance(scale, int) or scale < 1 or not side or side % scale:
            raise EngineError(f"{self.path} makes {side} patches a side smaller by {scale}")
        p = "vision_tower.vision_model."
        self._add(
            p + "embeddings.patch_embedding.weight", "v.patch_embd.weight",
            (dim, 3, patch, patch), patches_last,
        )  # fmt: skip
        self._add(p + "embeddings.patch_embedding.bias", "v.patch_embd.bias", (dim,))
        self._add(
            p + "embeddings.position_embedding.weight", "v.position_embd.weight", (side**2, dim)
        )
        self._add_norm(p + "post_layernorm", "v.post_ln", dim, True)
        up = self.tensors.get("v.blk.0.ffn_up.weight")
        # Older files have these two the other way around.
        swapped = mlp != dim and up is not None and up.shape[::-1] == (dim, mlp)
        first, second = ("ffn_down", "ffn_up") if swapped else ("ffn_up", "ffn_down")
        for i in range(layers):
            ours, own = f"{p}encoder.layers.{i}.", f"v.blk.{i}."
            for x, y in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("out_proj", "out")):
                self._add_matrix(f"{ours}self_attn.{x}", f"{own}attn_{y}", dim, dim, True)
            self._add_matrix(ours + "mlp.fc1", own + first, mlp, dim, True)
            self._add_matrix(ours + "mlp.fc2", own + second, dim, mlp, True)
            for x in "12":
                self._add_norm(f"{ours}layer_norm{x}", f"{own}ln{x}", dim, True)
        p = "multi_modal_projector."
        self._add(p + "mm_soft_emb_norm.weight", "mm.soft_emb_norm.weight", (dim,), lambda a: a - 1)
        self._add(p + "mm_input_projection_weight", "mm.input_projection.weight", (dim, self.text))
        self.config |= {
            "model_type": "gemma3",
            "mm_tokens_per_image": (side // scale) ** 2,
            "vision_config": {
                "model_type": "siglip_vision_model", "hidden_size": dim, "intermediate_size": mlp,
                "num_attention_heads": heads, "num_hidden_layers": layers, "image_size": image,
                "patch_size": patch, "layer_norm_eps": EPS,
            },
        }  # fmt: skip

    def _gemma4v(self):
        dim, heads, mlp, layers = self._sizes("vision")
        patch, head = self._size("vision.patch_size"), dim // heads
        clips = "v.blk.0.attn_q.input_max" in self.tensors
        standard = "v.std_bias" in self.tensors
        p = "vision_tower.patch_embedder."
        self._add(p + "input_proj.weight", "v.patch_embd.weight", (dim, 3, patch, patch), flat)
        table = self.tensors.get("v.position_embd.weight")
        places = table.shape[1] if table and len(table.shape) == 3 else 0
        self._add(p + "position_embedding_table", "v.position_embd.weight", (2, places, dim))
        for x in ("std_bias", "std_scale") if standard else ():
            self._add("vision_tower." + x, "v." + x, (dim,))
        for i in range(layers):
            ours, own = f"vision_tower.encoder.layers.{i}.", f"v.blk.{i}."
            matrices = [(f"self_attn.{x}_proj", f"attn_{x}", dim, dim) for x in "qkv"]
            matrices += [
                ("self_attn.o_proj", "attn_out", dim, dim),
                ("mlp.gate_proj", "ffn_gate", mlp, dim),
                ("mlp.up_proj", "ffn_up", mlp, dim),
                ("mlp.down_proj", "ffn_down", dim, mlp),
            ]
            for x, y, outputs, inputs in matrices:
                self._add_matrix(ours + x, own + y, outputs, inputs)
                if clips:
                    self._add_ranges(ours + x, own + y)
            for x in "qk":
                self._add_norm(f"{ours}self_attn.{x}_norm", f"{own}attn_{x}_norm", head)
            for x, y in (
                ("input_layernorm", "ln1"),
                ("post_attention_layernorm", "attn_post_norm"),
                ("pre_feedforward_layernorm", "ln2"),
                ("post_feedforward_layernorm", "ffn_post_norm"),
            ):
                self._add_norm(ours + x, own + y, dim)
        self._add_matrix("embed_vision.embedding_projection", "mm.input_projection", self.text, dim)
        self.config |= {
            "model_type": "gemma4",
            "vision_config": {
                "model_type": "gemma4_vision", "hidden_size": dim, "intermediate_size": mlp,
                "num_attention_heads": heads, "num_hidden_layers": layers, "patch_size": patch,
                "pooling_kernel_size": self._get("vision.projector.scale_factor", 3),
                "default_output_length": 280, "rms_norm_eps": EPS, "standardize": standard,
                "use_clipped_linears": clips, "rope_parameters": {"rope_theta": 100.0},
            },
        }  # fmt: skip
        # In E2B and E4B, the tokens of an image do not see those after them.
        if self.text not in (1536, 2560):
            self.config["text_config"]["use_bidirectional_attention"] = "vision"

    def _gemma4a(self):
        dim, heads, _, layers = self._sizes("audio")
        wide, head = 4 * dim, dim // heads
        clips = "a.blk.0.attn_q.input_max" in self.tensors
        taps = self.tensors.get("a.blk.0.conv_dw.weight")
        taps = taps.shape[0] if taps else 0
        p, bands, channels = "audio_tower.subsample_conv_projection.", 128, []
        for i in (0, 1):
            t = self.tensors.get(f"a.conv1d.{i}.weight")
            channels.append(t.shape[-1] if t else 0)
            before = channels[0] if i else 1
            self._add(
                f"{p}layer{i}.conv.weight", f"a.conv1d.{i}.weight", (channels[i], before, 3, 3)
            )
            self._add_norm(f"{p}layer{i}.norm", f"a.conv1d.{i}.norm", channels[i])
        self._add_matrix(
            p + "input_proj_linear", "a.input_projection", dim, channels[1] * bands // 4
        )
        for i in range(layers):
            ours, own = f"audio_tower.layers.{i}.", f"a.blk.{i}."
            matrices = [(f"self_attn.{x}_proj", f"attn_{x}", dim, dim) for x in "qkv"]
            matrices += [
                ("self_attn.post", "attn_out", dim, dim),
                ("lconv1d.linear_start", "conv_pw1", 2 * dim, dim),
                ("lconv1d.linear_end", "conv_pw2", dim, dim),
                ("feed_forward1.ffw_layer_1", "ffn_up", wide, dim),
                ("feed_forward1.ffw_layer_2", "ffn_down", dim, wide),
                ("feed_forward2.ffw_layer_1", "ffn_up_1", wide, dim),
                ("feed_forward2.ffw_layer_2", "ffn_down_1", dim, wide),
            ]
            for x, y, outputs, inputs in matrices:
                self._add_matrix(ours + x, own + y, outputs, inputs)
                if clips:
                    self._add_ranges(ours + x, own + y)
            self._add_matrix(ours + "self_attn.relative_k_proj", own + "attn_k_rel", dim, dim)
            self._add_matrix(ours + "lconv1d.depthwise_conv1d", own + "conv_dw", dim, taps)
            for x, y in (
                ("feed_forward1.pre_layer_norm", "ffn_norm"),
                ("feed_forward1.post_layer_norm", "ffn_post_norm"),
                ("feed_forward2.pre_layer_norm", "ffn_norm_1"),
                ("feed_forward2.post_layer_norm", "ffn_post_norm_1"),
                ("norm_pre_attn", "attn_pre_norm"),
                ("norm_post_attn", "attn_post_norm"),
                ("norm_out", "ln2"),
                ("lconv1d.pre_layer_norm", "conv_norm"),  # these two are not mixed up
                ("lconv1d.conv_norm", "norm_conv"),
            ):
                self._add_norm(ours + x, own + y, dim)
            # The file has softplus() of these.
            self._add(
                ours + "self_attn.per_dim_scale", own + "per_dim_scale.weight", (head,),
                lambda a: (a + np.log(-np.expm1(-a.astype(np.float64)))).astype(np.float32),
            )  # fmt: skip
        out = self.tensors.get("a.pre_encode.out.weight")
        size = out.shape[1] if out and len(out.shape) == 2 else 0
        self._add_matrix("audio_tower.output_proj", "a.pre_encode.out", size, dim, True)
        self._add_matrix(
            "embed_audio.embedding_projection", "mm.a.input_projection", self.text, size
        )
        self.config.setdefault("model_type", "gemma4")
        self.config["audio_config"] = {
            "model_type": "gemma4_audio", "hidden_size": dim, "num_attention_heads": heads,
            "num_hidden_layers": layers, "rms_norm_eps": EPS, "attention_context_left": 13,
            "attention_chunk_size": 12, "conv_kernel_size": taps, "residual_weight": 0.5,
            "use_clipped_linears": clips, "subsampling_conv_channels": channels,
        }  # fmt: skip

    def _gemma4uv(self):
        dim = self._size("vision.embedding_length")
        patch = self._size("vision.patch_size") * self._get("vision.projector.scale_factor", 3)
        p, inputs = "vision_embedder.", 3 * patch * patch

        def pixels(a):  # the file has all of one color first
            return a.reshape(-1, 3, patch, patch).transpose(0, 2, 3, 1).reshape(a.shape)

        self._add_matrix(p + "patch_dense", "v.patch_embd", dim, inputs, True, pixels)
        for x in ("weight", "bias"):
            self._add(f"{p}patch_ln1.{x}", f"v.patch_norm.1.{x}", (inputs,), pixels)
        self._add_norm(p + "patch_ln2", "v.patch_norm.2", dim, True)
        self._add_norm(p + "pos_norm", "v.patch_norm.3", dim, True)
        table = self.tensors.get("v.position_embd.weight")
        places = table.shape[1] if table and len(table.shape) == 3 else 0
        self._add(
            p + "pos_embedding", "v.position_embd.weight", (2, places, dim),
            lambda a: a.swapaxes(0, 1),
        )  # fmt: skip
        self._add_matrix("embed_vision.embedding_projection", "mm.input_projection", self.text, dim)
        self.config |= {
            "model_type": "gemma4_unified",
            "vision_config": {
                "model_type": "gemma4_unified_vision", "model_patch_size": patch,
                "mm_embed_dim": dim, "num_soft_tokens": 280, "rms_norm_eps": EPS,
            },
        }  # fmt: skip
        self.config["text_config"]["use_bidirectional_attention"] = "vision"

    def _gemma4ua(self):
        self._add_matrix(
            "embed_audio.embedding_projection", "mm.a.input_projection", self.text, PIECE
        )
        self.config["model_type"] = "gemma4_unified"
        self.config["audio_config"] = {
            "model_type": "gemma4_unified_audio", "audio_samples_per_token": PIECE,
            "rms_norm_eps": EPS,
        }  # fmt: skip

    def _qwen3vl_merger(self):
        dim, heads, mlp, layers = self._sizes("vision")
        patch = self._size("vision.patch_size")
        side, merge = (
            self._size("vision.image_size") // patch,
            self._get("vision.spatial_merge_size"),
        )
        if merge != 2:
            raise EngineError(f"{self.path} merges {merge} patches a side, only 2 are supported")
        if any(self._get("vision.is_deepstack_layers") or ()):
            raise EngineError(f"{self.path} is for Qwen3-VL, which is not supported yet")
        sections = self.model.get("rope.dimension_sections")
        if sections and list(sections)[:3] != [11, 11, 10]:
            raise EngineError(f"{self.model.path} places images in a way that is not supported yet")
        rope = self.config["text_config"]["rope_parameters"]
        rope |= {"mrope_interleaved": True, "mrope_section": [11, 11, 10]}
        p = "vision_tower."
        shape = dim, 3, patch, patch
        # Of the two pictures that a patch can have, each has a tensor.
        self._add("second", "v.patch_embd.weight.1", shape)
        self._add(
            p + "patch_embed.proj.weight", "v.patch_embd.weight", shape,
            lambda a: np.stack([a, self.read("second")], 2),
        )  # fmt: skip
        self._add(p + "patch_embed.proj.bias", "v.patch_embd.bias", (dim,))
        self._add(p + "pos_embed.weight", "v.position_embd.weight", (side**2, dim))
        for i in range(layers):
            ours, own = f"{p}blocks.{i}.", f"v.blk.{i}."
            self._add_matrix(ours + "attn.qkv", own + "attn_qkv", 3 * dim, dim, True)
            self._add_matrix(ours + "attn.proj", own + "attn_out", dim, dim, True)
            self._add_matrix(ours + "mlp.linear_fc1", own + "ffn_up", mlp, dim, True)
            self._add_matrix(ours + "mlp.linear_fc2", own + "ffn_down", dim, mlp, True)
            for x in "12":
                self._add_norm(f"{ours}norm{x}", f"{own}ln{x}", dim, True)
        self._add_norm(p + "merger.norm", "v.post_ln", dim, True)
        self._add_matrix(p + "merger.linear_fc1", "mm.0", 4 * dim, 4 * dim, True)
        self._add_matrix(p + "merger.linear_fc2", "mm.2", self.text, 4 * dim, True)
        self.config |= {
            "model_type": "qwen3_5",
            "vision_config": {
                "model_type": "qwen3_5", "hidden_size": dim, "intermediate_size": mlp,
                "num_heads": heads, "depth": layers, "patch_size": patch, "spatial_merge_size": 2,
                "num_position_embeddings": side**2,
            },
        }  # fmt: skip

    def _pixtral(self):
        dim, heads, mlp, layers = self._sizes("vision")
        patch, merge = self._size("vision.patch_size"), self._get("vision.spatial_merge_size", 1)
        if (
            merge != 2
            or "mm.patch_merger.weight" not in self.tensors
            or "mm.1.bias" in self.tensors
        ):
            raise EngineError(f"{self.path} is for an older Pixtral, which is not supported")

        def unpermute(a):  # llama.cpp turns numbers next to each other
            a = a.reshape(heads, dim // heads // 2, 2, dim)
            return a.swapaxes(1, 2).reshape(dim, dim)

        p = "vision_tower.vision_model."
        self._add(
            p + "patch_conv.weight", "v.patch_embd.weight", (dim, 3, patch, patch), patches_last
        )
        self._add_norm(p + "ln_pre", "v.pre_ln", dim)
        for i in range(layers):
            ours, own = f"{p}transformer.layers.{i}.", f"v.blk.{i}."
            for x, y in zip("qkvo", ("q", "k", "v", "out"), strict=True):
                change = unpermute if x in "qk" else None
                self._add_matrix(
                    f"{ours}attention.{x}_proj", f"{own}attn_{y}", dim, dim, change=change
                )
            self._add_matrix(ours + "feed_forward.gate_proj", own + "ffn_gate", mlp, dim)
            self._add_matrix(ours + "feed_forward.up_proj", own + "ffn_up", mlp, dim)
            self._add_matrix(ours + "feed_forward.down_proj", own + "ffn_down", dim, mlp)
            self._add_norm(ours + "attention_norm", own + "ln1", dim)
            self._add_norm(ours + "ffn_norm", own + "ln2", dim)
        p = "multi_modal_projector."
        self._add_norm(p + "norm", "mm.input_norm", dim)
        self._add_matrix(p + "patch_merger.merging_layer", "mm.patch_merger", dim, 4 * dim)
        self._add_matrix(p + "linear_1", "mm.1", self.text, dim)
        self._add_matrix(p + "linear_2", "mm.2", self.text, self.text)
        self.config |= {
            "model_type": "mistral3",
            "spatial_merge_size": 2,
            "vision_config": {
                "model_type": "pixtral", "hidden_size": dim, "intermediate_size": mlp,
                "num_attention_heads": heads, "num_hidden_layers": layers, "patch_size": patch,
                "image_size": self._size("vision.image_size"),
                "rope_theta": self.settings.get("clip.rope.freq_base", 10000.0),
            },
        }  # fmt: skip

    def _tokens(self) -> dict:
        """The numbers of the tokens that stand for images and sounds, which only the file of the
        language model has."""
        names = {
            "gemma3": {
                "boi": "<start_of_image>", "image": "<image_soft_token>", "eoi": "<end_of_image>",
            },
            "mistral3": {"image": "[IMG]"},
            "qwen3_5": {"image": "<|image_pad|>"},
        }.get(self.config["model_type"], {
            "boi": "<|image>", "image": "<|image|>", "eoi": "<image|>",
            "boa": "<|audio>", "audio": "<|audio|>", "eoa": "<audio|>",
        })  # fmt: skip
        tokens = self.model.settings.get("tokenizer.ggml.tokens", [])
        if self.config["model_type"] == "gemma3" and tokens and names["image"] not in tokens:
            # Some files leave it out. Vectors take the place of its own, so any token will do.
            names["image"] = tokens[0]
        try:
            return {f"{name}_token_id": tokens.index(token) for name, token in names.items()}
        except ValueError:
            raise EngineError(f"{self.model.path} has no tokens for images or sound") from None

    # What the towers ask a Checkpoint for

    def __contains__(self, name: str) -> bool:
        return name in self.names

    def quantized(self, name: str) -> bool:
        return True  # so that matrices are read as floats

    def kind(self, name: str) -> str:
        return "BF16"  # what all of these models were published in

    def read(self, name: str) -> np.ndarray:
        """A tensor as 32-bit floats, as it is in MLX."""
        name = name.replace(".linear.", ".")
        if name not in self.names:
            raise EngineError(f"{self.path} has no {name}")
        theirs, change = self.names[name]
        t = self.tensors[theirs]
        if t.type == gguf.Q8_0:
            blocks = np.fromfile(
                self.path, [("scale", "<f2"), ("weights", "i1", 32)],
                int(np.prod(t.shape)) // 32, offset=t.offset,
            )  # fmt: skip
            a = blocks["weights"] * blocks["scale"].astype(np.float32)[:, None]
        else:
            a = self.vector(theirs)
        a = a.reshape(t.shape[::-1])
        return a if change is None else change(a)


def is_projector(name: str) -> bool:
    return name.endswith(".gguf") and "mmproj" in name.rsplit("/", 1)[-1].lower()


def choose(names: list[str], wanted: str = "") -> str | None:
    """Picks one of the files of a model, by a part of its name if one is given."""
    found = sorted(name for name in names if is_projector(name))
    if wanted:
        found = [name for name in found if wanted.lower() in name.rsplit("/", 1)[-1].lower()]
        # F16 is also a part of BF16.
        exact = [
            n
            for n in found
            if re.search(rf"(^|[-._/]){re.escape(wanted)}(\.gguf)?$", n, re.IGNORECASE)
        ]
        found = exact or found
    for kind in ("BF16", "F16", "Q8_0", "F32"):
        for name in found:
            if re.search(rf"(^|[-._/]){kind}\.gguf$", name, re.IGNORECASE):
                return name
    return found[0] if found else None


def find(wanted: str | None, model: Path) -> Path | None:
    """The file for images and sound: the one asked for, which is downloaded if needed, or one that
    is next to the model already."""
    if not wanted:
        folders = [model.parent]
        if model.parent.parent.parent.name == "snapshots":
            folders.append(model.parent.parent)  # in repositories, large models have a folder
        for folder in folders:
            name = choose([f.name for f in folder.glob("*.gguf")])
            if name:
                return folder / name
        return None
    path = Path(wanted).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        name = choose([f.name for f in path.glob("*.gguf")])
        if not name:
            raise EngineError(f"{path} has no mmproj file")
        return path / name
    if path.suffix == ".gguf" and ":" not in wanted:
        raise EngineError(f"there is no file {wanted}")
    from huggingface_hub import HfApi, constants, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    repository, _, part = wanted.partition(":")
    try:
        name = choose(HfApi().list_repo_files(repository), part)
    except (HfHubHTTPError, ValueError):
        raise
    except Exception:  # there are many ways to be offline. It may be here already
        cached = Path(constants.HF_HUB_CACHE, f"models--{repository.replace('/', '--')}")
        found = {f.name: f for f in cached.glob("snapshots/*/*.gguf")}
        name = choose(list(found), part)
        if name:
            return found[name]
        raise
    if not name:
        raise EngineError(f"{repository} has no mmproj file" + (f" like {part!r}" if part else ""))
    return Path(hf_hub_download(repository, name))


def open_projector(model: gguf.File, wanted: str | None) -> tuple[Projector | None, str | None]:
    """What a model sees and hears with, or None and the reason why it cannot."""
    if not wanted and not any(model.kind in kinds for kinds in FAMILIES.values()):
        return None, "this model cannot see images or hear sound"
    path = find(wanted, model.path)
    if not path:
        return None, (
            "for images and sound, a GGUF model needs another file, whose name usually starts with "
            "mmproj. Put it next to the model, or name it or its Hugging Face repository with "
            "--mmproj"
        )
    try:
        return Projector(path, model), None
    except EngineError as error:
        if wanted:
            raise
        return None, str(error)  # text works without it
