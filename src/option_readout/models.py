"""Loads a language model, removes layers from it, and makes it ready for training."""
import gc
import json
import math
import re
import shutil
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from huggingface_hub import file_exists, hf_hub_download, hf_hub_url, snapshot_download
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

from option_readout.prompts import LETTERS
from option_readout.settings import MODELS, RUNS_FOLDER, TRAINING_SETTINGS

SMALL_MODELS_FOLDER = RUNS_FOLDER / "cut_models"
NUMBER_TYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

# Kanana sets its attention head size itself. One check of the library does not expect that, so the check is removed.
LlamaConfig.__class_validators__ = [check for check in LlamaConfig.__class_validators__
                                    if check.__name__ != "validate_architecture"]


# ---------- Download ----------

def download_bytes(address, first_byte, number_of_bytes):
    """Downloads one piece of a large file. Tries five times, because a connection can break."""
    wanted_range = {"Range": f"bytes={first_byte}-{first_byte + number_of_bytes - 1}"}
    for _ in range(5):
        try:
            answer = requests.get(address, headers=wanted_range, timeout=300)
            if answer.status_code == 206 and len(answer.content) == number_of_bytes:
                return answer.content
        except requests.RequestException:
            pass
    raise RuntimeError(f"could not read {number_of_bytes} bytes of {address}")


def read_weight_file_header(address):
    """The beginning of a weight file says which weights it holds and where. Also returns where the weights begin."""
    header_length = int.from_bytes(download_bytes(address, 0, 8), "little")
    header = json.loads(download_bytes(address, 8, header_length))
    header.pop("__metadata__", None)
    return header, 8 + header_length


def is_needed(weight_name, number_of_layers):
    """True for the word table, the final normalization and the first layers of the language model."""
    layer = re.search(r"(?:language_model|^model)\.layers\.(\d+)\.", weight_name)
    if layer:
        return int(layer[1]) < number_of_layers
    return re.search(r"(?:language_model|^model)\.(embed_tokens|norm)\.", weight_name) is not None


def download_first_layers(name, number_of_layers):
    """Downloads only the first layers of a large model and saves them as a smaller model."""
    folder = SMALL_MODELS_FOLDER / f"{name.split('/')[1]}_first_{number_of_layers}"
    if (folder / "model.safetensors").exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for file in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if file_exists(name, file):
            shutil.copy(hf_hub_download(name, file), folder / file)

    config = json.loads(Path(hf_hub_download(name, "config.json")).read_text())
    text_config = config.get("text_config", config)
    text_config["num_hidden_layers"] = number_of_layers
    if "layer_types" in text_config:
        text_config["layer_types"] = text_config["layer_types"][:number_of_layers]
    (folder / "config.json").write_text(json.dumps(config))

    if file_exists(name, "model.safetensors.index.json"):
        index = json.loads(Path(hf_hub_download(name, "model.safetensors.index.json")).read_text())
        weight_files = sorted(set(index["weight_map"].values()))
    else:
        weight_files = ["model.safetensors"]

    weights = {}
    for file in weight_files:
        address = hf_hub_url(name, file)
        header, weights_start = read_weight_file_header(address)
        for weight_name, place in header.items():
            if is_needed(weight_name, number_of_layers):
                first_byte, last_byte = place["data_offsets"]
                content = bytearray(download_bytes(address, weights_start + first_byte, last_byte - first_byte))
                weight = torch.frombuffer(content, dtype=NUMBER_TYPES[place["dtype"]]).reshape(place["shape"])
                weights[weight_name] = weight.to(torch.bfloat16)
        print(f"read {file}", flush=True)
    # The file gets its final name only when it is complete.
    save_file(weights, folder / "unfinished", metadata={"format": "pt"})
    (folder / "unfinished").rename(folder / "model.safetensors")
    return folder


def find_model_folder(model_key):
    model_info = MODELS[model_key]
    if "download_only_first_layers" in model_info:
        return download_first_layers(model_info["name"], model_info["download_only_first_layers"])
    return Path(snapshot_download(model_info["name"], allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"]))


# ---------- Remove layers ----------

def keep_layers(model, layers_to_keep):
    """Removes all other layers. The word table and the final normalization stay."""
    config = model.config.get_text_config()
    model.model.layers = nn.ModuleList([model.model.layers[layer] for layer in layers_to_keep])
    config.num_hidden_layers = len(layers_to_keep)
    if getattr(config, "layer_types", None):
        config.layer_types = [config.layer_types[layer] for layer in layers_to_keep]


def load_model(model_key, layers_to_keep, device):
    """Loads a model with only the chosen layers.

    `layers_to_keep` is a number (14 means the first 14 layers), a list of layer numbers, or None for all layers.
    Also returns the tokenizer and the stored patterns of the letters A, B, C and D from the output layer.
    """
    folder = find_model_folder(model_key)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).eval()
    if isinstance(layers_to_keep, int):
        layers_to_keep = range(layers_to_keep)
    if layers_to_keep is not None:
        keep_layers(model, layers_to_keep)
    gc.collect()

    letter_tokens = [tokenizer.encode(f" {letter}", add_special_tokens=False) for letter in LETTERS]
    assert all(len(tokens) == 1 for tokens in letter_tokens), "every letter must be one token"
    # In all models of this study the output layer is the same table as the input word table.
    word_table = model.get_input_embeddings().weight
    letter_patterns = word_table[[tokens[0] for tokens in letter_tokens]].detach().float()
    return model.to(device), tokenizer, letter_patterns.to(device)


def hidden_size(model):
    return model.config.get_text_config().hidden_size


# ---------- LoRA: train small added matrices and leave the original weights unchanged ----------

LAYERS_WITH_LORA = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|out_proj|gate_proj|up_proj|down_proj)$")


class LoRALayer(nn.Module):
    """output = original layer(input) + scale * B(A(input)). Only the small matrices A and B are trained."""

    def __init__(self, original_layer, rank, alpha):
        super().__init__()
        device = original_layer.weight.device
        self.base = original_layer
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, original_layer.in_features, device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(original_layer.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        added = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + self.scale * added


def add_lora(model):
    """Puts LoRA on the attention and feed-forward layers. Returns the weights that will be trained."""
    model.requires_grad_(False)
    names = [name for name, layer in model.named_modules()
             if isinstance(layer, nn.Linear) and LAYERS_WITH_LORA.search(name)]
    for name in names:
        parent_name, layer_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        lora_layer = LoRALayer(getattr(parent, layer_name), TRAINING_SETTINGS["lora_rank"], TRAINING_SETTINGS["lora_alpha"])
        setattr(parent, layer_name, lora_layer)
    return trained_weights(model).values()


def trained_weights(model):
    return {name: weight for name, weight in model.named_parameters() if weight.requires_grad}


def let_attention_read_both_ways(model):
    """In Qwen3.5 the attention layers may also look at later tokens, so an option can be compared with later options."""
    model.config.get_text_config().is_causal = False


def save_memory_in_training(model):
    """Computes some numbers twice instead of storing them. The result stays the same."""
    model.gradient_checkpointing_enable({"use_reentrant": False})
