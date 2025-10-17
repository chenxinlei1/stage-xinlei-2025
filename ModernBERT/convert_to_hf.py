# python convert_to_hf.py \
#   --input-checkpoint "/Users/xinleichen/Downloads/stage-xinlei-2025/ModernBERT/xinlei_1n_4g_tok_basique/ckpt/latest-rank0.pt" \
#   --output-dir "/Users/xinleichen/Downloads/stage-xinlei-2025/ModernBERT" \
#   --output-name "modernbert_hf" \
#   --safetensors \
#   --no-pytorch-bin

import json
import re
from enum import Enum
from pathlib import Path
from typing import Annotated

import torch
import typer
from composer.models import write_huggingface_pretrained_from_composer_checkpoint
from typer import Option
from safetensors.torch import save_file as safetensors_save_file

app = typer.Typer(context_settings={"help_option_names": ["-h", "--help"]}, pretty_exceptions_show_locals=False)


class TorchDtype(str, Enum):
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"


def update_config(
    source_config: dict,
    bos_token_id: int,
    eos_token_id: int,
    cls_token_id: int,
    pad_token_id: int,
    sep_token_id: int,
    max_length: int,
    torch_dtype: TorchDtype,
) -> dict:
    attn_dropout = source_config.get(
        "attention_probs_dropout_prob",
        source_config.get("attention_dropout_prob", source_config.get("attention_dropout", 0.0)),
    )
    embed_dropout = source_config.get("embed_dropout_prob", source_config.get("embedding_dropout_prob", 0.0))
    local_theta = source_config.get("local_attn_rotary_emb_base")
    if not local_theta or local_theta == -1:
        local_theta = source_config.get("rotary_emb_base", 10000.0)

    target_config = {
        "model_type": "modernbert",
        "architectures": ["ModernBertForMaskedLM"],

        "attention_bias": source_config.get("attn_out_bias", False),
        "attention_dropout": attn_dropout,
        "bos_token_id": bos_token_id,
        "classifier_activation": source_config.get("head_class_act", source_config.get("hidden_act", "gelu")),
        "classifier_bias": source_config.get("head_class_bias", True),
        "classifier_dropout": source_config.get("head_class_dropout", 0.0),
        "classifier_pooling": source_config.get("classifier_pooling", "mean"),
        "cls_token_id": cls_token_id,
        "decoder_bias": source_config.get("decoder_bias", True),
        "deterministic_flash_attn": source_config.get("deterministic_fa2", source_config.get("deterministic_flash_attn", False)),
        "embedding_dropout": embed_dropout,
        "eos_token_id": eos_token_id,
        "global_attn_every_n_layers": max(1, source_config.get("global_attn_every_n_layers", 1)),
        "global_rope_theta": source_config.get("rotary_emb_base", 10000.0),
        "gradient_checkpointing": source_config.get("gradient_checkpointing", False),
        "hidden_activation": source_config.get("hidden_act", "gelu"),
        "hidden_size": source_config["hidden_size"],
        "initializer_cutoff_factor": source_config.get("init_cutoff_factor", 0.0),
        "initializer_range": source_config.get("initializer_range", 0.02),
        "intermediate_size": source_config["intermediate_size"],
        "layer_norm_eps": source_config.get("norm_kwargs", {}).get("eps", 1e-5),
        "local_attention": source_config.get("sliding_window", 0),
        "local_rope_theta": local_theta,
        "max_position_embeddings": max_length, 
        "mlp_bias": source_config.get("mlp_in_bias", True),
        "mlp_dropout": source_config.get("mlp_dropout_prob", source_config.get("ffn_dropout", 0.0)),
        "norm_bias": source_config.get("norm_kwargs", {}).get("bias", False),
        "norm_eps": source_config.get("norm_kwargs", {}).get("eps", 1e-5),
        "num_attention_heads": source_config["num_attention_heads"],
        "num_hidden_layers": source_config["num_hidden_layers"],
        "pad_token_id": pad_token_id,
        "position_embedding_type": source_config.get("position_embedding_type", "rope"),
        "sep_token_id": sep_token_id,
        "tie_word_embeddings": source_config.get("tie_word_embeddings", True),
        "torch_dtype": torch_dtype.value,
        "transformers_version": "4.48.0",
        "vocab_size": source_config["vocab_size"],
    }
    return target_config


@app.command(help="Convert a ModernBERT Composer checkpoint to HuggingFace pretrained format.")
def main(
    output_name: Annotated[str, Option(help="Name of the output model", show_default=False)],
    output_dir: Annotated[Path, Option(help="Path to the output directory", show_default=False)],
    input_checkpoint: Annotated[Path, Option(help="Path to the ModernBERT Composer checkpoint file", show_default=False)],
    bos_token_id: Annotated[int, Option(help="ID of the BOS token. Defaults to the ModernBERT BOS token.")] = 0,
    eos_token_id: Annotated[int, Option(help="ID of the EOS token. Defaults to the ModernBERT EOS token.")] = 1,
    cls_token_id: Annotated[int, Option(help="ID of the CLS token. Defaults to the ModernBERT CLS token.")] = 2,
    sep_token_id: Annotated[int, Option(help="ID of the SEP token. Defaults to the ModernBERT SEP token.")] = 3,
    pad_token_id: Annotated[int, Option(help="ID of the PAD token. Defaults to the ModernBERT PAD token.")] = 4,
    mask_token_id: Annotated[int, Option(help="ID of the MASK token. Defaults to the ModernBERT MASK token.")] = 5,
    max_length: Annotated[int, Option(help="Maximum length of the input sequence. Defaults to the final ModernBERT sequence length.")] = 8192,
    torch_dtype: Annotated[TorchDtype, Option(help="Torch dtype to use for the model.")] = TorchDtype.float32,
    pytorch_bin: Annotated[bool, Option(help="Save weights as a pytorch_model.bin file.")] = True,
    safetensors: Annotated[bool, Option(help="Save weights as a model.safetensors file.")] = True,
    drop_tied_decoder_weights: Annotated[bool, Option(help="Don't save the wieght tied decoder weights.")] = True,
):  # fmt: skip
    """
    Convert a ModernBERT Composer checkpoint to HuggingFace pretrained format.
    """
    target_path = f"{output_dir}/{output_name}"

    import datetime, torch, numpy as np
    from numpy.core.multiarray import _reconstruct
    from torch.serialization import safe_globals

    allow = [
        datetime.timedelta,
        torch.torch_version.TorchVersion,
        _reconstruct,
        np.ndarray,
        np.dtype,
        np.ufunc,

        np.dtypes.BoolDType,
        np.dtypes.Int8DType, np.dtypes.Int16DType, np.dtypes.Int32DType, np.dtypes.Int64DType,
        np.dtypes.UInt8DType, np.dtypes.UInt16DType, np.dtypes.UInt32DType, np.dtypes.UInt64DType,
        np.dtypes.Float32DType, np.dtypes.Float64DType,
    ]

    with safe_globals(allow):
        write_huggingface_pretrained_from_composer_checkpoint(input_checkpoint, target_path)
    
    state_dict_path = f"{target_path}/pytorch_model.bin"
    state_dict = torch.load(state_dict_path, map_location=torch.device("cpu"))

    var_map = (
        (re.compile(r"^bert\."), r"model."),
        (re.compile(r"encoder\.layer\.(\d+)\."), r"layers.\1."),
        (re.compile(r"encoder\.layers\.(\d+)\."), r"layers.\1."),
        # Attention：self.Wqkv -> attn.Wqkv；output.dense -> attn.Wo
        (re.compile(r"layers\.(\d+)\.attention\.self\.Wqkv\.(weight|bias)"), r"layers.\1.attn.Wqkv.\2"),
        (re.compile(r"layers\.(\d+)\.attention\.output\.dense\.(weight|bias)"), r"layers.\1.attn.Wo.\2"),
        # LayerNorm -> attn_norm
        (re.compile(r"layers\.(\d+)\.attention\.output\.LayerNorm\.weight"), r"layers.\1.attn_norm.weight"),
        (re.compile(r"layers\.(\d+)\.attention\.output\.LayerNorm\.bias"), r"layers.\1.attn_norm.bias"),
        # MLP：gated_layers -> Wi；wo -> Wo；layernorm -> mlp_norm
        (re.compile(r"layers\.(\d+)\.mlp\.gated_layers\.weight"), r"layers.\1.mlp.Wi.weight"),
        (re.compile(r"layers\.(\d+)\.mlp\.wo\.(weight|bias)"), r"layers.\1.mlp.Wo.\2"),
        (re.compile(r"layers\.(\d+)\.mlp\.layernorm\.(weight|bias)"), r"layers.\1.mlp_norm.\2"),
        # word_embeddings -> tok_embeddings
        (re.compile(r"model\.embeddings\.word_embeddings\.weight"), r"model.embeddings.tok_embeddings.weight"),
        # LayerNorm -> norm
        (re.compile(r"model\.embeddings\.LayerNorm\.(weight|bias)"), r"model.embeddings.norm.\1"),
    )
    for pattern, replacement in var_map:
        state_dict = {re.sub(pattern, replacement, name): tensor for name, tensor in state_dict.items()}

    config_json_path = f"{target_path}/config.json"
    with open(config_json_path, "r") as f:
        config_dict = json.load(f)
        config_dict = update_config(
            config_dict, bos_token_id, eos_token_id, cls_token_id, pad_token_id, sep_token_id, max_length, torch_dtype
        )

    config_dict["model_type"] = "modernbert"
    config_dict["architectures"] = ["ModernBertForMaskedLM"]

    with open(config_json_path, "w") as f:
        json.dump(config_dict, f, indent=2)

    if config_dict.get("tie_word_embeddings", False) and drop_tied_decoder_weights:
        if "decoder.weight" in state_dict:
            del state_dict["decoder.weight"]

    if pytorch_bin:
        torch.save(state_dict, state_dict_path)

    if safetensors:
        safetensors_path = f"{target_path}/model.safetensors"
        safetensors_save_file(state_dict, safetensors_path)

    tokenizer_config_path = f"{target_path}/tokenizer_config.json"
    with open(tokenizer_config_path, "r") as f:
        tk_cfg = json.load(f)
    tk_cfg["model_max_length"] = max_length
    tk_cfg["model_input_names"] = ["input_ids", "attention_mask"]
    tk_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    tk_cfg.get("added_tokens_decoder", {}).get(str(mask_token_id), {}).update({"lstrip": True})
    if "extra_special_tokens" in tk_cfg:
        del tk_cfg["extra_special_tokens"]
    with open(tokenizer_config_path, "w") as f:
        json.dump(tk_cfg, f, indent=2)

    special_tokens_path = f"{target_path}/special_tokens_map.json"
    with open(special_tokens_path, "r") as f:
        sp_cfg = json.load(f)
    if isinstance(sp_cfg.get("mask_token"), dict):
        sp_cfg["mask_token"]["lstrip"] = True
    with open(special_tokens_path, "w") as f:
        json.dump(sp_cfg, f, indent=2)

    spot_keys = [
        "model.layers.0.attn.Wqkv.weight",
        "model.layers.0.attn.Wo.weight",
        "model.layers.0.mlp.Wi.weight",
        "model.layers.0.mlp.Wo.weight",
    ]
    miss = [k for k in spot_keys if k not in state_dict]
    if miss:
        print("[WARN] Missing expected keys after rename:", miss)
    else:
        print("[OK] Key rename looks good.")


if __name__ == "__main__":
    app()
