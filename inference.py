"""Run English -> Hinglish inference with the trained custom Transformer.

Place this file in the project root, next to model.py, dataset.py, config.py,
tokenizer_en.json, tokenizer_hi_en.json, and the weights/ directory.

Usage:
    python inference.py
    python inference.py --text "How are you doing today?"
    python inference.py --checkpoint 47 --text "Where are you going?"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from config import get_config
from dataset import causal_mask
from model import build_transformer


PROJECT_ROOT = Path(__file__).resolve().parent


def load_model(checkpoint_epoch: str, device: torch.device):
    """Load the exact model architecture and checkpoint used by train.py."""
    config = get_config()

    src_tokenizer_path = PROJECT_ROOT / config["tokenizer_file"].format(config["lang_src"])
    tgt_tokenizer_path = PROJECT_ROOT / config["tokenizer_file"].format(config["lang_tgt"])
    checkpoint_path = (
        PROJECT_ROOT
        / config["model_folder"]
        / f"{config['model_basename']}{checkpoint_epoch}.pt"
    )

    required_paths = [src_tokenizer_path, tgt_tokenizer_path, checkpoint_path]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required inference file(s) not found:\n  - " + "\n  - ".join(missing)
        )

    tokenizer_src = Tokenizer.from_file(str(src_tokenizer_path))
    tokenizer_tgt = Tokenizer.from_file(str(tgt_tokenizer_path))

    # These arguments match build_transformer() and the values in config.py.
    model = build_transformer(
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        config["seq_len"],
        config["seq_len"],
        d_model=config["d_model"],
        N=config["N"],
        h=config["h"],
        dropout=config["dropout"],
        d_ff=config["d_ff"],
    ).to(device)

    # train.py saves a checkpoint dictionary containing model_state_dict.
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        # Compatibility with PyTorch versions that do not accept weights_only.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(
            f"{checkpoint_path} does not have the checkpoint format written by train.py."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded checkpoint: {checkpoint_path}")
    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Using device: {device}")

    return model, tokenizer_src, tokenizer_tgt, config


@torch.inference_mode()
def translate(
    text: str,
    model,
    tokenizer_src: Tokenizer,
    tokenizer_tgt: Tokenizer,
    config: dict,
    device: torch.device,
) -> str:
    """Greedy autoregressive decoding, following train.py's validation logic."""
    if not text or not text.strip():
        return ""

    seq_len = config["seq_len"]

    # Match BilingualDataset.__init__: it takes SOS/EOS/PAD IDs from the
    # TARGET tokenizer and uses those IDs for both source and target sequences.
    sos_id = tokenizer_tgt.token_to_id("[SOS]")
    eos_id = tokenizer_tgt.token_to_id("[EOS]")
    pad_id = tokenizer_tgt.token_to_id("[PAD]")

    if sos_id is None or eos_id is None or pad_id is None:
        raise RuntimeError("The target tokenizer is missing [SOS], [EOS], or [PAD].")

    source_ids = tokenizer_src.encode(text.strip()).ids
    if len(source_ids) + 2 > seq_len:
        raise ValueError(
            f"Input is too long: {len(source_ids) + 2} tokens including [SOS]/[EOS], "
            f"but config.py sets seq_len={seq_len}. Shorten the English sentence."
        )

    # Encoder input layout is exactly the one in BilingualDataset.__getitem__:
    # [SOS] + source BPE IDs + [EOS] + padding.
    encoder_ids = [sos_id] + source_ids + [eos_id]
    encoder_ids += [pad_id] * (seq_len - len(encoder_ids))
    encoder_input = torch.tensor([encoder_ids], dtype=torch.long, device=device)
    encoder_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(2)

    encoder_output = model.encode(encoder_input, encoder_mask)

    # Decoder starts with [SOS], then predicts one token at a time.
    decoder_input = torch.tensor([[sos_id]], dtype=torch.long, device=device)

    while decoder_input.size(1) < seq_len:
        decoder_mask = causal_mask(decoder_input.size(1)).to(device)
        decoder_output = model.decode(
            encoder_output,
            encoder_mask,
            decoder_input,
            decoder_mask,
        )
        log_probs = model.project(decoder_output[:, -1, :])
        next_token = log_probs.argmax(dim=-1).item()

        next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        decoder_input = torch.cat([decoder_input, next_token_tensor], dim=1)

        if next_token == eos_id:
            break

    output_ids = decoder_input[0].tolist()
    # Remove the initial [SOS] and stop at [EOS]; also discard any padding.
    cleaned_ids = []
    for token_id in output_ids[1:]:
        if token_id == eos_id:
            break
        if token_id != pad_id:
            cleaned_ids.append(token_id)

    return tokenizer_tgt.decode(cleaned_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate English text into Hinglish using your trained Transformer."
    )
    parser.add_argument(
        "--checkpoint",
        default="47",
        help="Checkpoint suffix; default loads weights/tmodel_47.pt.",
    )
    parser.add_argument(
        "--text",
        default=None,
        help="English sentence to translate. Omit to start interactive mode.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer_src, tokenizer_tgt, config = load_model(args.checkpoint, device)

    if args.text is not None:
        print("Hinglish:", translate(args.text, model, tokenizer_src, tokenizer_tgt, config, device))
        return

    print("English -> Hinglish translation is ready. Type 'quit' or 'exit' to stop.")
    while True:
        try:
            text = input("\nEnglish: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue

        try:
            result = translate(text, model, tokenizer_src, tokenizer_tgt, config, device)
            print("Hinglish:", result)
        except Exception as exc:
            print(f"Could not translate this input: {exc}")


if __name__ == "__main__":
    main()
