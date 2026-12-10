from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import torch

from brie_rag.policy.model import PrecomputedTransitionPolicyNetwork
from brie_rag.training.sft import (
    TransitionPolicyDataset,
    collate_transition_batch,
    train_epoch,
)
from brie_rag.training.transition_data import load_transition_examples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the BriE pair-action policy with SFT")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--embedding-bank", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--action-doc-scale", type=float, default=0.3)
    parser.add_argument("--action-doc-text-char-limit", type=int, default=800)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--device")
    parser.add_argument("--embedding-bank-device")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=13)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    examples = load_transition_examples(args.train_data, limit=args.limit)
    if not examples:
        raise ValueError("Transition dataset contains no training examples")

    dataset = TransitionPolicyDataset(
        examples,
        action_doc_text_char_limit=args.action_doc_text_char_limit,
    )
    generator = torch.Generator().manual_seed(args.seed)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_transition_batch,
        generator=generator,
    )
    model = PrecomputedTransitionPolicyNetwork(
        embedding_path=args.embedding_bank,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        action_doc_scale=args.action_doc_scale,
        device=device,
        embedding_bank_device=args.embedding_bank_device,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history = []
    for epoch in range(1, args.epochs + 1):
        metrics = train_epoch(
            model=model,
            batches=dataloader,
            optimizer=optimizer,
            bce_weight=args.bce_weight,
            max_grad_norm=args.max_grad_norm,
        )
        history.append({"epoch": epoch, **metrics})

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    embedding_path = Path(args.embedding_bank).resolve()
    relative_embedding_path = os.path.relpath(embedding_path, output.resolve().parent)
    checkpoint = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "config": {
            "embedding_path": relative_embedding_path,
            "embedding_dim": model.embedding_dim,
            "hidden_dim": args.hidden_dim,
            "num_heads": args.num_heads,
            "action_doc_scale": args.action_doc_scale,
            "action_doc_text_char_limit": args.action_doc_text_char_limit,
        },
        "training_metadata": {
            "objective": "multi_positive_softmax_plus_balanced_bce",
            "bce_weight": args.bce_weight,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "examples": len(examples),
            "history": history,
        },
    }
    torch.save(checkpoint, output)
    print(json.dumps({"output": str(output), "history": history}, indent=2))


if __name__ == "__main__":
    main()
