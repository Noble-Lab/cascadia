"""Create a random-weight Cascadia checkpoint for CI end-to-end testing.

The checkpoint uses the *production* architecture (d_model=512, n_layers=9)
so that ``cascadia sequence`` can load it without modification.  Weights are
randomly initialised with a fixed seed so the file is reproducible.

We write the Lightning checkpoint format directly with ``torch.save`` rather
than going through ``Trainer.save_checkpoint``, which requires the trainer to
have completed the internal fit-setup chain (unavailable without a training
run).  ``LightningModule.load_from_checkpoint`` only requires ``state_dict``
in the checkpoint dict when all hyperparameters are supplied as kwargs.

Usage (called by the CI workflow):
    python tests/create_dummy_ckpt.py <output_path>
"""
import sys
from pathlib import Path

import torch
import pytorch_lightning as pl


def create_dummy_ckpt(output_path: str | Path) -> Path:
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)

    from cascadia.depthcharge.tokenizers import PeptideTokenizer
    from cascadia.model import AugmentedSpec2Pep

    tokenizer = PeptideTokenizer.from_massivekb(
        reverse=False, replace_isoleucine_with_leucine=True
    )

    model = AugmentedSpec2Pep(
        d_model=512,
        n_layers=9,
        n_head=8,
        dim_feedforward=1024,
        dropout=0,
        rt_width=2,
        tokenizer=tokenizer,
        max_charge=10,
    )

    checkpoint = {
        "epoch": 0,
        "global_step": 0,
        "pytorch-lightning_version": pl.__version__,
        "state_dict": model.state_dict(),
        "hyper_parameters": {},
    }
    torch.save(checkpoint, str(output_path))

    size_mb = output_path.stat().st_size / 1e6
    print(f"Saved dummy checkpoint to {output_path} ({size_mb:.1f} MB)")
    return output_path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dummy.ckpt")
    create_dummy_ckpt(out)
