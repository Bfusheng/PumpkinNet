"""Train PumpkinNet on a user-supplied dataset using one CUDA GPU."""

import argparse
from pathlib import Path

from pumpkinnet.integration import register


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pointcept", type=Path, default=ROOT.parent / "Pointcept")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pumpkinnet.py")
    parser.add_argument("--initial-checkpoint", type=Path)
    args = parser.parse_args()
    checkout = args.pointcept.resolve()
    if not (checkout / "pointcept/engines/train.py").is_file():
        parser.error("--pointcept must point to a Pointcept source checkout")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    for split in ("train/labeled", "train/unlabeled", "val"):
        if not any(path.is_file() for path in (args.data_root / split).glob("*.ply")):
            parser.error(f"--data-root must contain PLY files under {split}")
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must be a new run directory")
    if args.initial_checkpoint is not None and not args.initial_checkpoint.is_file():
        parser.error("--initial-checkpoint must be a compatible model file")

    import torch

    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA GPU with the Pointcept operators installed")
    register(checkout)
    from pointcept.engines.defaults import default_setup
    from pointcept.engines.train import TRAINERS
    from pointcept.utils.config import Config
    from pumpkinnet.dataset import split_config
    from pumpkinnet.ply import CLASS_NAMES

    cfg = Config.fromfile(str(args.config))
    cfg.epoch = cfg.eval_epoch = args.epochs
    cfg.save_path = str(output)
    cfg.semi_supervised.initial_weight = (
        str(args.initial_checkpoint.resolve()) if args.initial_checkpoint is not None else None
    )
    data_root = args.data_root.resolve()
    cfg.data = dict(
        num_classes=3, ignore_index=-1, names=list(CLASS_NAMES),
        train=split_config(data_root, "train/labeled"),
        unlabeled=split_config(data_root, "train/unlabeled"),
        val=split_config(data_root, "val"),
    )
    (output / "model").mkdir(parents=True, exist_ok=False)
    cfg.dump(str(output / "config.py"))
    default_setup(cfg)
    TRAINERS.build(dict(type=cfg.train.type, cfg=cfg)).train()


if __name__ == "__main__":
    main()
