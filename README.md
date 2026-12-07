# PumpkinNet

**Fine-Grained Organ Segmentation of Pumpkin Seedlings via Semi-Supervised Point Cloud Learning with Geometric-Robust and Decoupled Embedding**

PumpkinNet uses XYZ coordinates to segment seedling point clouds into SoilPot, Stem and Leaf. RILGE combines local feature aggregation with rotation-invariant geometry descriptors. CDGR decouples stable organ features from nuisance features and combines channel gating with local growth-relation aggregation. The semi-supervised trainer uses labeled points and unlabeled point clouds with an EMA teacher.

## Repository contents

| Path | Contents |
| --- | --- |
| `pumpkinnet/` | RILGE, CDGR, the semi-supervised model and Pointcept adapters |
| `configs/pumpkinnet.py` | Single-GPU configuration for user-supplied data |
| `train.py` | Semi-supervised training entry point and optional supervised initializer |
| `data/examples/` | Two small annotated training samples for inspecting the PLY format |

## Sample data

`sample_0829.ply` and `sample_0831.ply` each contain 30,000 points from a different single-plant training scene. Each point retains its original manual class label. The export first keeps one point per occupied 0.2 mm voxel, then samples points and centers each cloud. Each binary little-endian PLY stores only `x`, `y`, `z` in millimetres and an unsigned 8-bit `label`.

| Label | Class |
| --- | --- |
| 0 | SoilPot (pot and soil background) |
| 1 | Stem |
| 2 | Leaf |

To inspect both samples with Python, install NumPy and plyfile in your environment and run:

```bash
python -m pip install numpy plyfile
python -m pumpkinnet.ply data/examples/sample_0829.ply data/examples/sample_0831.ply
```

The cross-species dataset is distributed by its authors. See the [Pheno4D dataset page](https://www.ipb.uni-bonn.de/data/pheno4d/).

## Environment

Training uses Linux and one CUDA GPU. The reference stack is Python 3.10, PyTorch 2.5.0 and CUDA 12.4 with BF16, FlashAttention, spconv, the PyTorch Geometric extensions and Pointcept's point operators. Use a separate checkout of [Pointcept](https://github.com/Pointcept/Pointcept) and follow its [environment file](https://github.com/Pointcept/Pointcept/blob/041f5f6a143a8326dd03e28931a0909a91608562/environment.yml) to install the dependencies and compile the operators.

```bash
# Run beside your PumpkinNet checkout.
git clone https://github.com/Pointcept/Pointcept.git
cd Pointcept
git checkout --detach 041f5f6a143a8326dd03e28931a0909a91608562
conda env create -f environment.yml
conda activate pointcept-torch2.5.0-cu12.4
cd ../PumpkinNet
```

## Train with your own point clouds

Organize point clouds by plant identity so that the training and validation sets are disjoint. Place the PLY files directly in these folders. Use the same class IDs and millimetre coordinates as the samples.

```text
my_seedlings/
├── train/
│   ├── labeled/        # XYZ and label
│   └── unlabeled/      # XYZ only
└── val/                # XYZ and label
```

```bash
python train.py --pointcept ../Pointcept --data-root /path/to/my_seedlings \
  --output runs/my_seedlings --epochs 30
```

The example command starts with random weights. For CTL, prepare a compatible three-class supervised initializer yourself and pass its path as `--initial-checkpoint`. Use a checkpoint you trained or trust. The release provides the model code and two format examples. Training results depend on your dataset and initialization.

The loader voxelizes at 0.2 mm and builds normalized XYZ features. Each epoch evaluates the student on the validation split and projects the voxel predictions back to the original points. Per-scene and pooled results are recorded in `val_history.jsonl`. The first checkpoint attaining the highest full-resolution validation Stem IoU is saved to `model/model_best.pth`.

## Acknowledgments

PumpkinNet extends [Pointcept](https://github.com/Pointcept/Pointcept), including its PTv3 Sonata backbone. The upstream license notice is in [licenses/Pointcept-MIT.txt](licenses/Pointcept-MIT.txt). See [THIRD_PARTY.md](THIRD_PARTY.md) for attribution.
