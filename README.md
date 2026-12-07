# PumpkinNet

**Fine-Grained Organ Segmentation of Pumpkin Seedlings via Semi-Supervised Point Cloud Learning with Geometric-Robust and Decoupled Embedding**

PumpkinNet segments seedling point clouds into SoilPot, Stem and Leaf using XYZ coordinates. RILGE combines local feature aggregation with rotation-invariant geometry descriptors. CDGR decouples stable organ features from nuisance features and combines channel gating with local growth-relation aggregation. Semi-supervised training uses an EMA teacher on unlabeled point clouds.

| Path | Contents |
| --- | --- |
| `pumpkinnet/` | RILGE, CDGR, the semi-supervised model and Pointcept adapters |
| `configs/pumpkinnet.py` | Single-GPU setup for user-supplied data |
| `train.py` | Semi-supervised training entry point with an optional user-supplied initializer |

## Dataset downloads

The annotated 0829 and 0831 acquisition batches are available as full-resolution PLY archives. Each archive preserves all points in their original order, double-precision XYZ coordinates in millimetres and the original per-point `label`. [Dataset release](https://github.com/Bfusheng/PumpkinNet/releases/tag/data-0829-0831)

| Batch | Annotated PLY files | Points | Download |
| --- | ---: | ---: | --- |
| 0829 | 84 | 160,793,215 | [ZIP (1.68 GiB)](https://github.com/Bfusheng/PumpkinNet/releases/download/data-0829-0831/PumpkinNet_0829_full_resolution.zip) |
| 0831 | 72 | 154,857,711 | [ZIP (1.57 GiB)](https://github.com/Bfusheng/PumpkinNet/releases/download/data-0829-0831/PumpkinNet_0831_full_resolution.zip) |

The released batches include source plants from the study's training, validation and test sets. Keep source plants disjoint when creating new evaluation splits.

### Viewing labels in CloudCompare

Each vertex stores its class ID in the `uchar label` property. CloudCompare can color the points from this scalar field.

1. Open a PLY from the extracted archive. In the import dialog, under **Scalar fields**, click **Add** and choose `vertex - label`.
2. Click **Apply**. Select the cloud and set `label` as the active scalar field in **Properties**. Enable scalar-field display to see the three classes.

Use the class IDs under [Input format](#input-format) to interpret the colors. [CloudCompare scalar-field display documentation](https://www.cloudcompare.org/doc/wiki/index.php/Entity_properties#Scalar_field_display_parameters_editor)

## Input format

Use your own point clouds in PLY format with XYZ coordinates in millimetres. Labeled files need a per-vertex label field. Unlabeled files contain XYZ only.

| Label | Class |
| --- | --- |
| 0 | SoilPot |
| 1 | Stem |
| 2 | Leaf |

The public Pheno4D benchmark is available from its authors. [Pheno4D dataset page](https://www.ipb.uni-bonn.de/data/pheno4d/)

## Environment

Training uses Linux and one CUDA GPU. The reference stack is Python 3.10, PyTorch 2.5.0 and CUDA 12.4 with BF16, FlashAttention, spconv, the PyTorch Geometric extensions and Pointcept's point operators. The Pointcept environment file installs the Python dependencies and builds the operators. [Pointcept environment](https://github.com/Pointcept/Pointcept/blob/041f5f6a143a8326dd03e28931a0909a91608562/environment.yml)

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

Organize point clouds by plant identity so that training and validation use disjoint plants. Place the PLY files directly in the following folders. Labeled data uses class IDs 0, 1 and 2. Unlabeled files contain XYZ only.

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

This command starts with random weights. For CTL, prepare a compatible three-class supervised initializer and pass its path as `--initial-checkpoint`. Use a checkpoint you trained or trust.

The loader voxelizes at 0.2 mm and builds normalized XYZ features. Each epoch evaluates the student and projects voxel predictions back to the validation points. Per-scene and pooled metrics are recorded in `val_history.jsonl`. The first checkpoint attaining the highest full-resolution validation Stem IoU is saved to `model/model_best.pth`.

## Acknowledgments

PumpkinNet extends Pointcept, including its PTv3 Sonata backbone. The upstream license notice and attribution are provided with the code. [Pointcept](https://github.com/Pointcept/Pointcept) · [MIT notice](licenses/Pointcept-MIT.txt) · [Third-party attribution](THIRD_PARTY.md)
