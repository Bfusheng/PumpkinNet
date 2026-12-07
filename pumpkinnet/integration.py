"""Register PumpkinNet with a separate Pointcept checkout."""

from importlib import import_module
from pathlib import Path
import sys


def register(pointcept_root):
    sys.path.insert(0, str(pointcept_root))
    pointcept = import_module("pointcept")
    package_dir = Path(pointcept.__file__).resolve().parent
    if package_dir != pointcept_root / "pointcept":
        raise ImportError(f"Expected the Pointcept checkout at {pointcept_root}")

    extensions = Path(__file__).parent / "pointcept_ext"
    for subpackage in ("models", "engines", "utils"):
        package = import_module(f"pointcept.{subpackage}")
        package.__path__.append(str(extensions / subpackage))

    from pointcept.models.builder import MODELS
    from pointcept.models.pumpkin_ddsemi_ema_teacher_cgaf_v2 import (
        PumpkinDDSemiEMATeacherCGAFSegmentorV2,
    )

    import_module("pointcept.models.pumpkin_ptv3m2_randlfa_v1")
    MODELS.register_module("PumpkinNet")(PumpkinDDSemiEMATeacherCGAFSegmentorV2)
    for module in ("dataset", "trainer", "validation"):
        import_module(f"pumpkinnet.{module}")
