"""Print the include dir and library of the pip-installed MuJoCo, for CMake.

usage: cmake -S cpp -B build $(python scripts/mujoco_paths.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco


def main() -> int:
    root = Path(mujoco.__file__).parent
    include = root / "include"
    libs = sorted(root.glob("libmujoco.so*")) + sorted(root.glob("libmujoco*.dylib"))
    if not (include / "mujoco" / "mujoco.h").exists() or not libs:
        print(
            "pip-installed MuJoCo has no C headers/library; download a release from",
            file=sys.stderr,
        )
        print(
            "https://github.com/google-deepmind/mujoco/releases and pass the paths yourself.",
            file=sys.stderr,
        )
        return 1
    print(f"-DMUJOCO_INCLUDE_DIR={include} -DMUJOCO_LIBRARY={libs[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
