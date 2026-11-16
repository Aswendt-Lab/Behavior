"""Enable the adapted model in ordinary python -m deeplabcut sessions.

SPDX-License-Identifier: LGPL-3.0-only. See runtime/NOTICE.md.
"""
import argparse
from pathlib import Path
import sys
import sysconfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--uninstall", action="store_true")
    args = parser.parse_args()
    hook = Path(sysconfig.get_path("purelib")) / "rotatingbeam_gpu_adapter.pth"
    if args.uninstall:
        hook.unlink(missing_ok=True)
        print(f"Removed {hook}. Restart DLC to unload the adapter.")
        return
    runtime = Path(__file__).resolve().parent / "runtime"
    sys.path.insert(0, str(runtime))
    import dlc_adapter
    from prepare_dlc import prepare_project
    config = prepare_project(device=args.device)
    import yaml
    shuffle = yaml.safe_load(config.read_text())["default_shuffle"]
    hook.write_text(str(runtime) + "\nimport rotatingbeam_dlc_autoload; rotatingbeam_dlc_autoload.install()\n")
    print(f"Installed {hook}\nProject: {config}\nRestart DLC, then load this config and select shuffle {shuffle}.")


if __name__ == "__main__":
    main()
