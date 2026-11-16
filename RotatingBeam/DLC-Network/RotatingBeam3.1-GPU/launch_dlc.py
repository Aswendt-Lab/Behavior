"""Open the adapted project in DLC with its faithful graph registered.

SPDX-License-Identifier: LGPL-3.0-only. See runtime/NOTICE.md.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))


def create_window(app, config):
    from deeplabcut.gui.window import MainWindow
    import yaml
    cfg = yaml.safe_load(Path(config).read_text())
    shuffle = cfg["default_shuffle"]
    window = MainWindow(app)
    window.shuffle_value = shuffle
    window._update_project_state(str(config), True)
    window.update_shuffle(shuffle)
    return window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    import dlc_adapter  # Register custom components before DLC opens/builds the model.
    from prepare_dlc import prepare_project
    config = prepare_project(device=args.device)
    from PySide6.QtWidgets import QApplication
    app = QApplication([sys.argv[0]])
    window = create_window(app, config)
    window.receiver.start()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
