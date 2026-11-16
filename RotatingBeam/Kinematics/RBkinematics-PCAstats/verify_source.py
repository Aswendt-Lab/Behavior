"""Check the unchanged upstream source against SOURCES.json; standard library only."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    source = json.loads((root / "SOURCES.json").read_text())
    for entry in source["files"]:
        content = (root / entry["path"]).read_bytes()
        if len(content) != entry["bytes"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError(f"Upstream source differs: {entry['path']}")
    print(f"Verified {len(source['files'])} upstream files at {source['commit']}")


if __name__ == "__main__":
    main()
