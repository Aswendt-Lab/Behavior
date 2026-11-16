"""Command-line interface. SPDX-License-Identifier: CC-BY-NC-SA-4.0."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Rotating beam kinematics and animal-separated classification")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init-config", help="Write all analysis defaults to a new JSON file")
    init.add_argument("path", type=Path)
    extract = commands.add_parser("extract", help="Extract per-recording kinematics from DLC CSV/HDF5")
    extract.add_argument("--manifest", required=True, type=Path)
    extract.add_argument("--config", type=Path)
    extract.add_argument("--output", required=True, type=Path)
    classify = commands.add_parser("classify", help="Train feature-based classifiers with explicit animal-separated splits")
    classify.add_argument("--features", required=True, type=Path)
    classify.add_argument("--output", required=True, type=Path)
    classify.add_argument("--models", nargs="+", default=["rf"], choices=["rf", "svm", "mlp", "perceptron", "logistic", "knn", "radius", "nb"])
    classify.add_argument("--trees", type=int, default=2000)
    classify.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict", help="Apply a trusted fitted feature-classifier artifact")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--features", required=True, type=Path)
    predict.add_argument("--output", required=True, type=Path)
    gru = commands.add_parser("gru", help="Train the coordinate-based GRU (requires PyTorch)")
    gru.add_argument("--features", required=True, type=Path)
    gru.add_argument("--output", required=True, type=Path)
    gru.add_argument("--epochs", type=int, default=100)
    gru.add_argument("--batch-size", type=int, default=128)
    gru.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    gru.add_argument("--episode-frames", type=int, default=100)
    gru.add_argument("--overlap-frames", type=int, default=80)
    gru.add_argument("--target-fps", type=float)
    gru.add_argument("--seed", type=int, default=42)
    gru.add_argument("--attributions", action="store_true", help="Also export Integrated Gradients (requires captum)")
    gru_predict = commands.add_parser("gru-predict", help="Apply a fitted coordinate GRU to new extraction outputs")
    gru_predict.add_argument("--model", required=True, type=Path)
    gru_predict.add_argument("--features", required=True, type=Path)
    gru_predict.add_argument("--output", required=True, type=Path)
    gru_predict.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    try:
        if args.command == "init-config":
            from .pipeline import Settings
            with args.path.open("x") as f:
                json.dump(asdict(Settings()), f, indent=2)
                f.write("\n")
        elif args.command == "extract":
            from .pipeline import run_extraction
            if run_extraction(args.manifest, args.config, args.output):
                parser.exit(1, "Some recordings failed; see features.csv and provenance.json\n")
        elif args.command == "classify":
            from .classification import run_classification
            run_classification(args.features, args.output, args.models, args.trees, args.seed)
        elif args.command == "predict":
            from .classification import predict_features
            predict_features(args.model, args.features, args.output)
        elif args.command == "gru-predict":
            from .gru import predict_gru
            predict_gru(args.model, args.features, args.output, args.device)
        else:
            from .gru import run_gru
            run_gru(args)
    except (ValueError, FileExistsError, FileNotFoundError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")
