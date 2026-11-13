# Exporting and sharing the M1 environment

Keep a platform snapshot for provenance and a minimal recipe for other platforms. Neither is a validated cross-platform lock file. Exporting does not change the running model or training configuration.

| File | Purpose |
| --- | --- |
| [environment-m1-snapshot.yml](environment-m1-snapshot.yml) | Full installed Conda/pip package versions, without Conda build strings or the local prefix; intended for Apple Silicon reconstruction |
| [environment-conda-history.yml](environment-conda-history.yml) | Actual explicitly requested Conda packages; does **not** capture the pip-installed DLC stack |
| [environment-portable.yml](environment-portable.yml) | Minimal Conda base for the PyTorch migration workflow |
| [requirements-portable.txt](requirements-portable.txt) | Selected shared pip dependencies, including the installed DLC Git commit |

The recorded M1 environment was exported with Conda 26.1.1. Its DLC distribution reports 3.0.0rc6, but installation metadata identifies Git commit `ad5c0c4c2405faa84a536da527fc78cca2462219` from the `pytorch_dlc` branch. The full snapshot preserves that commit instead of replacing it with the potentially different PyPI release. The running stack includes PyTorch 2.6.0, torchvision 0.21.0, NumPy 1.23.5, and tensorflow-macos 2.12.0. The TensorFlow installation has not been validated by the PyTorch migration smoke tests.

## Export commands

```bash
conda activate DEEPLABCUT
conda env export --no-builds > environment-m1-snapshot.yml
conda env export --from-history > environment-conda-history.yml
python -m pip freeze > pip-freeze.txt
```

Remove the top-level `prefix:` entry from exported YAML files. Check pip direct URLs before sharing. Here, `pip freeze` contains Conda build-machine `file://` paths, so its raw output is useful for audit but should not be used as a portable requirements file. Preserve genuine Git commit dependencies, as done in this snapshot.

Conda's [`--no-builds`](https://docs.conda.io/projects/conda/en/latest/commands/env/export.html) removes build specifications; it does not remove platform-specific packages. `--from-history` exports explicit Conda requests and is a useful starting point for portability, but the observed history here omits DeepLabCut and PyTorch entirely. The newer `conda export` also supports history-based YAML export.

## Recreate on Apple Silicon

To attempt reconstruction of the full installation:

```bash
conda env create -n rb-m1-recreated -f environment-m1-snapshot.yml
```

This snapshot includes macOS-only packages. It has been exported and parsed, but a fresh installation has not been tested. Conda reported a stale NumPy metadata record during export; the actual imported NumPy version is 1.23.5 and is recorded in the pip section. No environment metadata was removed or repaired.

## Use the minimal PyTorch recipe on other platforms

From this folder:

```bash
conda env create -f environment-portable.yml
conda activate rb-portable
```

On Apple Silicon or CPU-only systems, start with the tested version pair:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements-portable.txt
```

For NVIDIA systems, install a matching CUDA-enabled torch/torchvision pair using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install the shared requirements. PyTorch 2.6.0/torchvision 0.21.0 is the recorded pair, not a guarantee of support for every newer GPU. Newer hardware may require newer PyTorch and DLC versions and another validation run. Avoid carrying `tensorflow-macos`, Apple frameworks, or Mac-specific binary packages into Linux/Windows environments.

This minimal recipe covers PyTorch training/inference. It does not recreate the complete GUI, notebook, or historical TensorFlow environment. Check installation and device access before training:

```bash
python -m pip check
python -c "import torch; print(torch.__version__, 'MPS:', torch.backends.mps.is_available(), 'CUDA:', torch.cuda.is_available())"
python -c "import deeplabcut; print(deeplabcut.__version__)"
```

Then run the same small checkpoint/inference smoke test on each platform. Export a separate snapshot after each target platform passes; a successful M1 run alone does not validate CUDA or Windows.
