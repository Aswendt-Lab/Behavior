# Source attribution and licenses

This inference-only implementation reproduces the original TensorFlow/TF-Slim ResNet-50 graph and DLC pose decoder. It does not retrain the model or substitute DeepLabCut 3's GroupNorm backbone.

The distributed GPU default is the recovered deNBI shuffle-9 / 150000 follow-up trained in November 2022. The original 2020 project attribution is retained, but its selected shuffle-7 checkpoint and published validation are not presented as the source identity or accuracy validation of the later model. See [SOURCES.json](../SOURCES.json) and the [project guide](../README.md).

Implementation references:

- DeepLabCut, A. & M. W. Mathis Labs, TensorFlow `nnets/resnet.py`, `nnets/base.py`, `nnets/layers.py`, and `core/predict.py`, as installed with DLC 3.0.0rc6 (Git commit `ad5c0c4c2405faa84a536da527fc78cca2462219`). [DeepLabCut source](https://github.com/DeepLabCut/DeepLabCut).
- TF-Slim ResNet-v1 and ResNet utilities, Copyright 2016 The TensorFlow Authors, under Apache License 2.0. [Source](https://github.com/google-research/tf-slim/tree/master/tf_slim/nets); license included as [TF-SLIM-LICENSE](TF-SLIM-LICENSE).

The adapted runtime/converter/comparison implementation in this folder is distributed under **GNU LGPL version 3** ([LICENSE](LICENSE), incorporating [GPL-3.0.txt](GPL-3.0.txt)), as an exception to the root Apache-2.0 license.

The model weights have a separate license: Kloubert S, Aswendt M, Wieters F (2020), *Automated movement analysis of mouse beam walking using neural networks*, [DOI: 10.12751/g-node.eey1nz](https://doi.gin.g-node.org/10.12751/g-node.eey1nz/), **CC BY-NC 4.0**. Tensor layout conversion does not remove that license. The converter records the original checkpoint hashes, DOI, and weight license in the output artifact. The included original project [LICENSE](../../RotatingBeam3.1/LICENSE) remains applicable to transformed weights.

The runtime uses independently installed PyTorch, NumPy, pandas, OpenCV, and PyTables; their own licenses also apply. No framework binaries or generated converted checkpoint are vendored into this source folder. No endorsement by the source authors is implied.
