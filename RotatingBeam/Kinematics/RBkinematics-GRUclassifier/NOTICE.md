# Source and attribution

This folder's reusable code and retained feature-name schema adapt the methods/code of:

Ziolkowski F, Kloubert S, Fritz V, Wieters F, Aswendt M (2021). *Kinematic Analysis of Sensory Motor Deficit after Experimental Stroke*. G-Node. [10.12751/g-node.0ql8po](https://doi.gin.g-node.org/10.12751/g-node.0ql8po/).

Source repository: [published KinematicAnalysis archive](https://gin.g-node.org/doi/KinematicAnalysis), revision `6b798e46bf1d22c198e0407dfabc7974c25d1e5f`. Source notebooks: `Codes/1_feature_calc.ipynb`, `Codes/2_ feature_ML.ipynb`, `Codes/3_feature_RF.ipynb`, `Codes/4_Classifier.ipynb`. The thesis credits Rahil Gholamipour with the main neural-network analysis implementation.

Adaptations include a Python CLI, explicit recording metadata and settings, named landmarks, corrected geometric conventions, revised steps/stride calculations, animal-separated evaluation, persistent models, and automated checks. See [CHANGES_FROM_THESIS.md](CHANGES_FROM_THESIS.md).

The adapted material in `RotatingBeam/Kinematics/RBkinematics-GRUclassifier` is distributed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International**, with the full terms in [LICENSE](LICENSE). It is an exception to the repository's Apache-2.0 licensing of other original contributions. This preserves the source archive's attribution, noncommercial, and share-alike conditions. No source author endorsement of these adaptations is implied. The user-provided thesis PDF and original study datasets are not redistributed here.
