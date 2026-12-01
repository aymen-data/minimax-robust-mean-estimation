# Third-party data

`ml/optdigits.zip` is the unmodified dataset archive included in the original reproducibility kit.

**Citation:** Alpaydin, E. & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C50P49

**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The UCI record states that this license applies to the dataset. The original notices in the archive have been retained.

Source: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

SHA-256 of the included archive: `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`.

The scripts use the official 3,823 training / 1,797 test split; subsequent balancing, PCA and label corruption are part of the experiments, not modifications to the distributed source archive. The dataset license does not apply to the research code or manuscript.
