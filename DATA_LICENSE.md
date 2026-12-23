# Third-party data licence and attribution

This file covers only the third-party dataset bundled in this repository.
For the provenance, schemas and use of all data families, see the
[data guide](docs/DATA.md).

## Optical Recognition of Handwritten Digits

[`ml/optdigits.zip`](ml/optdigits.zip) is the unmodified dataset archive
included in the original reproducibility kit.

- **Creators:** E. Alpaydin and C. Kaynak (1998)
- **Dataset:** *Optical Recognition of Handwritten Digits*
- **Repository:** UCI Machine Learning Repository
- **DOI:** [10.24432/C50P49](https://doi.org/10.24432/C50P49)
- **Source:** <https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits>
- **Licence:** [Creative Commons Attribution 4.0 International
  (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **SHA-256 of the included archive:**
  `0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0`

The UCI record states that CC BY 4.0 applies to the dataset. The original
notices in the archive have been retained.

## Scope

The scripts use the official 3,823 training / 1,797 test split. Subsequent
balancing, PCA and experimental label corruption are part of the experiments,
not modifications to the distributed source archive.

The CC BY 4.0 licence above applies to the UCI dataset. It does not by itself
license the original research code, generated result tables, figures or
manuscript in this repository. No open-source licence for the original
research code has been assigned by the author.
