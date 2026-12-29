# Data source and attribution

`processed.cleveland.data` is the Cleveland subset of the UCI Heart Disease
dataset, downloaded unmodified from the UCI Machine Learning Repository:

- Source URL: <https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data>
- Dataset page: <https://archive.ics.uci.edu/dataset/45/heart+disease>
- Rows: 303 patients
- Features: 13 (5 continuous, 8 categorical/ordinal-coded)
- Target: `num`, the angiographic disease status (0 = no disease, 1-4 = disease);
  the benchmark binarises it to `num > 0`

The file has no header row and codes missing values as `?`. Only `ca` (4 missing)
and `thal` (2 missing) contain missing values. Attribution requested by the
repository:

> Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, J., Burl, M.,
> & Lee, S. (1989). International application of a new probability algorithm
> for the diagnosis of coronary artery disease. *American Journal of
> Cardiology*, 64(5), 304-310.

The file is redistributed here for reproducibility of the benchmark. Check the
UCI dataset page for its current terms of use before redistribution.
