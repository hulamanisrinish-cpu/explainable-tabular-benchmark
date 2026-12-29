"""Explainable tabular benchmark: classical baselines vs. TabTune foundation models.

Modules:
    data: dataset loading, preprocessing and splitting;
    models: Random Forest, PyTorch MLP and TabTune wrappers;
    uncertainty: calibration, entropy and Monte Carlo dropout utilities;
    explain: SHAP-based explanations;
    evaluate: end-to-end benchmark runner (``python -m src.evaluate``).
"""

__version__ = "0.1.0"
