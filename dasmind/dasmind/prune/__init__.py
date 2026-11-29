"""Training-free pruning for ternary Bonsai models on the native engine.

* :mod:`.calib` collects calibration statistics with the kernel (layer/sublayer
  redundancy, mean sublayer outputs, per-neuron activation moments, routing-score
  histograms) and caches them per model.
* :mod:`.plan` turns statistics into a :class:`~.plan.Plan` (depth pruning,
  FFN activation sparsity, static width pruning, trimmed vocabulary head) and
  installs it on an engine profile.
* :mod:`.selfspec` runs lossless self-speculative greedy decoding with a pruned
  draft profile verified by the dense model.
"""
from .plan import Plan, apply_plan  # noqa: F401
