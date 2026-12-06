"""Librería XAI compartida del TFM: explicaciones de CNN sobre imágenes de TINTOlib, llevadas a las
variables tabulares originales.

Módulos independientes del modelo: `mapping`, `rendering`, `aggregation`, `masks`, `targets`,
`permutation`, `summary`, `plotting`. Métodos que consultan el modelo: `attribution`, a través de
`adapters` (PyTorch u otra función de predicción). Ver `codigo/xai/README.md`.
"""

from .adapters import CallableModelAdapter, TorchModelAdapter
from .aggregation import (aggregate_to_features, group_scores, map_heatmap_to_features_joel, reduce_channels,
                          resize_map, unassigned_mass)
from .attribution import (CAMResult, IGResult, RISEResult, deletion_insertion_curves, expected_gradients,
                          feature_occlusion, grad_cam, integrated_gradients, rise, rise_feature_importance,
                          tabular_occlusion)
from .mapping import FeatureMapping, tinto_blur_filter
from .masks import (apply_masks, constant_baseline, feature_occlusion_masks, mean_baseline, rise_feature_masks,
                    rise_grid_masks, tabular_mean_baseline)
from .permutation import make_image_score_fn, one_hot_groups, permutation_importance, score_outputs
from .rendering import ImageRenderer, TintolibDiskRenderer, encode_png_like_tintolib, load_tintolib_images
from .summary import normalize_scores, rank_agreement, summarize_importance, top_k
from .targets import TargetSpec, resolve_target

__all__ = [name for name in dir() if not name.startswith("_")]
