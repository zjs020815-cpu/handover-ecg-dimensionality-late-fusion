"""handover_dim_audit: 5-Gate Multimodal Clinical Foundation-Model Fusion Audit Toolkit."""
from .gates import (
    audit_dimensionality_and_shuffle,
    audit_gated_late_fusion_and_fallback,
    audit_split_isolation,
    audit_subgroup_fairness,
    audit_temporal_recalibration_roi,
    run_full_five_gate_audit,
)
from .metrics import (
    calc_binary_metrics,
    calc_net_benefit,
    paired_cluster_bootstrap,
    safe_clip_prob,
    safe_logit,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "safe_clip_prob",
    "safe_logit",
    "calc_binary_metrics",
    "calc_net_benefit",
    "paired_cluster_bootstrap",
    "audit_split_isolation",
    "audit_dimensionality_and_shuffle",
    "audit_gated_late_fusion_and_fallback",
    "audit_temporal_recalibration_roi",
    "audit_subgroup_fairness",
    "run_full_five_gate_audit",
]
