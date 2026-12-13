"""Faithful reproductions of representative VLM/Pose-Guided Action Generation methods.

Implements all key paradigms from `VLM_Pose_Guided_Action_Survey_20261213.md` under a
unified policy interface for fair, controlled simulation benchmarking against GAE:
  - GravMAD (arXiv:2409.20154): 3D GravMap spatial potential & gripper fields
  - 3D HAMSTER (IROS 2026, arXiv:2606.31329): 3D path-in-pointcloud + Rectified Flow
  - OASIS (arXiv:2605.25829): SE(3) pose-supervised hidden states + Transformer Action Decoder
  - DISCO / AffordDP (arXiv:2406.09767 / 2412.03142): Sampling-time constrained inpainting & adaptive guidance
  - VLM-TDP (arXiv:2507.04524): Full lookahead trajectory-conditioned diffusion policy
  - PoseInsert (arXiv:2505.09424): Pose-guided zero-initialized residual gated fusion
  - BiKC+ (arXiv:2601.12116): Keypose-conditioned consistency / 2-step x0 policy
  - HoMeR-Cond (arXiv:2506.01185): Distance-weighted 3D saliency map + 50% guidance dropout
  - ChainedDiffuser / HDP (CoRL 2023 / CVPR 2024): Keypose-anchored cross-attention diffuser + kinematic smoothness
"""

from .survey_models import (
    BasePoseGuidedPolicy,
    BiKCPlusPolicy,
    ChainedDiffuserPolicy,
    DISCOPolicy,
    GravMADPolicy,
    HAMSTER3DPolicy,
    HoMeRCondPolicy,
    OASISPolicy,
    PoseInsertPolicy,
    SurveyPolicyConfig,
    VLMTDPPolicy,
    build_survey_policy,
    SURVEY_METHODS,
)

__all__ = [
    "BasePoseGuidedPolicy",
    "SurveyPolicyConfig",
    "GravMADPolicy",
    "HAMSTER3DPolicy",
    "OASISPolicy",
    "DISCOPolicy",
    "VLMTDPPolicy",
    "PoseInsertPolicy",
    "BiKCPlusPolicy",
    "HoMeRCondPolicy",
    "ChainedDiffuserPolicy",
    "build_survey_policy",
    "SURVEY_METHODS",
]
