"""Multi-Embodiment Dual-Arm, Dexterous Hand, 3-Camera Calibration & Driver Mapping Package."""

from .hardware_adapters import (
    DUAL_ARM_EMBODIMENT_REGISTRY,
    END_EFFECTOR_REGISTRY,
    CameraCalibrationInfo,
    CameraRig3View,
    DualArmEmbodimentSpec,
    EndEffectorSpec,
    PerDimLimitSpec,
    RobotDriverMapper,
    build_dual_arm_16d_limit_spec,
)

__all__ = [
    "DUAL_ARM_EMBODIMENT_REGISTRY",
    "END_EFFECTOR_REGISTRY",
    "CameraCalibrationInfo",
    "CameraRig3View",
    "DualArmEmbodimentSpec",
    "EndEffectorSpec",
    "PerDimLimitSpec",
    "RobotDriverMapper",
    "build_dual_arm_16d_limit_spec",
]
