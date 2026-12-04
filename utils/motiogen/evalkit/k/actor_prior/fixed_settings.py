"""Shared fixed-model guard, isolated from historical trajectory machinery."""
FORBIDDEN = ("independent_geometry", "joint_centres", "shoulder_width_source", "position_trunk_strategy",
             "foot_geometry", "diagnostic_domain", "kinematic_domain", "kinematic_coupling",
             "position_foot_geometry", "trajectory_kinematic_domain")


def validate_settings(settings):
    present = [name for name in FORBIDDEN if name in settings]
    if present:
        raise ValueError(f"Fixed actor model forbids per-clip model settings: {present}")
    if settings.get("marker_registration", "owned_joint_frame") != "owned_joint_frame":
        raise ValueError("Fixed actor model requires owned joint-frame marker registration")
