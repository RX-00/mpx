"""Named Go2 gait phase presets.

Contact phases use the MPX Go2 contact order ``[FL, FR, RL, RR]`` and are
normalized to one stride cycle.
"""

from types import MappingProxyType


GO2_CONTACT_ORDER = ("FL", "FR", "RL", "RR")

GO2_GAIT_PHASE_PRESETS = MappingProxyType(
    {
        "trot": (0.5, 0.0, 0.0, 0.5),
        "bound_hind_first": (0.5, 0.5, 0.0, 0.0),
        "bound_front_first": (0.0, 0.0, 0.5, 0.5),
    }
)


def get_go2_gait_phase(name: str) -> tuple[float, ...]:
    """Return a named Go2 phase preset or raise a descriptive error."""
    try:
        return GO2_GAIT_PHASE_PRESETS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(GO2_GAIT_PHASE_PRESETS))
        raise ValueError(f"Unknown Go2 gait {name!r}; expected one of: {choices}") from exc
