"""Admit nominal WM captures from the collector's recorded physics, never its path."""
from __future__ import annotations

import json
from pathlib import Path


# Switches explicitly written by the G1 clean playback profile. Ranges (including
# straight_payload's dormant 3 kg setting) do not apply while disabled.
_DR_SWITCHES = (
    "randomize_reset_pose", "randomize_kp", "randomize_kd", "randomize_base_mass",
    "randomize_body_mass", "random_com", "randomize_gravity", "randomize_ground_friction",
    "randomize_dof_armature", "randomize_dof_position_bias", "randomize_control_delay", "push_robots",
)


def _zero(value: object) -> bool:
    return type(value) in (int, float) and value == 0


def nominal_exclusion(identity: dict) -> str | None:
    condition = identity.get("condition")
    if "condition" in identity and condition != "nominal":
        return f"capture.condition={condition!r} is not nominal"
    for key in ("payload_kg", "payload_mass_kg", "payload_added_mass_kg", "runtime_payload_added_mass_kg"):
        if key in identity and not _zero(identity[key]):
            return f"capture.{key}={identity[key]!r} is not 0 kg"
    if "runtime_payload_active" in identity and identity["runtime_payload_active"] is not False:
        return "capture.runtime_payload_active is not false"
    if "payload_events" in identity:
        events = identity["payload_events"]
        if not isinstance(events, list) or any(not isinstance(event, dict) or event.get("active") is not False
                                               or not _zero(event.get("added_mass_kg")) for event in events):
            return "capture.payload_events does not record exclusively inactive 0 kg payloads"

    config = identity.get("source_config")
    env = config.get("env") if isinstance(config, dict) else None
    if not isinstance(env, dict):
        return "missing source_config.env"
    payload = env.get("runtime_payload")
    if not isinstance(payload, dict) or payload.get("enabled") is not False:
        return "source_config.env.runtime_payload.enabled is not explicitly false"
    fault = env.get("action_execution_fault")
    if fault is not None and (not isinstance(fault, dict) or fault.get("mode") != "none"):
        return "source_config.env.action_execution_fault is not disabled"
    dr = env.get("domain_rand")
    if not isinstance(dr, dict):
        return "missing source_config.env.domain_rand"
    for key in _DR_SWITCHES:
        if dr.get(key) is not False:
            return f"source_config.env.domain_rand.{key} is not explicitly false"
    if not _zero(dr.get("torque_rfi_fraction")):
        return "source_config.env.domain_rand.torque_rfi_fraction is not explicitly zero"
    strength = dr.get("actuator_strength")
    for key in ("enabled", "group_curriculum_enabled"):
        if not isinstance(strength, dict) or strength.get(key) is not False:
            return f"source_config.env.domain_rand.actuator_strength.{key} is not explicitly false"
    return None


def inspect_nominal_capture(path: str | Path) -> tuple[dict, str | None]:
    """Return recorded identity and the reason admission failed, if any."""
    try:
        identity = json.loads((Path(path) / "capture.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, "missing capture.json"
    except (UnicodeError, json.JSONDecodeError):
        return {}, "invalid capture.json"
    if not isinstance(identity, dict):
        return {}, "capture.json is not an object"
    return identity, nominal_exclusion(identity)


def is_nominal_capture(path: str | Path) -> bool:
    """Require affirmative evidence of disabled payload and physical randomization."""
    return inspect_nominal_capture(path)[1] is None
