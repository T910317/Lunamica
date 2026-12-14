"""Opt-in policies for a synthetic query with known, externally supplied state."""
from lookup_gate import restrict_lookup


def prepare_stage(stage, body, active_code, mode):
    """Keep all three functions and argument types, and never add a record value."""
    if mode == "bounded":
        # These three stages ask for a single value or three short fields.
        # Tool selection still needs its full argument/output budget.
        if stage in ("update", "place", "recall"):
            body = dict(body, max_tokens=32)
        mode = "compact"
    if mode not in ("base", "compact", "known"):
        raise ValueError("unknown treatment")
    if stage not in ("choose", "place") or mode == "base":
        return body
    out = restrict_lookup(body, active_code=active_code)
    if stage == "place":
        # This task only allows one query. The tool already returned a record.
        out["tool_choice"] = "none"
    elif active_code is not None:
        for tool in out["tools"]:
            for prop in tool["function"]["parameters"]["properties"].values():
                prop.pop("description", None)
        if mode == "known":
            out["tool_choice"] = "required"
    return out
