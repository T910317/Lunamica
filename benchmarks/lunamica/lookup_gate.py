"""Client-side control for the synthetic HT27 single-record lookup experiment."""
from copy import deepcopy

from handoff_trial import catalog


def restrict_lookup(body, *, active_code):
    """Use only caller-confirmed state. Never insert a code into the conversation.

    None means there is no active record. The response must still be checked
    with lookup() against the caller's record before returning a result.
    """
    if not isinstance(body, dict) or body.get("tools") != catalog() or body.get("tool_choice") != "auto":
        raise ValueError("expected the isolated lookup catalog with automatic choice")
    if active_code is not None and (type(active_code) is not str or len(active_code) != 6
                                    or not active_code.isascii() or not active_code.isdigit()):
        raise ValueError("expected a six digit caller-confirmed code or None")
    result = deepcopy(body)
    if active_code is None:
        result["tool_choice"] = "none"
    return result
