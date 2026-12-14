"""Optional Qwen4 reminder for a caller-owned one-turn boolean tool request.

This only prepares a payload. Always check the response, including the
stream's error events and completion frame, before considering any tool.
"""
from copy import deepcopy


_HINT = ("Use exact XML. End each parameter with </parameter>. "
         "Use true and false, without quotes. No explanation.")


def with_xml_hint(body):
    """Return a copy, rejecting payload shapes outside the isolated trial."""
    if (not isinstance(body, dict) or body.get("reasoning_effort") != "none" or
            "chat_template_kwargs" in body or "response_format" in body or
            not isinstance(body.get("tools"), list) or len(body["tools"]) != 1 or
            not isinstance(body.get("messages"), list) or len(body["messages"]) != 2):
        raise ValueError("expected one non-thinking tool task with system and user text")
    for role, msg in zip(("system", "user"), body["messages"]):
        if (not isinstance(msg, dict) or set(msg) != {"role", "content"} or msg["role"] != role or
                not isinstance(msg["content"], str) or not msg["content"].strip()):
            raise ValueError("expected plain system and user messages")
    tool = body["tools"][0]
    if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict):
        raise ValueError("expected a function tool")
    fn = tool["function"]
    name = fn.get("name")
    if (not isinstance(name, str) or not name.strip() or
            body.get("tool_choice") not in ("required", {"type": "function", "function": {"name": name}})):
        raise ValueError("expected a required or explicitly selected function")
    schema = fn.get("parameters")
    if (not isinstance(schema, dict) or schema.get("type") != "object" or
            not isinstance(schema.get("properties"), dict) or not any(
                isinstance(p, dict) and p.get("type") == "boolean" for p in schema["properties"].values())):
        raise ValueError("expected a declared boolean property")
    result = deepcopy(body)
    msg = result["messages"][0]
    if not msg["content"].endswith(_HINT):
        msg["content"] += _HINT
    return result
