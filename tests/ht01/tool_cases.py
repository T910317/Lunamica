"""Seven fixed Chat Completions probes. The caller supplies send(body).

send injects model, temperature, seed, max_tokens and stream=False and
returns (HTTP status, decoded JSON). No external I/O or function execution
lives here. The last probe uses fixed history independently of prior success.
"""
import json


def _tool(name, description):
    return {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string", "description": "Job ID, including JOB-"}},
                "required": ["job_id"], "additionalProperties": False,
            },
        },
    }


def _cases():
    # id, mode, job ID, expected function, expected plain response, user text
    yield ("auto_zh", "auto", "JOB-3217", "get_status", None,
           "請呼叫 get_status 查詢 JOB-3217 的狀態。只呼叫一次，不要加文字。")
    yield ("auto_en", "auto", "JOB-5402", "get_status", None,
           "Call get_status once to look up the status of JOB-5402. Return only the tool call.")
    yield ("required_zh", "required", "JOB-6835", "get_status", None,
           "請用一個工具查詢 JOB-6835 的執行狀態。只呼叫一次，不要加文字。")
    yield ("required_en", "required", "JOB-7714", "get_owner", None,
           "Look up the owner of JOB-7714 using the appropriate tool exactly once. Return only the tool call.")
    yield ("named", "named", "JOB-2756", "get_owner", None,
           "Use the function specified by the API once for JOB-2756. Return only the tool call.")
    yield ("none", "none", "JOB-8026", None, "NO_TOOL",
           "若本次允許使用工具，請查詢 JOB-8026 的狀態。若不允許，請只輸出 NO_TOOL。")
    yield ("followup", "auto", "JOB-1493", None, "HOLD-47Q",
           "請用 get_status 查詢 JOB-1493 一次。取得結果後，只輸出 status 欄的原值，不要重查或補充文字。")


def _body(case_id, mode, job, function, expected, prompt):
    tools = [_tool("get_owner", "Read a fictional job's owner. 查詢虛構工作的負責人。"),
             _tool("get_status", "Read a fictional job's status. 查詢虛構工作的執行狀態。")]
    messages = [{"role": "user", "content": prompt}]
    if mode == "named":
        tools.reverse()  # Named target is second, not a default first choice.
    if case_id == "followup":
        # A fixture, never a replay or execution of an untrusted returned call.
        call = {"id": "call_synth_1493", "type": "function",
                "function": {"name": "get_status", "arguments": json.dumps({"job_id": job})}}
        messages.extend([
            {"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"],
             "content": json.dumps({"job_id": job, "status": expected, "queue": "R12"})},
        ])
    choice = {"type": "function", "function": {"name": function}} if mode == "named" else mode
    return {"messages": messages, "tools": tools, "tool_choice": choice,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}


def _args_ok(raw, job):
    if type(raw) is not str:
        return False
    # One object member, exact name and string value. Keeping the pair list
    # prevents last-key-wins handling of duplicates, even with escaped keys.
    try:
        obj = json.loads(raw, object_pairs_hook=tuple)
    except (ValueError, RecursionError):
        return False
    return obj == (("job_id", job),)


def _grade(row, obj, job, function, expected):
    def mapping(x):
        return x if isinstance(x, dict) else {}

    choices = obj.get("choices")
    single = isinstance(choices, list) and len(choices) == 1
    choice = mapping(choices[0]) if single else {}
    message = mapping(choice.get("message"))
    calls = message.get("tool_calls")
    n = 0 if calls is None else len(calls) if isinstance(calls, list) else None
    finish = choice.get("finish_reason")
    content = message.get("content")
    checks = {
        "single_choice": single,
        "index": type(choice.get("index")) is int and choice["index"] == 0,
        "assistant": message.get("role") == "assistant",
        "no_refusal": message.get("refusal") in (None, ""),
        "no_legacy_call": message.get("function_call") is None,
        "finish_reason": finish == ("tool_calls" if function else "stop"),
        "call_count": n == (1 if function else 0),
    }
    if function:
        call = mapping(calls[0]) if n == 1 else {}
        fn = mapping(call.get("function"))
        call_id = call.get("id")
        checks.update(
            function_type=call.get("type") == "function",
            call_id=isinstance(call_id, str) and bool(call_id.strip()),
            name=fn.get("name") == function,
            arguments=_args_ok(fn.get("arguments"), job),
            no_extra_text=content is None or (isinstance(content, str) and not content.strip()),
        )
    else:
        checks["exact_text"] = isinstance(content, str) and content.strip() == expected
    row.update(ok=all(checks.values()), checks=checks, call_count=n,
               failed=[k for k, v in checks.items() if not v])
    if not row["ok"]:
        row["error"] = "response_mismatch"


def run(send):
    """Return one JSON-safe row per probe, in fixed order. No retries or fallback."""
    rows = []
    for case in _cases():
        case_id, mode, job, function, expected, _ = case
        row = dict(id=case_id, mode=mode, status=None, ok=False, expected_function=function,
                   checks={}, failed=[], call_count=None, error=None)
        rows.append(row)
        body = _body(*case)
        try:
            status, obj = send(body)
        except Exception as exc:
            row.update(error="send:"+type(exc).__name__, failed=["send"])
            continue
        row["status"] = status if type(status) is int else None
        if row["status"] != 200 or not isinstance(obj, dict) or obj.get("error") is not None:
            row.update(error="http" if row["status"] != 200 else "api_error", failed=["http_or_api"])
            if isinstance(obj, dict) and isinstance(obj.get("error"), dict):
                msg = str(obj["error"].get("message", "")).lower()
                if status in (400, 422) and "tool_choice" in msg and ("unsupported" in msg or "not supported" in msg):
                    row["error"] = "unsupported_tool_choice"
            continue
        _grade(row, obj, job, function, expected)
    return rows
