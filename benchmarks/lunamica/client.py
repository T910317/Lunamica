import json
import time
import urllib.request as u

host = "http://127.0.0.1:52942"
model = "max/qwen4-lab"


def invoke(prompt, effort, cap, bar=None):
    p = dict(
        model=model,
        messages=prompt
        if isinstance(prompt, list)
        else [{"role": "user", "content": prompt}],
        temperature=0,
        seed=42,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=cap,
    )
    if effort != "default":
        p["reasoning_effort"] = effort
    if effort == "none":
        p["chat_template_kwargs"] = {"enable_thinking": False}
    req = u.Request(
        host + "/v1/chat/completions",
        data=json.dumps(p).encode(),
        headers={"Content-Type": "application/json"},
    )
    if bar:
        bar.wait(timeout=10)
    t = time.monotonic()

    def elapsed():
        return round(time.monotonic() - t, 3)

    first = visible = finish = None
    ans = ""
    usage = {}
    stats = {}
    count = 0
    try:
        with u.urlopen(req, timeout=320) as res:
            for line in res:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                j = json.loads(line[5:])
                if j.get("error"):
                    raise ValueError(str(j["error"])[:300])
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    stats = j["timings"]
                for c in j.get("choices", []):
                    d = c.get("delta", {})
                    a = d.get("content") or ""
                    b = d.get("reasoning_content") or d.get("reasoning") or ""
                    if (a or b) and first is None:
                        first = elapsed()
                    if a and visible is None:
                        visible = elapsed()
                    ans += a
                    count += len(b)
                    if c.get("finish_reason"):
                        finish = c["finish_reason"]
    except u.HTTPError as e:
        raise RuntimeError(e.read(450)) from e
    return dict(
        elapsed=elapsed(),
        first=first,
        visible=visible,
        finish=finish,
        answer=ans,
        reason_chars=count,
        usage=usage,
        timings=stats,
    )
