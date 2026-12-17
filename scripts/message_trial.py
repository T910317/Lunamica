"""HT24 trial only. Build synthetic writing requests without sending them."""
from copy import deepcopy

_STYLE = ("你代寫可以直接傳給收件人的短訊。只依使用者提供的事實，保留時間、地點、人物、條件，"
          "有更正就只換掉變動的部分。不加承諾或未確認的結果。用臺灣繁體中文，"
          "遵守指定字數及原句，只給訊息正文。")


def draft(source):
    """Prepend a fixed instruction to the original text turns."""
    fields = {"messages", "model", "stream", "max_tokens", "temperature",
              "seed", "reasoning_effort", "chat_template_kwargs"}
    if (not isinstance(source, dict) or set(source) != fields or
            source["stream"] is not False or source["reasoning_effort"] != "none" or
            source["chat_template_kwargs"] != {"enable_thinking": False} or
            source["chat_template_kwargs"]["enable_thinking"] is not False):
        raise ValueError("expected a non-streaming writing trial without tools or thinking")
    turns = source["messages"]
    if not isinstance(turns, list) or len(turns) not in (1, 3):
        raise ValueError("expected one request with at most one earlier exchange")
    for turn, role in zip(turns, ("user", "assistant", "user")):
        if (not isinstance(turn, dict) or set(turn) != {"role", "content"} or
                turn["role"] != role or not isinstance(turn["content"], str) or
                not turn["content"].strip()):
            raise ValueError("expected alternating plain text turns")
    body = deepcopy(source)
    body["messages"].insert(0, dict(role="system", content=_STYLE))
    return body


def review(source, reply):
    """Ask for one revision, without giving the model any reference answers."""
    body = draft(source)
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("expected a completed draft")
    body["messages"].extend([
        dict(role="assistant", content=reply),
        dict(role="user", content="請對照我原本的話，補回漏掉的事實，刪掉我沒說過的內容。"
             "核對更正、數字、指定原句和字數。若已符合就原樣保留。只回最後要傳的正文。"),
    ])
    return body
