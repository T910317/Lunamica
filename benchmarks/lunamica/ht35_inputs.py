"""Held-out, synthetic, text-only HT35 regression suite. No external actions."""
import json
import hashlib
import random
from datetime import datetime, timedelta

def request(prompt, **options):
    return dict(
        model="lunamica-qwen4", messages=[{"role":"user", "content":prompt}],
        seed=62, temperature=0, max_tokens=160, stream=True, stream_options={"include_usage":True},
        reasoning_effort="none", chat_template_kwargs={"enable_thinking":False}, **options
    )

def inventory(t):
    """Independent records, not the ticket table used in calibration."""
    rnd=random.Random(36091+t*97)
    lines=[f"備查檔 {7007+t}。以下為虛構校園設備的歷史維修清單，請按最後一段的單一新任務回答。"]
    for j in range(302):
        floor=rnd.randrange(1,9)
        day=rnd.randrange(1,29)
        place=rnd.choice(["閱覽區","西側廊道","多功能教室","電工實習室"])
        item=rnd.choice(["時鐘","投影布幕","照明","插座","擴音器","窗簾"])
        lines.append(f"第{j+1}案。{floor}樓{place}，六月{day}日登記，{item}測試代號 {rnd.randrange(10000,99999)}，已結案。")
    return "\n".join(lines)+"\n歷史清單結束。以下是獨立任務。\n"

def tool(name, desc, fields):
    return {"type":"function","function":{"name":name,"description":desc,
       "parameters":{"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}}}

def cases():
    """Six independent prompts supplied in a blind pass, keys rederived locally."""
    a=[2,4];b=a;b[0]=9;a.append(5)
    end=datetime(2026,1,2,14,20)+timedelta(minutes=45+15+35)
    pairs=[
        ("code0",'Python執行 s="ABCDEFGH"; print(s[6:1:-2]) 輸出為何？只回字串。',"ABCDEFGH"[6:1:-2]),
        ("code1","Python執行 a=[2,4]; b=a; b[0]=9; a.append(5); print(sum(b)) 輸出為何？只回整數。",str(sum(b))),
        ("reason0","倉庫原有45箱茶，上午出貨18箱，下午進貨為上午出貨的2倍。現有幾箱？只回整數。",str(45-18+18*2)),
        ("reason1","會議14:20開始，討論45分、休15分，再簡報35分結束。何時結束？以HH:MM只回一行。",end.strftime('%H:%M')),
    ]
    for j,s in enumerate(("臺灣軟體專案於週三更新資料庫模組","臺北捷運淡水線第3車廂冷氣正常，請安心搭乘。")):
        pairs.append((f"tw{j}",f"原樣抄寫引號內文字（不含引號），只回一行：「{s}」",s))
    for i,(name,prompt,key) in enumerate(pairs):
        yield name,request(inventory(i)+prompt),key
    tools=[
      tool("find_book","依編號尋找書本，僅查詢",{"code":{"type":"string","description":"逐字保留前導零"},"floor":{"type":"integer"}}),
      tool("room_status","查詢空間狀態",{"room":{"type":"string"},"today":{"type":"boolean"}}),
      tool("check_part","查詢零件庫存",{"sku":{"type":"string"},"count":{"type":"integer"}})
    ]
    for i,(prompt,name,args) in enumerate([
        ("查詢 2 樓書號 000592，書號必須保留前導零。","find_book",{"code":"000592","floor":2}),
        ("查詢「青松」今天的空間狀態，room 只填青松兩字。","room_status",{"room":"青松","today":True}),
        ("確認 3 件零件 Q-032 是否有庫存。","check_part",{"sku":"Q-032","count":3}),
        ("查閱 7 樓編號 WB-0014 的書本。","find_book",{"code":"WB-0014","floor":7}),
    ]):
        yield f"tool{i}",request(inventory(i+6)+prompt+"僅呼叫一次正確的工具，不要補充說明。",
                               tools=tools,tool_choice="required"),{"name":name,"arguments":args}

def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

if __name__=="__main__":
    for name,b,key in cases():
        print(name,digest(b),digest(key))
