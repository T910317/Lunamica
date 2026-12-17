"""Opt-in for a Taiwan Chinese reply menu. Do not apply to general chat or tools."""
from copy import deepcopy
import json
import re
import unicodedata

# Conservative indicators for Taiwan prose, not a complete script detector.
_SIMPLIFIED = frozenset(
    "万与专业东丢两严丧个为丽举义乐习乡书买产亲亿仅从们众优会传伤体侣储党兰关养内册写农决"
    "况凉减击则刚创删别劝办务动区医华协单卖卫却厂历压县双发变叙叶号叹听启员团园围国图圣场"
    "坏块坠墙声处备头夹奖奥妆妈娇孙学实审宽对导将尘尝尽层岁师帐带帧帮广庆库应庞开异张弥强"
    "归当录彻径忆忧怀态总恶惊惧惩惯愤戏户执扩扫扬抛护报担拟拥拦择挡挤挥损换据携摆摇数斋断"
    "无旧时显术机杀杂权来杨极构标树样档桥梦检楼横欢欧气汇汉汤泪泽洁浅浊测济浏润温湾湿滚满"
    "滨滩灭灯灵点炼烟烦烧热爱爷状独玛环现电画疗监盖盘确礼离种积称稳笔签简类紧红约级纯纳纷"
    "纸纽线练组细织终经结绘给络绝统继绩绪续维绿缀编缘缩缴网罗罚职联聪肃脑脸艳艺节荣荧药营"
    "蓝虑虽补装见观规视览觉计订认讨让训议讯记讲讶许论设访证评识诉词译试诗诚话诞询该详语误"
    "说请读课谁调谅谈谐谢谣谨贝财责败账货质购费资赌赏赖赞赠赢赶跃踪车转轮软轻载较辆辈输辖"
    "边达迁过迈运还这进远连迟适选递遥邮邻释鉴针钟钥钱铁铃铜银链销锁锅锋错键镇镜长门闭问闲"
    "间闹闻阅阈队阳阴阵阶际陈险随隐难韵页顶项顺须顾预领颈频颗题颜额风飞饭饮饿馆马驱驶驾验"
    "鱼鲜鸟鸡鸣麦黄齐齿龄龙"
)

_TASK = ('請以玩家自己的第一人稱直接接話，用臺灣繁體中文提出三個不同的回應。'
         '請回答對方剛說的話，不要稱呼自己的名字，不加寒暄。不可假設尚未發生的事件。'
         '每行一句，不超過六十字。只寫三行，不要編號、引號、標題、角色標籤、狀態欄或其他說明。')
_RETRY = ('現在只回覆三行。玩家可以如何回應對方？用我來自稱，省去人名，繁體中文，每一行只寫一種不同的說法，不加編號。'
          '換個說法，不複誦英文、代碼、編號或專有名詞。用「那個」、「這裡」等中文指稱。只寫玩家自己能說的三句回應，逐行列出，不代替對方解釋或做決定。')
_ROLE = ('你的任務是替玩家本人寫三句不同的候選台詞。玩家是讀者自己，'
         '前一則助理發言來自對方。三句分別表達不同的態度。絕對不要直呼玩家的名字。')


def make_prompt(body, *, retry=False, prefix=''):
    """Call only after verifying the action at the application boundary."""
    if (body.get('stream') is not False or
            any(k in body for k in ('tools', 'tool_choice', 'response_format', 'functions'))):
        raise ValueError('only for plain non-streaming reply menus')
    messages = body['messages']
    if (not isinstance(messages, list) or len(messages) < 2 or
            any(not isinstance(m, dict) or set(m) != {'role', 'content'} for m in messages) or
            messages[0]['role'] != 'system' or
            any(m['role'] not in ('user','assistant') for m in messages[1:]) or
            messages[-1]['role'] != 'user' or
            any(not isinstance(m.get('content'), str) for m in messages)):
        raise ValueError('expected a text conversation')
    instructions = {'role': 'system', 'content': prefix + _ROLE}
    ask = {'role': 'user', 'content': _RETRY if retry else _TASK}
    other = {k: deepcopy(v) for k, v in body.items() if k != 'messages'}
    middle = [item.copy() for item in messages[1:-1]]
    return dict(other, messages=[instructions, *middle, ask],
                temperature=0 if retry else 0.45, lunamica_prose={'latin_penalty': 6})


def encode_lines(text, *, speaker=''):
    """Accept three usable phrases together, never extract a partial menu."""
    if not isinstance(text, str):
        raise ValueError('missing reply')
    text = text.replace('\r\n', '\n')
    if any(ch != '\n' and (unicodedata.category(ch)[0] in 'CM' or
                           ch in '\u2028\u2029\ufffd\u2800') for ch in text):
        raise ValueError('unexpected character')
    rows = [line.strip() for line in text.split('\n') if line.strip()]
    canonical = [''.join(c for c in unicodedata.normalize('NFKC', row)
                         if not c.isspace() and not unicodedata.category(c).startswith('P'))
                 for row in rows]
    if len(rows) != 3 or len(set(canonical)) != 3:
        raise ValueError('expected three distinct lines')
    for row in rows:
        normalized = unicodedata.normalize('NFKC', row)
        if (len(row) > 60 or '<' in row or '\\' in row or
                re.match(r'^(?:[-*•]|[①-⑳])', row) or
                re.match(r'^(?:\d+[、.)]|\([\d一二三]+\)|[一二三][、.])', normalized)):
            raise ValueError('invalid option')
        if (len(speaker) > 1 and
                re.search(r'(?:^|[，。「、！]|名字|你好|謝謝|嗨|我叫)' + re.escape(speaker),row)):
            raise ValueError('unexpected speaker label')
        if _SIMPLIFIED.intersection(row) or re.search('怎么|这么|什么|哪里|这里|那里', row):
            raise ValueError('unexpected spelling')
        if not any('CJK UNIFIED IDEOGRAPH' in unicodedata.name(ch, '') for ch in row):
            raise ValueError('missing Chinese text')
        for ch in row:
            if ch.isalpha() and not unicodedata.name(ch, '').startswith(('CJK ', 'BOPOMOFO ')):
                raise ValueError('unexpected script')
    return json.dumps(rows, ensure_ascii=False)
