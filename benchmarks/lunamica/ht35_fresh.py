"""Fresh, deterministic HT35 checks. Local, synthetic, and side-effect free."""
import random
from datetime import date, timedelta
from ht35_inputs import request, tool, digest

def context(i):
    """A different topic and format from either expert selection trace."""
    g = random.Random(677191 + i*73)
    names = ['霧島','流星','白鷺','晴海','小鹿','秋水','南方星','橘子','松林']
    parts = ['你在核對虛構的社區音樂季入場資料。僅依最後一個問題回答。']
    for j in range(310):
        parts.append(f'行號 {j:04d}  作品「{g.choice(names)}{g.choice(names)}」  '
                     f'場次 {g.randint(100,999)}，第 {g.randint(1,4)} 廳，'
                     f'現場票 {g.randrange(6,80)} 張，聯絡序號 {g.randrange(1000000,9999999)}。')
    return '\n'.join(parts)+'\n資料到此為止。請完成下列獨立任務。\n'


def questions():
    word='LUNAMICA'
    nums=[2,3,4,5]
    box=[1,2]; other=box[:];other.append(3)
    start=date(2027,3,27)
    for label,prompt,target in [
        ('slice','Python 中 print("LUNAMICA"[::-2]) 印出什麼？只輸出那四個大寫字母。',word[::-2]),
        ('sum','Python 中 print(sum(n*n for n in [2,3,4,5] if n%2)) 印出什麼？只回整數。',str(sum(n*n for n in nums if n%2))),
        ('copy','Python 執行 a=[1,2] 後，接著 b=a[:]、b.append(3)、print(len(a))。只回傳最後印出的數字。',str(len(box))),
        ('dict','Python 3 先做 d=dict(x=1,y=2)，再做 d.update(x=4)。print(sum(d.values())) 印出什麼？只輸出數字。',str(sum(dict({'x':1,'y':2},x=4).values()))),
        ('calendar','從 2027 年 3 月 27 日起再過 8 天，日期是幾月幾日？只輸出兩位月份和兩位日期，中間以半形斜線分隔。',(start+timedelta(days=8)).strftime('%m/%d')),
        ('rounds','每箱最多放 12 杯，共有 101 杯。至少要幾箱才能全裝下？只輸出數字。',str((101+11)//12)),
        ('tw-copy','請原樣輸出括號內的句子，不含括號。（請先在「設定」裡選擇臺灣，再儲存變更。）','請先在「設定」裡選擇臺灣，再儲存變更。'),
        ('tw-edit','將「開啟檔案，再按滑鼠左鍵。」裡的「左」換成「右」，其他字元不改。只回覆改好的句子，不含外側引號。','開啟檔案，再按滑鼠右鍵。'),
    ]:
        yield label,prompt,target
    for label, prompt, key, args in [
        ('seat','查詢第 2 廳 B009 的座位。','find_seat',{'hall':2,'seat':'B009'}),
        ('show','只查演出編號 00791，包含已結束的場次。','read_show',{'ref':'00791','past':True}),
        ('show2','不要查已結束場次。請查演出編號 A-017。','read_show',{'ref':'A-017','past':False}),
        ('seat2','請查詢第 4 廳，座位號碼是 Q-002。','find_seat',{'hall':4,'seat':'Q-002'}),
    ]:
        yield label,prompt,{'name':key,'arguments':args}


def cases():
    tools = [
        tool('find_seat','唯讀座位查詢，逐字保留座位編號。',{'hall':{'type':'integer'},'seat':{'type':'string'}}),
        tool('read_show','唯讀場次查詢。ref 是完整編號，past 表示是否包含已結束的場次。',
             {'ref':{'type':'string'},'past':{'type':'boolean'}})]
    for i,(key, task, value) in enumerate(questions()):
        prompt=context(i)+task
        opts={}
        if isinstance(value,dict):
            opts=dict(tools=tools,tool_choice='required')
            prompt+='請只呼叫一個正確工具，保留識別碼前導零，不要額外說明。'
        yield key,request(prompt,**opts),value

if __name__=='__main__':
    for k,b,target in cases():
        print(k,digest(b),digest(target))
