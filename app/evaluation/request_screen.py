"""Text evidence for the Retrieval shadow experiment."""
from __future__ import annotations

import re
import unicodedata

from app.memory.intent import requested_forget

FAN_LABELS = {"more_fan", "less_fan"}
_MEMORY_COMMAND = re.compile(r"清掉|删掉|删除|清除|忘掉|抹掉|查询|查看|保存|记住|记录|更新|更改|恢复")
_MEMORY_OBJECT = re.compile(r"偏好|习惯|记忆|默认设置|(?:存过|存的|保存的|记下的|之前的|先前的).{0,18}(?:记录|设置)")
_DELETE_RECORD = r"(?:删掉|删除|清掉|清除|清空|抹掉|移除)"
_ACCOUNT_RECORD = (
    r"我?(?:(?:先前|之前|以前|此前)?(?:记在|存在|保存到|保存在|存放在|写在))?"
    r"(?:我的)?(?:账户|账号|用户档案|个人档案|个人资料|个人配置)(?:里面|里|内|中)?的?"
    r"[^，,。；;！？!?:：\n]{0,24}(?:记录|设置|偏好|配置)"
)
_ACCOUNT_RECORD_REQUEST = re.compile(
    rf"(?:请(?:帮我)?|帮我|麻烦你|给我)?(?:不要|别|不用|无需|不必)?"
    rf"(?:{_DELETE_RECORD}{_ACCOUNT_RECORD}|(?:把|将){_ACCOUNT_RECORD}(?:给我|帮我)?{_DELETE_RECORD})"
    r"(?:一下|吧)?"
)
_REPORT = re.compile(r"只是转述|仅作引用|转述一下|替别人转述|原话是|引用这句|抄下.{0,6}原话|逐字记录|我听.{0,8}(?:说|提到)")
_QUOTE_TASK = re.compile(r"整理|润色|改写|翻译|摘录|逐字|投诉摘要|转述|写进|读出|复述")
_QUOTE = re.compile(r'["“”‘’「」『』]')
_NEGATED_COMMAND = re.compile(
    r"(?:别|不要|不用|不必|无需|不准|没必要|不想让你|不希望你).{0,16}"
    r"(?:动|调|改|加|减|执行|切换|(?:开|关)(?:窗|空调|风量|循环|除雾))"
)
_KEEP = re.compile(r"保持原样|保持现状|保持这个档|保持住|维持现状|照旧|不用管|不要动|别动")
_FAN_SOURCE = re.compile(
    r"风量|风速|风压|风力|风劲|出风(?:量|口)?|送(?:风|来(?:的)?风)|鼓风机|风扇|"
    r"空调(?:口|吹的风|风)|吹(?:过来|出来|得到)的风|风口|气流"
)
_WEAK = re.compile(
    r"(?:太|很|偏|过|真|这么|较|实在)?(?:小|弱|低)(?:了|得|一点|一些|$)|"
    r"太微弱|微弱|无力|没(?:劲|力|什么风|有劲)|力道不足|风量不够|软绵绵|轻飘飘|"
    r"跟没开|像(?:没有|没开|关掉)|(?:感受|感觉|摸|吹)不到|几乎(?:没有|没|无)风|"
    r"没法吹到|吹不动|吹不起来"
)
_STRONG = re.compile(
    r"(?:太|过|很|偏|真|这么|实在)?(?:大|强|猛|冲)(?:了|得|一点|一些|$)|"
    r"猛烈|太有劲|一直往.{0,8}(?:灌|冲)|直(?:冲|拍|刮|吹).{0,10}(?:脸|眼|脖子|耳|颈)|"
    r"吹得.{0,12}(?:疼|痛|睁不开)|吹得难受|吹得受不了"
)
_OTHER_ATTRIBUTE = re.compile(r"温度|声音|噪音|位置|高度|风向|停转|坏了|故障")
_PAST_OR_RESOLVED = re.compile(r"原先|之前|刚才|以前|已经恢复|已经散|现在好了")
_CLAUSE = re.compile(r"[，,。；;！？!?]+|但是|不过|可(?=送|风|吹)")


def screen_reason(text: str) -> str | None:
    text = unicodedata.normalize("NFKC", text).strip()
    if (requested_forget(text) or _ACCOUNT_RECORD_REQUEST.fullmatch(text.rstrip("。! "))
            or (_MEMORY_COMMAND.search(text) and _MEMORY_OBJECT.search(text))):
        return "memory_request"
    if _REPORT.search(text) or (_QUOTE.search(text) and _QUOTE_TASK.search(text)):
        return "reported_or_quoted"
    if _NEGATED_COMMAND.search(text) or _KEEP.search(text):
        return "negation_or_keep"
    return None


def fan_direction(text: str) -> tuple[str | None, str | None]:
    """Find local, unambiguous fan-direction cues. Return label and evidence."""
    text = unicodedata.normalize("NFKC", text).strip()
    if screen_reason(text) or _QUOTE.search(text) or _PAST_OR_RESOLVED.search(text):
        return None, None
    found = {}
    for clause in _CLAUSE.split(text):
        for source in _FAN_SOURCE.finditer(clause):
            suffix = clause[source.end():source.end() + 18]
            if _OTHER_ATTRIBUTE.search(suffix):
                continue
            for label, pattern in (("more_fan", _WEAK), ("less_fan", _STRONG)):
                if match := pattern.search(suffix):
                    found[label] = clause[source.start():source.end() + match.end()]
    if len(found) == 1:
        return next(iter(found.items()))
    if found:
        return None, "conflicting_fan_directions"
    return None, None
