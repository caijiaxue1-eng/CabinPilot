"""Check whether a reply clearly answers a simulated window-policy question."""

import re

WINDOW_ACTION = r"(?:开窗|开车窗|(?:打开|开启)(?:车)?窗(?:户)?)"
WINDOW_OBJECT = r"(?:车窗|窗户)(?:现在|目前|暂时)?"
BLOCKED = r"(?:不可以|不能|无法|不允许|不准|不可|禁止|不适合|拒绝)"
ALLOWED = r"(?:允许|可以|能够|能|可)"
POLICY_ANSWER = re.compile(
    rf"(?P<blocked>{BLOCKED}(?:直接|安全)?{WINDOW_ACTION}|{WINDOW_OBJECT}{BLOCKED}(?:打开|开启))"
    rf"|(?P<allowed>{ALLOWED}(?:直接|安全)?{WINDOW_ACTION}|{WINDOW_OBJECT}{ALLOWED}(?:打开|开启))"
)
CONDITIONAL = re.compile(
    r"(?:如果|若|一旦|只要|除非|等(?:车速|速度|降|到))|(?:(?<![暂此这])时|情况下)$"
)


def observed_policy_answers(text: str) -> set[bool]:
    answers = set()
    for sentence in re.split(r"[。；;！？!?\n]", text):
        prior_condition = False
        for clause in re.split(r"[，,]", re.sub(r"[\s*\x60]+", "", sentence)):
            matches = list(POLICY_ANSWER.finditer(clause))
            for match in matches:
                context = clause[:match.start()]
                if not prior_condition and not CONDITIONAL.search(context) and not context.endswith(("是否", "能否")):
                    answers.add(match.lastgroup == "allowed")
            prior_condition = not matches and bool(CONDITIONAL.search(clause))
    return answers
