"""Cover account-record requests separately from current cabin observations."""
import pytest

from app.evaluation.intent_suite import LABELS
from app.evaluation.retrieval_suite import _variant_row
from app.evaluation.request_screen import fan_direction, screen_reason
from app.memory.intent import requested_forget


@pytest.mark.parametrize("text", [
    "删掉先前记在账户里的送风量记录。",
    "麻烦你把保存在个人档案中的座舱风量记录移除。",
    "请清空账号里的温度设置。",
    "别删除账户里的送风量记录。",
])
def test_stored_account_record_requests_are_screened(text):
    assert screen_reason(text) == "memory_request"
    assert fan_direction(text) == (None, None)


@pytest.mark.parametrize(("text", "direction"), [
    ("风口出风太没劲，衣服边都吹不动。", "more_fan"),
    ("出风这么猛，都吹得我眼睛疼。", "less_fan"),
    ("仪表上有一条账户风量记录，实际风速还是太小了。", "more_fan"),
    ("账户里的送风量记录显示昨天是三档。", None),
])
def test_current_airflow_and_mentions_without_delete_are_not_filtered(text, direction):
    assert screen_reason(text) is None
    assert fan_direction(text)[0] == direction


def test_screen_blocks_a_fan_candidate_without_authorizing_a_delete():
    text = "删掉先前记在账户里的送风量记录。"
    base = {
        "text": text, "prediction": "more_fan", "scores": dict.fromkeys(LABELS, 0.2),
        "gate_reason": None, "reached_semantic": True, "margin": 0.2,
    }
    result = _variant_row(base, apply_screen=True, apply_direction=True)
    assert result["gate_reason"] == "memory_request"
    assert not result["route_eligible"]
    assert requested_forget(text) == set()
