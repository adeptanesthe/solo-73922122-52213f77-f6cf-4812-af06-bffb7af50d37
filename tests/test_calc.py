from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.calc import CalcError, evaluate, portfolio_from_dict  # noqa: E402


def make(raw: dict) -> dict:
    return evaluate(portfolio_from_dict(raw), raw["root"], raw["issuer"], raw["limit_bp"])


def F_bp(value: int) -> Fraction:
    return Fraction(value, 10000)


def fund(name, holdings, disclosed=True):
    return {
        "name": name,
        "disclosed": disclosed,
        "holdings": [
            {"kind": kind, "name": target, "weight_bp": weight}
            for kind, target, weight in holdings
        ],
    }


def test_simple_two_level_lookthrough():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 2500,
        "funds": [
            fund("母", [("fund", "子", 5000), ("issuer", "乙", 5000)]),
            fund("子", [("issuer", "甲", 4000), ("issuer", "乙", 6000)]),
        ],
    }
    result = make(raw)
    # 0.5 * 0.4 = 0.2 = 2000 bp
    assert result["known"]["ratio"] == "1/5"
    assert result["known"]["bp_exact"] == "2000"
    assert result["unknown_total"]["ratio"] == "0"
    assert result["conclusion"] == "PASS"


def test_undisclosed_fund_is_unknown_slice():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 2000,
        "funds": [
            fund("母", [("fund", "缺", 3000), ("issuer", "甲", 3000), ("issuer", "乙", 4000)]),
            fund("缺", [], disclosed=False),
        ],
    }
    result = make(raw)
    assert result["known"]["ratio"] == "3/10"
    assert result["unknown_total"]["ratio"] == "3/10"
    assert result["worst_case"]["ratio"] == "3/5"
    assert result["conclusion"] == "OVER"  # 30% > 20%
    item = result["unknown_items"][0]
    assert item["kind"] == "undisclosed_fund"
    assert item["ratio"] == "3/10"


def test_closed_cycle_is_unknown_but_open_cycle_is_looked_through():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 500,
        "funds": [
            fund("母", [("fund", "开A", 5000), ("fund", "闭X", 3000), ("issuer", "乙", 2000)]),
            fund("开A", [("fund", "开B", 7000), ("issuer", "甲", 1000), ("issuer", "乙", 2000)]),
            fund("开B", [("fund", "开A", 5000), ("issuer", "甲", 2000), ("issuer", "乙", 3000)]),
            fund("闭X", [("fund", "闭Y", 10000)]),
            fund("闭Y", [("fund", "闭X", 10000)]),
        ],
    }
    result = make(raw)
    # Open cycle 开A<->开B is solved exactly; one closed group only.
    assert [i["kind"] for i in result["unknown_items"]] == ["closed_group"]
    closed = result["unknown_items"][0]
    assert closed["ratio"] == "3/10"
    assert set(closed["members"]) == {"闭X", "闭Y"}
    # Exposure must still total 100% exactly.
    assert result["exposure_check"]["ratio"] == "1"
    assert result["conclusion"] == "OVER"


def test_exact_boundary_uses_fractions_not_floats():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 9500,
        "funds": [
            fund("母", [("fund", "子", 5000), ("fund", "闭1", 2000), ("issuer", "甲", 2500), ("issuer", "乙", 500)]),
            fund("子", [("issuer", "甲", 10000)]),
            fund("闭1", [("fund", "闭2", 10000)]),
            fund("闭2", [("fund", "闭1", 10000)]),
        ],
    }
    assert make(raw)["conclusion"] == "PASS"
    raw["limit_bp"] = 7499
    assert make(raw)["conclusion"] == "OVER"
    raw["limit_bp"] = 7500
    assert make(raw)["conclusion"] == "PENDING"


def test_open_cycle_multiplier_exceeds_one_but_total_stays_one():
    a = fund("A", [("fund", "B", 9000), ("issuer", "甲", 1000)])
    b = fund("B", [("fund", "A", 9000), ("issuer", "甲", 1000)])
    raw = {"name": "t", "root": "A", "issuer": "甲", "limit_bp": 5000, "funds": [a, b]}
    result = make(raw)
    p = {row["fund"]: row["p_ratio"] for row in result["multipliers"]}
    assert p["A"] == "100/19"
    assert p["B"] == "90/19"
    assert result["exposure_check"]["ratio"] == "1"
    assert any("超过 100%" in w for w in result["warnings"])


def test_self_holding_is_closed_group():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 5000,
        "funds": [
            fund("母", [("fund", "自", 2000), ("issuer", "甲", 1000), ("issuer", "乙", 7000)]),
            fund("自", [("fund", "自", 10000)]),
        ],
    }
    result = make(raw)
    closed = result["unknown_items"][0]
    assert closed["kind"] == "closed_group"
    assert closed["ratio"] == "1/5"
    assert result["exposure_check"]["ratio"] == "1"


def test_closed_group_with_external_stock_is_open():
    # 组内有对外股票持仓 -> 不算封闭，继续穿透。
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 5000,
        "funds": [
            fund("母", [("fund", "组1", 4000), ("issuer", "甲", 1000), ("issuer", "乙", 5000)]),
            fund("组1", [("fund", "组2", 5000), ("issuer", "甲", 1000), ("issuer", "乙", 4000)]),
            fund("组2", [("fund", "组1", 9000), ("issuer", "乙", 1000)]),
        ],
    }
    result = make(raw)
    assert result["unknown_items"] == []
    assert result["closed_groups"] == []
    assert result["exposure_check"]["ratio"] == "1"


def test_rejects_partial_weights_and_bad_references():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 100,
        "funds": [
            fund("母", [("fund", "不存在", 9000), ("issuer", "甲", 900)]),
        ],
    }
    with pytest.raises(CalcError) as excinfo:
        make(raw)
    joined = "；".join(excinfo.value.errors)
    assert "必须等于 10000" in joined
    assert "不在本组合" in joined


def test_rejects_undisclosed_root_and_unknown_root():
    raw = {
        "name": "t",
        "root": "缺",
        "issuer": "甲",
        "limit_bp": 100,
        "funds": [
            fund("母", [("issuer", "甲", 10000)]),
            fund("缺", [], disclosed=False),
        ],
    }
    with pytest.raises(CalcError) as excinfo:
        make(raw)
    assert "尚未披露" in "；".join(excinfo.value.errors)


def test_rejects_more_than_16_funds():
    funds = [fund(f"F{i}", [("issuer", "甲" if i == 0 else "乙", 10000)]) for i in range(17)]
    raw = {"name": "t", "root": "F0", "issuer": "甲", "limit_bp": 100, "funds": funds}
    with pytest.raises(CalcError) as excinfo:
        make(raw)
    assert "最多只能录入 16 只基金" in "；".join(excinfo.value.errors)


def test_unknown_fund_holding_weights_are_unknown_not_known():
    raw = {
        "name": "t",
        "root": "母",
        "issuer": "甲",
        "limit_bp": 10000,
        "funds": [
            fund("母", [("fund", "缺", 6000), ("issuer", "甲", 4000)]),
            fund("缺", [], disclosed=False),
        ],
    }
    result = make(raw)
    assert result["conclusion"] == "PASS"
    assert result["worst_case"]["ratio"] == "1"
    assert result["known"]["ratio"] == "2/5"


def test_sample_files_are_valid_and_reproducible():
    import json

    for path in sorted((ROOT / "samples").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        first = evaluate(portfolio_from_dict(data), **{
            "root_name": data["check"]["root"],
            "issuer": data["check"]["issuer"],
            "limit_bp": data["check"]["limit_bp"],
        })
        second = evaluate(portfolio_from_dict(data), **{
            "root_name": data["check"]["root"],
            "issuer": data["check"]["issuer"],
            "limit_bp": data["check"]["limit_bp"],
        })
        assert first["conclusion"] == second["conclusion"]
        assert first["known"]["ratio"] == second["known"]["ratio"]
        assert first["exposure_check"]["ratio"] == "1"
