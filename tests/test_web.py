from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.app import create_app  # noqa: E402
from app.store import Store  # noqa: E402


def sample(name: str) -> dict:
    return json.loads((ROOT / "samples" / name).read_text(encoding="utf-8"))


@pytest.fixture()
def client(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test",
            "DB_PATH": str(tmp_path / "test.db"),
            "SAMPLE_DIR": str(ROOT / "samples"),
        }
    )
    with app.test_client() as c:
        yield c


def submit_portfolio(client, data: dict, pid: str | None = None, **extra):
    form = {"payload": json.dumps(data, ensure_ascii=False)}
    form.update(extra)
    url = "/portfolios" if pid is None else f"/portfolios/{pid}/edit"
    return client.post(url, data=form)


def evaluate(client, pid: str, root: str, issuer: str, limit_bp: int):
    return client.post(
        f"/portfolios/{pid}/evaluate",
        data={"root": root, "issuer": issuer, "limit_bp": str(limit_bp)},
    )


def portfolio_id_from(location: str) -> str:
    # /portfolios/<pid>/check
    parts = location.rstrip("/").split("/")
    return parts[2]


def test_index_and_samples_render(client):
    response = client.get("/")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "互持样例一" in body

    editor = client.get("/portfolios/new?sample=sample1.json")
    assert editor.status_code == 200
    assert "母基金A" in editor.get_data(as_text=True)


def test_supplement_flow_keeps_original_and_recalculates(client):
    data = sample("sample1.json")
    created = submit_portfolio(client, data)
    assert created.status_code == 302
    pid = portfolio_id_from(created.headers["Location"])

    checked = evaluate(client, pid, "母基金A", "甲公司", 2000)
    assert checked.status_code == 302
    first = client.get(checked.headers["Location"])
    first_body = first.get_data(as_text=True)
    assert "待披露" in first_body
    assert "19.8980%" in first_body  # known 39/196 = 19.8979...%
    assert "未披露基金" in first_body and "封闭互持组" in first_body
    assert "封闭组X-1、封闭组X-2" in first_body
    assert "未披露基金D" in first_body

    # Supplement the undisclosed fund D with 15% / 85%.
    supplemented = json.loads(json.dumps(data))
    target = next(f for f in supplemented["funds"] if f["name"] == "未披露基金D")
    target["disclosed"] = True
    target["holdings"] = [
        {"kind": "issuer", "name": "甲公司", "weight_bp": 1500},
        {"kind": "issuer", "name": "乙公司", "weight_bp": 8500},
    ]
    edit_url = f"/portfolios/{pid}/edit?from_eval={checked.headers['Location'].split('/')[-1]}"
    page = client.get(edit_url)
    assert page.status_code == 200
    recalculated = submit_portfolio(
        client, supplemented, pid=pid,
        **{"from_eval": checked.headers["Location"].split("/")[-1]},
    )
    assert recalculated.status_code == 302
    second = client.get(recalculated.headers["Location"])
    second_body = second.get_data(as_text=True)
    assert "超限" in second_body
    assert "补录前后对比" in second_body
    assert "24.0689%" in second_body  # known 1887/7840 = 24.0688...%

    # Original snapshot is still readable.
    original = client.get(checked.headers["Location"])
    assert original.status_code == 200
    assert "待披露" in original.get_data(as_text=True)
    # The new evaluation links back to the original.
    assert checked.headers["Location"].split("/")[-1] in second_body


def test_sample_prefill_runs_check_after_save(client):
    page = client.get("/portfolios/new?sample=sample1.json")
    html = page.get_data(as_text=True)
    assert 'name="root" value="母基金A"' in html
    data = sample("sample1.json")
    created = submit_portfolio(
        client, data, root="母基金A", issuer="甲公司", limit_bp="2000"
    )
    assert created.status_code == 302
    location = created.headers["Location"]
    assert "/check?" in location
    check_page = client.get(location)
    body = check_page.get_data(as_text=True)
    assert 'value="母基金A" selected' in body
    assert "2000" in body
    # The prefill was one-shot: the editor for another portfolio no longer has it.
    fresh = client.get("/portfolios/new")
    assert 'name="root" value="母基金A"' not in fresh.get_data(as_text=True)


def test_editing_into_existing_name_is_rejected(client):
    first = submit_portfolio(client, sample("sample1.json"))
    pid = portfolio_id_from(first.headers["Location"])
    submit_portfolio(client, sample("sample2.json"))

    clash = sample("sample1.json")
    clash["name"] = "互持样例二（封闭组与精确边界）"
    response = submit_portfolio(client, clash, pid=pid)
    assert response.status_code == 400
    assert "已被另一份组合使用" in response.get_data(as_text=True)


def test_invalid_edit_keeps_previous_result(client):
    data = sample("sample1.json")
    created = submit_portfolio(client, data)
    pid = portfolio_id_from(created.headers["Location"])
    checked = evaluate(client, pid, "母基金A", "甲公司", 2000)
    eid = checked.headers["Location"].split("/")[-1]

    broken = json.loads(json.dumps(data))
    broken["funds"][0]["holdings"][0]["weight_bp"] = 4000  # 母基金A total no longer 10000
    response = submit_portfolio(client, broken, pid=pid, **{"from_eval": eid})
    assert response.status_code == 400
    assert "必须等于 10000" in response.get_data(as_text=True)

    # Nothing was overwritten: the old evaluation and portfolio are intact.
    old = client.get(f"/evaluations/{eid}")
    assert old.status_code == 200
    stored = Store(client.application.config["DB_PATH"]).get_portfolio(pid)
    assert stored["payload"]["funds"][0]["holdings"][0]["weight_bp"] == 5000


def test_limit_validation_and_missing_root(client):
    data = sample("sample2.json")
    created = submit_portfolio(client, data)
    pid = portfolio_id_from(created.headers["Location"])

    response = evaluate(client, pid, "母基金M", "丙公司", 10001)
    assert response.status_code == 400
    assert "0 至 10000" in response.get_data(as_text=True)

    response = client.post(
        f"/portfolios/{pid}/evaluate",
        data={"root": "", "issuer": "丙公司", "limit_bp": "100"},
    )
    assert response.status_code == 400
    assert "请选择母基金" in response.get_data(as_text=True)


def test_sample2_boundary_outcomes(client):
    data = sample("sample2.json")
    created = submit_portfolio(client, data)
    pid = portfolio_id_from(created.headers["Location"])

    pass_resp = evaluate(client, pid, "母基金M", "丙公司", 9500)
    assert "可放行" in client.get(pass_resp.headers["Location"]).get_data(as_text=True)

    over_resp = evaluate(client, pid, "母基金M", "丙公司", 7499)
    assert "超限" in client.get(over_resp.headers["Location"]).get_data(as_text=True)

    pending_resp = evaluate(client, pid, "母基金M", "丙公司", 7500)
    assert "待披露" in client.get(pending_resp.headers["Location"]).get_data(as_text=True)


def test_evaluation_export(client):
    data = sample("sample1.json")
    created = submit_portfolio(client, data)
    pid = portfolio_id_from(created.headers["Location"])
    checked = evaluate(client, pid, "母基金A", "甲公司", 2000)
    eid = checked.headers["Location"].split("/")[-1]
    export = client.get(f"/evaluations/{eid}/export.json")
    assert export.status_code == 200
    payload = json.loads(export.get_data(as_text=True))
    assert payload["result"]["known"]["ratio"] == "39/196"
    names = [f["name"] for f in payload["input"]["funds"]]
    assert "未披露基金D" in names


def test_404s(client):
    assert client.get("/portfolios/nope/check").status_code == 404
    assert client.get("/evaluations/nope").status_code == 404
    assert client.get("/portfolios/../../etc/passwd/check").status_code == 404
