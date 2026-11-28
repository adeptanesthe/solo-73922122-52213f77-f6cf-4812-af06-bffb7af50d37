"""Flask web UI for pre-rebalance issuer concentration checks."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from flask import (
    Flask,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.exceptions import HTTPException

from .calc import (
    CONCLUSION_LABELS,
    CalcError,
    evaluate,
    name_key,
    portfolio_from_dict,
)
from .store import Store, default_db_path, portfolio_hash

DEFAULT_SECRET = "dev-only-change-me"


def _sample_dir() -> Path:
    env = os.environ.get("SAMPLE_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "samples"


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY", DEFAULT_SECRET),
        DB_PATH=default_db_path(),
        SAMPLE_DIR=str(_sample_dir()),
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
    )
    if test_config:
        app.config.update(test_config)

    store = Store(app.config["DB_PATH"])
    app.extensions["store"] = store

    @app.context_processor
    def inject_labels():
        return {"conclusion_labels": CONCLUSION_LABELS}

    # -- helpers ------------------------------------------------------------
    def parse_limit(value: str) -> int:
        text = (value or "").strip()
        if not re.fullmatch(r"[0-9]{1,5}", text):
            raise CalcError(["限额必须为 0 至 10000 之间的整数基点。"])
        number = int(text)
        if number > 10000:
            raise CalcError(["限额必须为 0 至 10000 之间的整数基点。"])
        return number

    def load_portfolio_for_ui(pid: str) -> tuple[dict[str, Any], Any]:
        record = store.get_portfolio(pid)
        if record is None:
            abort(404)
        try:
            portfolio = portfolio_from_dict(record["payload"])
        except CalcError as exc:
            abort(400, description="；".join(exc.errors))
        return record, portfolio

    def issuer_options(portfolio: Any) -> list[str]:
        seen: dict[str, str] = {}
        for fund in portfolio.funds:
            for holding in fund.holdings:
                if holding.kind == "issuer":
                    seen.setdefault(name_key(holding.name), holding.name)
        return sorted(seen.values(), key=name_key)

    def sample_files() -> list[dict[str, str]]:
        directory = Path(app.config["SAMPLE_DIR"])
        if not directory.is_dir():
            return []
        items = []
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            items.append(
                {
                    "file": path.name,
                    "name": str(data.get("name", path.stem)),
                    "description": str(data.get("description", "")),
                }
            )
        return items

    def load_sample(filename: str) -> dict[str, Any]:
        if Path(filename).name != filename or not filename.endswith(".json"):
            abort(404)
        path = Path(app.config["SAMPLE_DIR"]) / filename
        if not path.is_file():
            abort(404)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            abort(500, description="样例文件不是合法 JSON。")

    # -- pages --------------------------------------------------------------
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            portfolios=store.list_portfolios(),
            evaluations=store.list_evaluations()[:10],
            samples=sample_files(),
        )

    @app.get("/portfolios/new")
    def new_portfolio():
        initial = {"name": "", "funds": []}
        suggested: dict[str, Any] = {}
        flash_key = ""
        sample_name = request.args.get("sample")
        if sample_name:
            sample = load_sample(sample_name)
            initial = {
                "name": sample.get("name", ""),
                "funds": sample.get("funds", []),
            }
            suggested = sample.get("check", {}) if isinstance(sample.get("check"), dict) else {}
            if suggested:
                flash_key = uuid.uuid4().hex
                session[flash_key] = {
                    key: str(suggested.get(key, ""))
                    for key in ("root", "issuer", "limit_bp")
                }
        return render_template(
            "editor.html",
            mode="new",
            portfolio_id=None,
            initial=initial,
            suggested=suggested,
            from_eval=None,
            errors=[],
            flash_key=flash_key,
        )

    @app.get("/portfolios/<pid>/edit")
    def edit_portfolio(pid: str):
        record, portfolio = load_portfolio_for_ui(pid)
        from_eval = request.args.get("from_eval") or ""
        suggested: dict[str, Any] = {}
        if from_eval:
            evaluation = store.get_evaluation(from_eval)
            if evaluation is None or evaluation["portfolio_id"] != pid:
                abort(404)
            initial = evaluation["input"]
            suggested = {
                "root": evaluation["result"]["root"],
                "issuer": evaluation["issuer"],
                "limit_bp": evaluation["limit_bp"],
            }
        else:
            initial = record["payload"]
            suggested = {
                "root": request.args.get("root", ""),
                "issuer": request.args.get("issuer", ""),
                "limit_bp": request.args.get("limit_bp", ""),
            }
        return render_template(
            "editor.html",
            mode="edit",
            portfolio_id=pid,
            initial=initial,
            suggested=suggested,
            from_eval=from_eval or None,
            errors=[],
            flash_key="",
        )

    @app.post("/portfolios")
    def create_portfolio():
        return handle_portfolio_submit(None)

    @app.post("/portfolios/<pid>/edit")
    def update_portfolio(pid: str):
        return handle_portfolio_submit(pid)

    def handle_portfolio_submit(pid: str | None):
        payload_text = request.form.get("payload", "")
        from_eval = request.form.get("from_eval") or None
        flash_key = request.form.get("flash_key") or ""
        stashed = {}
        if flash_key:
            value = session.pop(flash_key, None)
            if isinstance(value, dict):
                stashed = value
        suggested = {
            "root": stashed.get("root") or request.form.get("root", ""),
            "issuer": stashed.get("issuer") or request.form.get("issuer", ""),
            "limit_bp": stashed.get("limit_bp") or request.form.get("limit_bp", ""),
        }
        raw: Any = None
        errors: list[str] = []
        try:
            raw = json.loads(payload_text)
        except json.JSONDecodeError:
            errors = ["提交的数据不是合法 JSON，请刷新页面后重试。"]
        if not errors:
            try:
                portfolio = portfolio_from_dict(raw)
            except CalcError as exc:
                errors = exc.errors
                portfolio = None
        else:
            portfolio = None

        if pid is not None and store.get_portfolio(pid) is None:
            abort(404)

        def render_error(message_list: list[str]):
            new_key = ""
            if flash_key:
                new_key = flash_key
                session[new_key] = suggested
            return (
                render_template(
                    "editor.html",
                    mode="edit" if pid else "new",
                    portfolio_id=pid,
                    initial=raw if isinstance(raw, dict) else {"name": "", "funds": []},
                    suggested=suggested,
                    from_eval=from_eval,
                    errors=message_list,
                    flash_key=new_key,
                ),
                400,
            )

        if errors:
            return render_error(errors)
        assert portfolio is not None

        if pid is not None and store.portfolio_name_taken(portfolio.name, pid):
            return render_error(
                [f"组合名称「{portfolio.name}」已被另一份组合使用，请换一个名称。"]
            )
        if pid is None and store.find_portfolio_by_name(portfolio.name) is not None:
            return render_error(
                [
                    f"已存在同名组合「{portfolio.name}」。请回到首页打开它继续编辑，"
                    "或换一个组合名称后保存。"
                ]
            )
        if from_eval and pid is None:
            return render_error(["无法重算：缺少原组合。请从核查结果页进入补录。"])

        if from_eval:
            source = store.get_evaluation(from_eval)
            if source is None or (pid is not None and source["portfolio_id"] != pid):
                return render_error(["待重算的原始核查结果不存在或不属于该组合。"])
            try:
                result = evaluate(
                    portfolio, source["result"]["root"], source["issuer"], source["limit_bp"]
                )
                new_eid = store.record_recalculation(
                    portfolio=portfolio,
                    pid=pid,
                    result=result,
                    previous_id=from_eval,
                )
            except CalcError as exc:
                return render_error(exc.errors)
            except Exception:
                current_app.logger.exception("failed to recalculate")
                return render_error(
                    ["保存或重算失败，请稍后重试；原有核查结果与持仓均未改动。"]
                )
            flash("已按新持仓重算，原核查结果仍可回看。", "success")
            return redirect(url_for("view_evaluation", eid=new_eid))

        try:
            new_pid, _digest = store.save_portfolio(portfolio, pid=pid)
        except KeyError:
            abort(404)
        except ValueError:
            return render_error([f"已存在同名组合「{portfolio.name}」，请换一个名称。"])
        except Exception:
            current_app.logger.exception("failed to save portfolio")
            return render_error(["保存组合失败，请稍后重试；原有核查结果未受影响。"])
        flash("组合已保存。请选择母基金、发行人并填写限额后开始核查。", "success")
        target = url_for("check_portfolio", pid=new_pid)
        if suggested.get("root") and suggested.get("issuer") and suggested.get("limit_bp"):
            target += "?" + urlencode(
                {key: suggested[key] for key in ("root", "issuer", "limit_bp")}
            )
        return redirect(target)

    @app.get("/portfolios/<pid>/check")
    def check_portfolio(pid: str):
        record, portfolio = load_portfolio_for_ui(pid)
        return render_template(
            "check.html",
            record=record,
            portfolio=portfolio,
            issuers=issuer_options(portfolio),
            evaluations=store.list_evaluations(portfolio_id=pid)[:10],
            values={
                "root": request.args.get("root", ""),
                "issuer": request.args.get("issuer", ""),
                "limit_bp": request.args.get("limit_bp", ""),
            },
            errors=[],
        )

    @app.post("/portfolios/<pid>/evaluate")
    def run_evaluation(pid: str):
        record, portfolio = load_portfolio_for_ui(pid)
        values = {
            "root": request.form.get("root", ""),
            "issuer": request.form.get("issuer", ""),
            "limit_bp": request.form.get("limit_bp", ""),
        }
        errors: list[str] = []
        limit_bp: int | None = None
        try:
            limit_bp = parse_limit(values["limit_bp"])
        except CalcError as exc:
            errors.extend(exc.errors)
        if not errors:
            try:
                result = evaluate(portfolio, values["root"], values["issuer"], limit_bp)
            except CalcError as exc:
                errors = exc.errors
        if errors:
            return (
                render_template(
                    "check.html",
                    record=record,
                    portfolio=portfolio,
                    issuers=issuer_options(portfolio),
                    evaluations=store.list_evaluations(portfolio_id=pid)[:10],
                    values=values,
                    errors=errors,
                ),
                400,
            )
        digest = portfolio_hash(portfolio)
        eid = store.save_evaluation(portfolio_id=pid, digest=digest, result=result)
        return redirect(url_for("view_evaluation", eid=eid))

    @app.get("/evaluations/<eid>")
    def view_evaluation(eid: str):
        evaluation = store.get_evaluation(eid)
        if evaluation is None:
            abort(404)
        previous = None
        if evaluation.get("previous_id"):
            previous = store.get_evaluation(evaluation["previous_id"])
        current = store.get_portfolio(evaluation["portfolio_id"])
        current_hash = None
        if current is not None:
            try:
                current_hash = portfolio_hash(portfolio_from_dict(current["payload"]))
            except CalcError:
                current_hash = None
        history = store.list_evaluations(
            portfolio_id=evaluation["portfolio_id"], issuer_key=evaluation["issuer_key"]
        )[:10]
        return render_template(
            "result.html",
            evaluation=evaluation,
            result=evaluation["result"],
            previous=previous,
            history=history,
            portfolio_changed=current_hash is not None
            and current_hash != evaluation["portfolio_hash"],
        )

    @app.get("/evaluations/<eid>/export.json")
    def export_evaluation(eid: str):
        evaluation = store.get_evaluation(eid)
        if evaluation is None:
            abort(404)
        return app.response_class(
            json.dumps(evaluation, ensure_ascii=False, indent=2),
            mimetype="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="evaluation-{eid[:8]}.json"'
            },
        )

    @app.get("/portfolios/<pid>/export.json")
    def export_portfolio(pid: str):
        record = store.get_portfolio(pid)
        if record is None:
            abort(404)
        return app.response_class(
            json.dumps(record["payload"], ensure_ascii=False, indent=2),
            mimetype="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="portfolio-{pid[:8]}.json"'
            },
        )

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.errorhandler(404)
    def not_found(error):
        return render_template("error.html", code=404, message="页面或记录不存在。"), 404

    @app.errorhandler(400)
    def bad_request(error):
        message = getattr(error, "description", "请求无法处理。")
        return render_template("error.html", code=400, message=message), 400

    @app.errorhandler(HTTPException)
    def http_error(error):
        return (
            render_template(
                "error.html", code=error.code or 500, message=error.description or "请求失败。"
            ),
            error.code or 500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    # Development only; docker compose runs gunicorn instead.
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
