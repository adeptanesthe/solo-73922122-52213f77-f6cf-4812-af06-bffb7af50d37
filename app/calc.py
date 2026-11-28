"""Exact look-through calculation for a synthetic fund-of-fund portfolio.

All weights and limits are integer basis points (bp).  Every decision is made
with ``fractions.Fraction``; floats are used only for rounded display strings.

Model
-----
* At most 16 funds.  A disclosed fund's holdings sum to exactly 10000 bp.
* A temporarily undisclosed fund has no holdings; its whole weight is unknown.
* The disclosed-fund graph is split into strongly connected components
  (mutual-holding groups).  A component is *open* when at least one of its
  funds holds something outside the component; look-through continues through
  it.  A component with no outside holding is *closed*; weight entering it is
  unknown and reported as one closed interholding group.
* Ownership multipliers p satisfy ``p = e_root + W^T p`` over open funds, where
  ``W[f][g]`` is the weight of fund g inside fund f.  Solving exactly also
  handles open cycles (p may exceed 1 for an intermediate fund, while final
  external exposures still total exactly 1).
* Known exposure to the issuer is ``sum(p[f] * issuer_weight[f])``.  Unknown
  exposure is the sum of entries into undisclosed funds and closed groups.
  Everything else held is known exposure to other issuers.

Decision
--------
known > limit                              -> OVER
known <= limit and known + unknown <= limit -> PASS
otherwise                                  -> PENDING
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
from typing import Any, Iterable

MAX_FUNDS = 16
MAX_HOLDINGS_PER_FUND = 200
MAX_TOTAL_HOLDINGS = 2000
MAX_NAME_LEN = 80

KIND_ISSUER = "issuer"
KIND_FUND = "fund"

OVER = "OVER"
PASS = "PASS"
PENDING = "PENDING"

CONCLUSION_LABELS = {
    OVER: "超限",
    PASS: "可放行",
    PENDING: "待披露",
}


class CalcError(Exception):
    """Validation failure; carries human-readable messages for the UI."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("；".join(self.errors))


@dataclass(frozen=True)
class Holding:
    kind: str
    name: str
    weight_bp: int


@dataclass(frozen=True)
class Fund:
    name: str
    disclosed: bool
    holdings: tuple[Holding, ...] = ()


@dataclass(frozen=True)
class Portfolio:
    name: str
    funds: tuple[Fund, ...]


# ---------------------------------------------------------------------------
# Parsing and validation
# ---------------------------------------------------------------------------

def clean_text(value: str) -> str:
    return " ".join(str(value).split())


def name_key(value: str) -> str:
    return clean_text(value).casefold()


def _parse_weight(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("+"):
            text = text[1:]
        if text.isdigit() and text:
            return int(text)
    return None


def portfolio_from_dict(raw: Any) -> Portfolio:
    """Build a Portfolio from untrusted form/JSON data.

    Structural problems are collected so the editor can show several errors at
    once.  Semantic checks (sums, references, limits) happen in validate().
    """
    errors: list[str] = []
    if not isinstance(raw, dict):
        raise CalcError(["提交的数据格式不正确，应为 JSON 对象。"])

    raw_funds = raw.get("funds")
    if not isinstance(raw_funds, list):
        raise CalcError(["提交的数据缺少 funds 数组。"])

    funds: list[Fund] = []
    for i, rf in enumerate(raw_funds, start=1):
        label = f"第 {i} 只基金"
        if not isinstance(rf, dict):
            errors.append(f"{label}：格式不正确。")
            continue
        name = clean_text(rf.get("name", "")) if isinstance(rf.get("name", ""), str) else ""
        if name:
            label = f"基金「{name}」"
        disclosed_raw = rf.get("disclosed", True)
        if isinstance(disclosed_raw, bool):
            disclosed = disclosed_raw
        elif isinstance(disclosed_raw, str) and disclosed_raw.lower() in ("true", "false"):
            disclosed = disclosed_raw.lower() == "true"
        elif isinstance(disclosed_raw, int) and disclosed_raw in (0, 1):
            disclosed = bool(disclosed_raw)
        else:
            disclosed = None  # type: ignore[assignment]
            errors.append(f"{label}：披露状态无法识别。")

        raw_holdings = rf.get("holdings", [])
        if not isinstance(raw_holdings, list):
            errors.append(f"{label}：持仓列表格式不正确。")
            raw_holdings = []

        holdings: list[Holding] = []
        for j, rh in enumerate(raw_holdings, start=1):
            hlabel = f"{label} 的第 {j} 笔持仓"
            if not isinstance(rh, dict):
                errors.append(f"{hlabel}：格式不正确。")
                continue
            kind = rh.get("kind")
            if kind not in (KIND_ISSUER, KIND_FUND):
                errors.append(f"{hlabel}：类型必须为发行人（issuer）或基金（fund）。")
                continue
            target = rh.get("name", "")
            target = clean_text(target) if isinstance(target, str) else ""
            if not target:
                errors.append(f"{hlabel}：请填写股票发行人或所持基金名称。")
                continue
            weight = _parse_weight(rh.get("weight_bp"))
            if weight is None:
                errors.append(f"{hlabel}：权重必须为整数基点。")
                continue
            holdings.append(Holding(kind=kind, name=target, weight_bp=weight))
        funds.append(Fund(name=name, disclosed=bool(disclosed), holdings=tuple(holdings)))

    portfolio_name = raw.get("name", "")
    portfolio_name = clean_text(portfolio_name) if isinstance(portfolio_name, str) else ""
    portfolio = Portfolio(name=portfolio_name, funds=tuple(funds))
    errors.extend(validate_portfolio(portfolio, require_name=True))
    if errors:
        raise CalcError(errors)
    return portfolio


def validate_portfolio(portfolio: Portfolio, *, require_name: bool = False) -> list[str]:
    errors: list[str] = []
    if require_name and not portfolio.name:
        errors.append("请填写组合名称。")
    if len(portfolio.name) > MAX_NAME_LEN:
        errors.append(f"组合名称不能超过 {MAX_NAME_LEN} 个字符。")
    if not portfolio.funds:
        errors.append("请至少录入 1 只基金。")
    if len(portfolio.funds) > MAX_FUNDS:
        errors.append(f"最多只能录入 {MAX_FUNDS} 只基金，当前为 {len(portfolio.funds)} 只。")

    keys: dict[str, Fund] = {}
    total_holdings = 0
    for i, fund in enumerate(portfolio.funds, start=1):
        if not fund.name:
            errors.append(f"第 {i} 只基金：名称不能为空。")
            continue
        if len(fund.name) > MAX_NAME_LEN:
            errors.append(f"基金「{fund.name}」：名称不能超过 {MAX_NAME_LEN} 个字符。")
        key = name_key(fund.name)
        if key in keys:
            errors.append(f"基金名称「{fund.name}」重复（名称不区分大小写）。")
        else:
            keys[key] = fund

    for fund in portfolio.funds:
        if not fund.name:
            continue
        if not fund.disclosed:
            if fund.holdings:
                errors.append(f"未披露基金「{fund.name}」不应录入持仓；待披露基金的权重整体按未知处理。")
            continue
        if not fund.holdings:
            errors.append(f"已披露基金「{fund.name}」没有持仓；请录入持仓或标记为暂缺披露。")
            continue
        if len(fund.holdings) > MAX_HOLDINGS_PER_FUND:
            errors.append(
                f"基金「{fund.name}」的持仓笔数超过上限 {MAX_HOLDINGS_PER_FUND}。"
            )
        total_holdings += len(fund.holdings)
        total = 0
        for j, holding in enumerate(fund.holdings, start=1):
            label = f"基金「{fund.name}」第 {j} 笔持仓"
            if holding.weight_bp < 0:
                errors.append(f"{label}：权重不能为负数。")
            elif holding.weight_bp == 0:
                errors.append(f"{label}：权重必须大于 0 bp。")
            elif holding.weight_bp > 10000:
                errors.append(f"{label}：单笔权重不能超过 10000 bp。")
            total += holding.weight_bp
            if holding.kind == KIND_FUND:
                target_key = name_key(holding.name)
                if target_key not in keys:
                    errors.append(
                        f"{label}：所持基金「{holding.name}」不在本组合的基金列表中。"
                    )
        if total != 10000:
            errors.append(
                f"已披露基金「{fund.name}」的持仓权重合计为 {total} bp，必须等于 10000 bp。"
            )
    if total_holdings > MAX_TOTAL_HOLDINGS:
        errors.append(f"全部持仓笔数超过上限 {MAX_TOTAL_HOLDINGS}。")
    return errors


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def _find_fund(portfolio: Portfolio, key: str) -> Fund | None:
    for fund in portfolio.funds:
        if name_key(fund.name) == key:
            return fund
    return None


def _disclosed_graph(portfolio: Portfolio) -> dict[str, set[str]]:
    by_key = {name_key(f.name): f for f in portfolio.funds if f.name}
    graph: dict[str, set[str]] = {}
    for key, fund in by_key.items():
        if not fund.disclosed:
            continue
        graph[key] = set()
        for holding in fund.holdings:
            if holding.kind != KIND_FUND:
                continue
            target = by_key.get(name_key(holding.name))
            if target is not None and target.disclosed:
                graph[key].add(name_key(target.name))
    return graph


def _reachable(graph: dict[str, set[str]], root: str) -> set[str]:
    seen = {root}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for nxt in graph.get(node, ()):  # type: ignore[union-attr]
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def _strongly_connected(nodes: set[str], graph: dict[str, set[str]]) -> list[list[str]]:
    """Tarjan SCC (iterative-safe for our tiny graph, recursion is fine here)."""
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    components: list[list[str]] = []

    def visit(v: str) -> None:
        nonlocal index
        indices[v] = low[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w not in indices:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            components.append(sorted(comp))

    for v in sorted(nodes):
        if v not in indices:
            visit(v)
    return components


def _solve_linear(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Gaussian elimination with exact arithmetic."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            raise CalcError(["内部求解失败：互持权重方程无唯一解，请检查持仓数据。"])
        a[col], a[pivot] = a[pivot], a[col]
        pv = a[col][col]
        a[col] = [x / pv for x in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                factor = a[r][col]
                a[r] = [x - factor * y for x, y in zip(a[r], a[col])]
    return [a[i][-1] for i in range(n)]


# ---------------------------------------------------------------------------
# Display formatting (rounding only; never used for decisions)
# ---------------------------------------------------------------------------

def _decimal_of(value: Fraction, places: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 60
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return dec.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def frac_str(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def bp_exact(value: Fraction) -> str:
    return frac_str(value * 10000)


def fmt_bp(value: Fraction, places: int = 2) -> str:
    return f"{_decimal_of(value * 10000, places):,.{places}f}"


def fmt_pct(value: Fraction, places: int = 4) -> str:
    return f"{_decimal_of(value * 100, places):.{places}f}%"


def fmt_ratio(value: Fraction, places: int = 8) -> str:
    return f"{_decimal_of(value, places):.{places}f}"


def _ratio_block(value: Fraction, bp_places: int = 2, pct_places: int = 4) -> dict[str, str]:
    return {
        "ratio": frac_str(value),
        "bp": fmt_bp(value, bp_places),
        "bp_exact": bp_exact(value),
        "pct": fmt_pct(value, pct_places),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    portfolio: Portfolio,
    root_name: str,
    issuer: str,
    limit_bp: int,
) -> dict[str, Any]:
    """Run the exact look-through and return a JSON-safe result snapshot."""
    errors = validate_portfolio(portfolio)
    root_clean = clean_text(root_name)
    issuer_clean = clean_text(issuer)
    if not root_clean:
        errors.append("请选择母基金。")
    if not issuer_clean:
        errors.append("请填写发行人名称。")
    elif len(issuer_clean) > MAX_NAME_LEN:
        errors.append(f"发行人名称不能超过 {MAX_NAME_LEN} 个字符。")
    if isinstance(limit_bp, bool) or not isinstance(limit_bp, int):
        errors.append("限额必须为整数基点。")
    elif not 0 <= limit_bp <= 10000:
        errors.append("限额必须在 0 至 10000 bp 之间。")

    root_key = name_key(root_clean)
    root_fund = _find_fund(portfolio, root_key) if root_key else None
    if root_key and root_fund is None:
        errors.append(f"母基金「{root_clean}」不在本组合的基金列表中。")
    elif root_fund is not None and not root_fund.disclosed:
        errors.append(f"母基金「{root_fund.name}」尚未披露，无法作为穿透起点。")
    if errors:
        raise CalcError(errors)

    assert root_fund is not None  # for type checkers
    issuer_key = name_key(issuer_clean)
    by_key = {name_key(f.name): f for f in portfolio.funds}
    graph = _disclosed_graph(portfolio)
    reachable = _reachable(graph, root_key)
    components = _strongly_connected(reachable, graph)
    comp_of: dict[str, int] = {}
    for ci, comp in enumerate(components):
        for key in comp:
            comp_of[key] = ci

    open_comps: set[int] = set()
    closed_info: dict[int, list[str]] = {}
    for ci, comp in enumerate(components):
        comp_set = set(comp)
        is_open = False
        for key in comp:
            fund = by_key[key]
            for holding in fund.holdings:
                if holding.kind == KIND_ISSUER:
                    is_open = True
                    break
                target = by_key.get(name_key(holding.name))
                if target is None or not target.disclosed:
                    is_open = True
                    break
                if name_key(target.name) not in comp_set:
                    is_open = True
                    break
            if is_open:
                break
        if is_open:
            open_comps.add(ci)
        else:
            closed_info[ci] = [by_key[k].name for k in comp]

    root_comp = comp_of[root_key]
    if root_comp not in open_comps:
        raise CalcError(
            [
                f"母基金「{root_fund.name}」所在的互持组没有任何对外持仓（封闭互持组），"
                "无法按持仓穿透；请检查持仓数据。"
            ]
        )

    open_keys = {key for ci in open_comps for key in components[ci]}

    # W[holder][target] = weight fraction.  Only open funds are included; closed
    # groups are sinks whose entry weight is unknown.
    w: dict[str, dict[str, Fraction]] = {key: defaultdict(Fraction) for key in open_keys}
    for key in open_keys:
        fund = by_key[key]
        for holding in fund.holdings:
            if holding.kind == KIND_FUND:
                target_key = name_key(holding.name)
                if target_key in open_keys:
                    w[key][target_key] += Fraction(holding.weight_bp, 10000)

    ordered = sorted(open_keys)
    pos = {key: i for i, key in enumerate(ordered)}
    matrix: list[list[Fraction]] = [[Fraction(0) for _ in ordered] for _ in ordered]
    rhs: list[Fraction] = [Fraction(0) for _ in ordered]
    for key in ordered:
        i = pos[key]
        matrix[i][i] = Fraction(1)
        rhs[i] = Fraction(1) if key == root_key else Fraction(0)
    for holder, targets in w.items():
        for target, coeff in targets.items():
            matrix[pos[target]][pos[holder]] -= coeff
    solution = _solve_linear(matrix, rhs)
    p: dict[str, Fraction] = {key: Fraction(0) for key in by_key}
    for key, value in zip(ordered, solution):
        p[key] = value
    if p[root_key] <= 0:
        raise CalcError(["内部校验失败：母基金穿透权重不为正，请检查持仓数据。"])

    known = Fraction(0)
    other_known = Fraction(0)
    known_rows: list[dict[str, Any]] = []
    unknown: dict[tuple, dict[str, Any]] = {}
    multiplier_rows: list[dict[str, Any]] = []

    for key in ordered:
        fund = by_key[key]
        multiplier_rows.append(
            {
                "fund": fund.name,
                "p_ratio": frac_str(p[key]),
                "p_display": fmt_ratio(p[key]),
            }
        )
        for holding in fund.holdings:
            contribution = p[key] * Fraction(holding.weight_bp, 10000)
            if holding.kind == KIND_ISSUER:
                if name_key(holding.name) == issuer_key:
                    known += contribution
                    known_rows.append(
                        {
                            "fund": fund.name,
                            "issuer_display": holding.name,
                            "weight_bp": holding.weight_bp,
                            "p_ratio": frac_str(p[key]),
                            "p_display": fmt_ratio(p[key]),
                            "contribution_ratio": frac_str(contribution),
                            "contribution_bp": fmt_bp(contribution),
                            "contribution_pct": fmt_pct(contribution),
                        }
                    )
                else:
                    other_known += contribution
                continue

            target = by_key[name_key(holding.name)]
            target_key = name_key(target.name)
            if target_key in open_keys:
                continue  # internal open-group holding, already in the equations

            if not target.disclosed:
                item_key = ("undisclosed_fund", target_key)
                label = target.name
                item_kind = "undisclosed_fund"
                members = [target.name]
            else:
                ci = comp_of[target_key]
                item_key = ("closed_group", ci)
                label = "封闭互持组：" + "、".join(closed_info[ci])
                item_kind = "closed_group"
                members = closed_info[ci]
            item = unknown.setdefault(
                item_key,
                {
                    "kind": item_kind,
                    "label": label,
                    "members": members,
                    "ratio_value": Fraction(0),
                    "sources": [],
                },
            )
            item["ratio_value"] += contribution
            item["sources"].append(
                {
                    "fund": fund.name,
                    "weight_bp": holding.weight_bp,
                    "p_ratio": frac_str(p[key]),
                    "p_display": fmt_ratio(p[key]),
                    "contribution_bp": fmt_bp(contribution),
                    "contribution_pct": fmt_pct(contribution),
                    "contribution_ratio": frac_str(contribution),
                }
            )

    unknown_items = []
    for item in sorted(unknown.values(), key=lambda x: (x["kind"], x["label"])):
        value = item.pop("ratio_value")
        block = _ratio_block(value)
        block.update(item)
        unknown_items.append(block)
    unknown_total = sum(
        (Fraction(item["ratio"]) for item in unknown_items), Fraction(0)
    )
    worst_case = known + unknown_total
    asset_total = known + other_known + unknown_total
    if asset_total != 1:
        raise CalcError(
            [
                "内部校验失败：穿透后已知资产与未知资产合计为 "
                f"{fmt_pct(asset_total)}，应为 100%（精确值 {frac_str(asset_total)}）。"
            ]
        )

    limit = Fraction(limit_bp, 10000)
    if known > limit:
        conclusion = OVER
    elif worst_case <= limit:
        conclusion = PASS
    else:
        conclusion = PENDING

    warnings: list[str] = []
    if not known_rows:
        warnings.append(f"在已披露并完成穿透的持仓中未找到发行人「{issuer_clean}」的直接持仓。")
    if unknown_total == 0:
        warnings.append("没有未知项，全部持仓均已完成穿透。")
    unreachable = sorted(
        (f.name for f in portfolio.funds if f.disclosed and name_key(f.name) not in reachable),
        key=name_key,
    )
    if unreachable:
        warnings.append("以下已披露基金不在母基金可达范围内，未参与本次穿透：" + "、".join(unreachable))
    if any(value > 1 for value in p.values()):
        warnings.append("存在开放式互持循环，部分中间基金穿透权重超过 100%，已用精确线性方程组求解。")

    return {
        "root": root_fund.name,
        "issuer": issuer_clean,
        "issuer_key": issuer_key,
        "limit_bp": limit_bp,
        "limit_ratio": frac_str(limit),
        "limit_bp_exact": f"{limit_bp}/10000",
        "known": _ratio_block(known),
        "other_known": _ratio_block(other_known),
        "unknown_total": _ratio_block(unknown_total),
        "worst_case": _ratio_block(worst_case),
        "known_rows": known_rows,
        "unknown_items": unknown_items,
        "multipliers": multiplier_rows,
        "conclusion": conclusion,
        "conclusion_label": CONCLUSION_LABELS[conclusion],
        "warnings": warnings,
        "exposure_check": {
            "ratio": frac_str(asset_total),
            "pct": fmt_pct(asset_total),
        },
        "open_funds": [by_key[k].name for k in ordered],
        "closed_groups": [
            {"members": names, "label": "封闭互持组：" + "、".join(names)}
            for names in closed_info.values()
        ],
        "holdings_count": sum(len(f.holdings) for f in portfolio.funds),
        "fund_count": len(portfolio.funds),
        "undisclosed_funds": [f.name for f in portfolio.funds if not f.disclosed],
        "portfolio_input": {
            "name": portfolio.name,
            "funds": [
                {
                    "name": f.name,
                    "disclosed": f.disclosed,
                    "holdings": [
                        {"kind": h.kind, "name": h.name, "weight_bp": h.weight_bp}
                        for h in f.holdings
                    ],
                }
                for f in portfolio.funds
            ],
        },
    }
