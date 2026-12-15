"""
Strategy 3 on the jumbo book, without the 5.4% volatility override.

Page 142 still groups similar instruments. Each active asset class gets an
equal share. The volatility class weight is that share, not 5.4%. Inside a
class, similar groups and then instruments share equally. The diversification
multiplier still uses the correlation of strategy 3 sub-strategy returns and
is capped at 2.5. No forecast and no costs.
"""

import os
import sys

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/private/strategy3")

import run_three_books as books
from run_jumbo_handcraft import VOLATILITY_GROUP


def equal_class_weights(prepared):
    by_group = {}
    for item in prepared:
        by_group.setdefault(item["group"], []).append(item)
    share = 1.0 / len(by_group)
    weights = {}
    for group, members in by_group.items():
        subgroups = {}
        for item in members:
            subgroups.setdefault(item["subgroup"], []).append(item["stub"])
        subgroup_risk = share / len(subgroups)
        for names in subgroups.values():
            each = subgroup_risk / len(names)
            for name in names:
                weights[name] = each
    vol_names = [
        item["stub"] for item in by_group.get(VOLATILITY_GROUP, [])
    ]
    return weights, share if VOLATILITY_GROUP in by_group else None, vol_names, sorted(by_group)


def run():
    prepared = books.load_jumbo()
    for wait in (True, False):
        unit = books.unit_returns(prepared, wait)
        by_stub = {item["stub"]: item for item in prepared}
        for sample_start, sample_end, label in books.WINDOWS:
            sample_start = books.pd.Timestamp(sample_start)
            sample_end = books.pd.Timestamp(sample_end)
            alive = [
                item
                for item in prepared
                if item["frame"]["adjusted"].dropna().index.min() <= sample_end
            ]
            names = [item["stub"] for item in alive]
            corr, _frame = books.correlation_frame(
                {name: unit[name] for name in names}, sample_start, sample_end
            )
            traded = [by_stub[name] for name in corr.index]
            weights, vol_weight, vol_names, groups = equal_class_weights(traded)
            ordered = list(weights)
            idm, raw = books.idm_from(weights, ordered, corr)
            aggregate = books.sized_book(unit, weights, idm, sample_start, sample_end)
            daily, monthly = books.stats_rows(aggregate)
            rule = "after one calendar month" if wait else "when the volatility estimate exists"
            vol_rows = [
                dict(stub=name, market=by_stub[name]["market_code"], weight=weights[name])
                for name in vol_names
            ]
            summary = dict(
                book="jumbo",
                weighting=(
                    "Page 142 groups. Asset classes share equally, so the volatility "
                    "class is not fixed at 5.4%. Similar groups and instruments share "
                    "that class equally. Correlation sets the IDM only."
                ),
                volatility_class_fixed=False,
                asset_classes=groups,
                asset_class_count=len(groups),
                volatility_class_weight=vol_weight,
                volatility_instruments=vol_rows,
                wait_one_month=wait,
                instruments=len(ordered),
                idm_raw=raw,
                idm_used=idm,
                sample_start=str(sample_start.date()),
                sample_end=str(sample_end.date()),
                return_start=str(aggregate.index.min().date()),
                return_end=str(aggregate.index.max().date()),
                return_rows=int(aggregate.shape[0]),
                stats_daily=daily,
                stats_monthly=monthly,
            )
            lines = [
                "Strategy 3, jumbo portfolio, volatility class not fixed",
                "=======================================================",
                "Window %s through %s. Position starts %s."
                % (sample_start.date(), sample_end.date(), rule),
                "Active asset classes: %d. Each class, including volatility, gets %.4f%%."
                % (len(groups), 100 * vol_weight),
                "Volatility instruments:",
            ]
            for row in vol_rows:
                lines.append(
                    "  %s %s weight %.4f%%" % (row["market"], row["stub"], 100 * row["weight"])
                )
            lines.append(
                "IDM %.3f (raw %.3f, cap 2.5). Ran %d instruments. Capital %s."
                % (idm, raw, len(ordered), f"{books.base.CAPITAL:,.0f}")
            )
            lines.append(
                "Returns: %d, %s -> %s. No forecast and no costs."
                % (aggregate.shape[0], aggregate.index.min().date(), aggregate.index.max().date())
            )
            lines.extend(books.format_stats(daily, monthly))
            stem = "jumbo_equal_vol_%s_%s" % (label, "one_month" if wait else "from_first_vol")
            books.write_result(stem, "\n".join(lines) + "\n", summary, aggregate)


if __name__ == "__main__":
    run()
