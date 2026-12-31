#!/usr/bin/env python3
# #ai-assisted with OCA/OpenAI Model with human supervision
"""Annualized failure rate (AFR) per group, from an asset list and a failure list.

    afr.py ASSETS.csv FAILURES.csv AS_OF_DATE [GROUP_COLUMN]

ASSETS.csv needs the columns serial, component, installed (YYYY-MM-DD), and any
column you want to group by (vendor, firmware, rack). FAILURES.csv needs serial
and failed (YYYY-MM-DD). GROUP_COLUMN defaults to component.

    AFR = failures / (device-days / 365)

A failed device stops counting device-days on the day it failed.
"""
import csv
import sys
from datetime import date

DAYS_PER_YEAR = 365


def annualized_failure_rate(failures, device_days):
    """Return AFR as a fraction (0.03 is 3 percent); zero when nothing has run."""
    if device_days <= 0:
        return 0.0
    return failures / (device_days / DAYS_PER_YEAR)


def days_in_service(installed, as_of, failed=None):
    end = min(failed, as_of) if failed else as_of
    return max((end - installed).days, 0)


def summarize(assets, failed_on, as_of, group_column="component"):
    """Return {group: (failures, device_days, afr)} for the asset rows."""
    totals = {}
    for row in assets:
        failed = failed_on.get(row["serial"])
        days = days_in_service(date.fromisoformat(row["installed"]), as_of, failed)
        count, device_days = totals.get(row[group_column], (0, 0))
        totals[row[group_column]] = (count + (1 if failed and failed <= as_of else 0), device_days + days)
    return {group: (count, days, annualized_failure_rate(count, days))
            for group, (count, days) in totals.items()}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main(arguments):
    if len(arguments) not in (3, 4):
        sys.exit(__doc__)
    assets = read_csv(arguments[0])
    failed_on = {row["serial"]: date.fromisoformat(row["failed"]) for row in read_csv(arguments[1])}
    group_column = arguments[3] if len(arguments) == 4 else "component"
    summary = summarize(assets, failed_on, date.fromisoformat(arguments[2]), group_column)
    print("%-24s %9s %12s %7s" % (group_column, "failures", "device-days", "AFR"))
    for group, (count, days, afr) in sorted(summary.items()):
        print("%-24s %9d %12d %6.1f%%" % (group, count, days, 100 * afr))


if __name__ == "__main__":
    main(sys.argv[1:])
