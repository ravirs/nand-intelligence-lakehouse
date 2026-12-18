"""Command line FA copilot.

nandlake-fa L260003                      # investigate a lot (rule-based report)
nandlake-fa L260003-W07-X02Y11 --llm     # Claude writes the report from the evidence
nandlake-fa "why is ETCH-C yield low?" --ask   # Claude tool-use loop
"""

from __future__ import annotations

import argparse

from nandlake.copilot.investigator import investigate
from nandlake.copilot.toolkit import FAToolkit
from nandlake.data import LocalSource


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evidence-based failure-analysis copilot.")
    ap.add_argument("target", help="die id, wafer id, lot id or a question")
    ap.add_argument("--lakehouse", default="data/lakehouse")
    ap.add_argument("--llm", action="store_true", help="have Claude write the report from the evidence")
    ap.add_argument("--ask", action="store_true", help="answer with a Claude tool-use loop")
    args = ap.parse_args(argv)
    tk = FAToolkit(LocalSource(args.lakehouse))
    if args.ask:
        from nandlake.copilot.llm import ask

        print(ask(tk, args.target))
        return
    report = investigate(tk, args.target)
    if args.llm:
        from nandlake.copilot.llm import write_report

        print(write_report(report))
    else:
        print(report.markdown)


if __name__ == "__main__":
    main()
