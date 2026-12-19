# Checking the Claude layer

The rule-based copilot is scored in CI. The Claude layer needs credentials, so it is checked
with a separate command, `nandlake-llm-check`. With the defaults, one run costs a few dollars
at most (8 reports and 1 tool-use question, effort `medium`).

## What it measures

For a sample of failing dies whose root cause the generator planted (at least one die per
mechanism), it:

1. builds the evidence pack with the rule-based investigator (E1, E2, ...);
2. asks Claude (`write_report`) to write the FA report from that pack, ending with
   `Primary mechanism: <name>`;
3. scores the report:
   * `claude_top1_agreement`: the mechanism Claude ranks first matches the ground truth;
   * `reports_with_citations`: the report cites evidence ids;
   * `reports_with_invented_ids`: the report cites an id that is not in the pack. This
     should be 0.

It then runs one free-form question through the `ask` tool-use loop, where Claude chooses
the SQL, profile, commonality and knowledge-base tools itself.

The results go to `summary.json`, with one Markdown report per die and `ask.md`.

## Run it on your machine

```bash
git clone https://github.com/ravirs/nand-intelligence-lakehouse && cd nand-intelligence-lakehouse
pip install -e ".[all]"
nandlake-generate --out data && nandlake-pipeline --landing data/landing --lakehouse data/lakehouse
ant auth login            # or: export ANTHROPIC_API_KEY=...
nandlake-llm-check --lakehouse data/lakehouse --n 8 --out docs/llm_check
```

Commit `docs/llm_check/` to publish the reports. The demo page shows them when it is rebuilt.

## Run it on Databricks

After `01_build_lakehouse`, store the key in a Databricks secret scope. Never put it in a
notebook. Then, in a notebook in the repo's Git folder:

```python
%pip install -q "anthropic>=2.20" "pydantic>=2.5" "pyyaml>=6" "duckdb>=1.1" "scipy>=1.11" "scikit-learn>=1.4" "xgboost>=2.0"
%restart_python

import os, sys
os.environ["ANTHROPIC_API_KEY"] = dbutils.secrets.get("nandlake", "anthropic_api_key")
nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
sys.path.insert(0, "/Workspace" + nb.split("/notebooks/")[0] + "/src")
```

`llm_check` reads a local Delta lakehouse. On Databricks the simplest route is to generate a
small local one in the notebook (`nandlake-generate --lots 3`, then the pipeline) and run
`nandlake.copilot.llm_check.main([...])` on it.

`NANDLAKE_CLAUDE_MODEL` overrides the model (default `claude-opus-5-5`). Requests enable the
server-side refusal fallback.
