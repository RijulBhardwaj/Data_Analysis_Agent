# Decisions (v2 upgrade): elephant / goldfish review

Research (WebSearch, 1 query; vendor-written and affiliate blogs, so indicative only): Julius AI is praised for
zero-setup charts but criticised for credit burn, ~$45/mo, and files auto-deleting after an hour; ChatGPT data analysis
is the cheap generalist; Hex targets technical teams (SQL + Python notebooks) with heavier setup. Gap this app fills:
free, bring-your-own-key, nothing stored, answers are inspectable (code or SQL shown) and exportable.
Persona: an ops/finance analyst with 2-3 exports (orders + a lookup sheet) who knows Excel but not pandas.
Model IDs checked against platform.claude.com/docs (models overview): `claude-sonnet-5-5`, `claude-haiku-5-5` valid.
OpenAI: `gpt-4o`/`gpt-4o-mini` are listed as deprecated (shutdown Jan 2027) with `gpt-6-luna` as replacement; the models
page lists `gpt-6.2-sol` and `gpt-6-luna`. Switched the picker to those two (read via a summarising fetch tool, not run
against the live API here, so confirm with a real key).

| Item | Elephant (what we know) | Goldfish (first-time user) | Verdict |
|---|---|---|---|
| Profile / Charts / Clean (no key) | Stable, tested, cheap, work offline | Instantly useful | KEEP |
| Python/pandas sandbox | Hardest part to secure; AST + subprocess is best-effort | Users never see the risk | IMPROVE (harden) |
| DuckDB SQL mode | duckdb wheel is ~30 MB, fits 1 GB; SELECT-only + locked config is a far smaller attack surface than Python | "SQL" is optional, a radio switch | ADD |
| Multi-file upload + joins | Real data lives in 2+ sheets; previously single file only | Natural: drop several files | ADD |
| Eval set (15 Qs) | Prompt/model changes were unmeasured | Invisible to users, vital to us | ADD |
| Export report / notebook | Julius/ChatGPT lock work in a chat; a notebook re-runs elsewhere | "Send this to my boss" | ADD |
| Suggested questions | Cheap, works without key | Helps empty-page problem | KEEP |
| OpenAI default `gpt-4o` | Deprecated model IDs | Fails after shutdown | IMPROVE (update IDs) |
| LangChain agent | Already removed in v1 | n/a | CUT (stays cut) |
| Hosted file storage / auth | Would add cost and privacy risk | n/a | CUT (out of scope) |
