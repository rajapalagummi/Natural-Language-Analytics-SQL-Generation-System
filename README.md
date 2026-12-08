# Conversational Analytics Engine

> Natural language to SQL with a local LLM (Mistral 7B via Ollama) on real StatsBomb La Liga data, comparing zero-shot, few-shot and chain-of-thought prompting by whether the generated SQL returns the right answer.

---

## Problem

Most analytical data sits in relational databases, and getting answers out of them still requires SQL. Business users can describe what they want ("which team pressed the most?") but not write the join and aggregation that answers it. Text-to-SQL promises to close that gap, but a query that runs is not the same as a query that is right: `COUNT(goals)` executes happily and still names the wrong top scorer.

## Approach

**Why common evaluations fall short.** Text-to-SQL demos are usually judged on whether the SQL executes or looks well formed: does it use GROUP BY, does it mention the right column. Those checks reward plausible-looking queries that return wrong answers, and when an LLM call fails many systems quietly fall back to hand-written SQL, so the reported numbers measure the fallback rather than the model.

**What this project set out to find.** The goal was to measure how often a small local model produces the correct answer, and how much the prompting strategy matters, on a realistic multi-table schema. Every generated query is executed and its result compared with hand-checked reference queries. There is no fallback: if the model is unavailable the run fails. With temperature 0 and a fixed seed, the comparison between strategies is reproducible.

## Solution

- **Data pipeline** — the first 50 La Liga 2015/16 matches from StatsBomb Open Data (`statsbombpy`), turned into SQLite tables: `matches`, `shots` (1,205), `passes` (47,847), `player_match_stats` (1,394 rows, 399 players) and `team_match_stats` (100 rows, 19 teams). Player stats are built from the event stream: goals, shots on target, pass accuracy, key passes (passes that led to a shot), assists, xG, xA (xG of the shots a player's passes set up), dribbles and pressures. Team results come from the match score.
- **Prompting strategies** — zero-shot (schema only), few-shot (schema plus four question–SQL examples) and chain-of-thought (schema plus a step list ending in the query), all sent to Mistral 7B through the Ollama REST API at temperature 0.
- **SQL extraction** — takes the first `SELECT`/`WITH` statement from a fenced block or plain text and stops at the first `;`, closing fence or blank line, so trailing explanations are not executed.
- **Evaluation** — 8 questions. "Who/which … most" questions are correct if the model's first row names the reference's top entity (ties accepted). "For each team" questions are correct if every team appears and a returned column correlates above 0.99 with the reference values, so percentages and fractions both pass. Questions with two reasonable readings (total vs average pressures, highest xG vs largest xG − goals gap, dribbles attempted vs completed, shots on target from either table) accept either reference. Execution rate and the original keyword score are reported alongside.
- **Analytics** — dataset summary and charts for player performance, shots and the strategy comparison.

## Outcome

### Strategy comparison (Mistral 7B, 8 questions, temperature 0)

| Strategy | Correct answer | SQL executes | Heuristic score |
|---|---|---|---|
| Zero-shot | 0.0% (0/8) | 62.5% | 53.8 |
| **Few-shot** | **62.5% (5/8)** | **87.5%** | **79.0** |
| Chain-of-thought | 12.5% (1/8) | 37.5% | 32.5 |

- Few-shot is the only strategy that is usable: its examples steer the model to `player_match_stats` with `SUM`, which answers most questions without joins.
- Zero-shot and chain-of-thought fail mostly on unnecessary joins that produce "ambiguous column name" errors, an invented `pressures` table, and columns placed on the wrong table. Zero-shot queries that do run often use `COUNT` where `SUM` is needed.
- The heuristic score rewards structure, not correctness: zero-shot scores 53.8 while getting no answer right.
- Small test set: each question is 12.5 points, so differences of one question are not meaningful.

### Data

| Metric | Value |
|---|---|
| Matches / shots / passes | 50 / 1,205 / 47,847 |
| Players / teams | 399 / 19 |
| Goals / assists / key passes | 136 / 101 / 875 |
| Average xG per shot | 0.1045 |
| Top scorer | Borja González Tomás, 6 goals |
| Team results | 39 wins, 39 losses, 22 draws |

### Corrections from earlier versions

- Earlier results (86 average score and 100% execution for every strategy) came from a rule-based fallback that ran whenever the Ollama call failed, not from the model. The fallback was removed.
- The pipeline treated StatsBomb's empty flags as true (`bool(NaN)` is `True` in Python), so nearly every pass counted as an assist, key pass, through ball and under pressure. Flags now count only when true, and a unit test feeds synthetic events through the pipeline to check them.
- The schema description told the model that completed passes have a NULL outcome; they are stored as `'Complete'`.

## Visualizations

### Prompt Strategy Comparison
![Strategy comparison](outputs/prompt_strategy_comparison.png)

### Player Performance
![Player dashboard](outputs/player_performance_dashboard.png)

### Shot Analysis
![Shot analysis](outputs/shot_analysis.png)

## Architecture

```mermaid
flowchart LR
    SB[StatsBomb Open Data<br/>50 La Liga matches] --> P[Pipeline<br/>event stream to tables]
    P --> DB[(SQLite<br/>5 tables)]
    Q[Natural language question] --> PB[Prompt builder<br/>zero-shot · few-shot · CoT]
    S[Schema description] --> PB
    PB --> O[Mistral 7B<br/>Ollama, temperature 0]
    O --> X[SQL extraction]
    X --> E[Execute]
    DB --> E
    E --> C[Compare with<br/>reference queries]
    DB --> C
    C --> R[(evaluation_results.json)]
    R --> A[Charts and summary]
```

## Stack

| Component | Technology |
|---|---|
| LLM | Mistral 7B via Ollama (local) |
| Data | statsbombpy, pandas, SQLite |
| Evaluation | Reference-query result matching, pandas |
| Visualization | Matplotlib, Seaborn |
| Testing | pytest (9 tests) |

## Setup

```bash
brew install ollama
ollama pull mistral
python3 -m venv ~/.venvs/nl2sql
source ~/.venvs/nl2sql/bin/activate
pip install -r requirements.txt pytest
python -m pytest tests -q
python main.py
```

`python main.py` downloads the 50 matches (about 3 minutes), runs the evaluation and writes outputs. Other modes:

```bash
python main.py --evaluate
python main.py --query "Who scored the most goals?"
python main.py --strategy chain_of_thought --query "Top 5 players by xG"
```

## Outputs

```
outputs/
├── evaluation_results.json            per-question SQL, errors and correctness
├── demo_queries.json                  few-shot answers to 6 demo questions
├── dataset_summary.json               dataset statistics
├── prompt_strategy_comparison.png
├── player_performance_dashboard.png
└── shot_analysis.png
```
