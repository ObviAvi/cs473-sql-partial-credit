"""Zero-shot LLM partial-credit estimate for (q, r) pairs, via the course GenAI wrapper.

Used only as one input feature of Approach 6 (open_model.HybridModel); the
final grade always comes from the random forest, and any pair without an LLM
estimate (no key, API error, unparseable reply, deadline) is graded by the
forest trained without the LLM feature.

Pairs are batched (several per request, grouped by question so the prompt
repeats the question text once) so the whole evaluation set fits the grader's
150-request budget. No training answers or grades are shown to the model.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout, as_completed
import re
import sys
import threading
import time

import numpy as np

from sql_common import clean

MODEL = "qwen3.8:27b"
MAX_TOKENS = 8192           # reasoning models return empty content if this is too small
MIN_BATCH = 8               # pairs per request; grown until the plan fits the budget
MAX_PROMPT_CHARS = 60_000   # wrapper limit is 100,000 characters per request
WORKERS = 4

SYSTEM = ("You are an experienced database-course teaching assistant assigning partial credit "
          "to incorrect SQL queries from a lab exam. Grade consistently and follow the scheme exactly.")

INSTRUCTIONS = """Each item has a question, the student's ORIGINAL query, which failed the autograder, and a REPAIRED query: a minimally edited version of the student's query that is correct. The differences between ORIGINAL and REPAIRED show exactly what the student got wrong.

Grade each ORIGINAL query from 0 to 100 with this scheme:
- The question's points are split across the parts of the query: SELECT list, FROM/JOIN (tables and join conditions), WHERE conditions, GROUP BY/HAVING, ORDER BY/LIMIT, subqueries.
- A part that is missing or wrong loses most or all of its points; a partly right part loses some of them.
- Unnecessary extra elements (an extra column, join, condition, DISTINCT or clause) cost about 5-10 points each.
- Cosmetic differences (aliases, quoting, formatting, order of equivalent parts) cost nothing.

Reply with exactly one line per item in the form `<item number>: <score>` and no other text."""

_LINE = re.compile(r"^[\s*#\[]*(?:item\s*)?(\d+)[\]*\s]*[:=\-–]\s*\**\s*(\d+(?:\.\d+)?)", re.I | re.M)


def _sql(s: str) -> str:
    return clean(s) or "(empty)"


def build_prompt(items) -> str:
    """items: list of (question_prompt, q, r), numbered 1..n in order."""
    parts = [INSTRUCTIONS, ""]
    last_question = None
    for i, (question, q, r) in enumerate(items, 1):
        parts.append(f"### Item {i}")
        if question != last_question:
            parts.append(f"Question: {' '.join(str(question).split())}")
        else:
            parts.append("Question: same as the previous item")
        last_question = question
        parts += ["ORIGINAL:", "```sql", _sql(q), "```", "REPAIRED:", "```sql", _sql(r), "```", ""]
    parts.append(f"Reply with exactly {len(items)} lines.")
    return "\n".join(parts)


def parse_scores(text: str, n: int) -> dict[int, float]:
    """Item index (0-based) -> score in [0, 100], valid lines only."""
    out = {}
    for num, s in _LINE.findall(text or ""):
        i, v = int(num) - 1, float(s)
        if 0 <= i < n and 0 <= v <= 100 and i not in out:
            out[i] = v
    return out


def plan_batches(rows, max_calls: int) -> list[list[int]]:
    """Row indices per request: rows of a question stay together, batches hold
    at least MIN_BATCH pairs, grown until the number of requests fits max_calls."""
    order = sorted(range(len(rows)), key=lambda i: (str(rows[i].get("question", "")), i))
    size = MIN_BATCH
    while True:
        batches, cur, chars = [], [], 0
        for i in order:
            c = len(rows[i]["q"]) + len(rows[i]["r"]) + len(str(rows[i].get("question_prompt", ""))) + 200
            if cur and (len(cur) >= size or chars + c > MAX_PROMPT_CHARS):
                batches.append(cur)
                cur, chars = [], 0
            cur.append(i)
            chars += c
        if cur:
            batches.append(cur)
        if len(batches) <= max_calls or size >= len(rows):
            return batches[:max_calls]
        size += 4


def grade(rows, api_key: str, max_calls: int, deadline: float, hard_deadline: float,
          model: str = MODEL) -> np.ndarray:
    """LLM score per row (NaN where unavailable). No request starts after
    `deadline`; results not back by `hard_deadline` are dropped (time.time())."""
    from genai_wrapper import OpenAI
    out = np.full(len(rows), np.nan)
    if max_calls < 1 or not rows:
        return out
    client = OpenAI(api_key=api_key)
    jobs = plan_batches(rows, max_calls)
    errors, durations = Counter(), []
    spare = [max_calls - len(jobs)]  # requests left over for one retry of a failed batch
    lock = threading.Lock()

    def take_spare() -> bool:
        with lock:
            if spare[0] < 1:
                return False
            spare[0] -= 1
            return True

    def run(idx):
        prompt = build_prompt([(rows[i].get("question_prompt", ""), rows[i]["q"], rows[i]["r"]) for i in idx])
        for attempt in range(2):
            if time.time() > deadline:
                errors["skipped: start deadline"] += 1
                return idx, None
            if attempt and not take_spare():
                return idx, None
            t = time.time()
            try:
                r = client.chat.completions.create(
                    model=model, temperature=0, max_tokens=MAX_TOKENS,
                    messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
                text = r.choices[0].message.content
                if parse_scores(text, len(idx)) or attempt:
                    return idx, text
                errors["unparseable reply"] += 1
            except Exception as e:
                errors[f"{type(e).__name__}: {str(e)[:80]}"] += 1
            finally:
                durations.append(time.time() - t)
            time.sleep(5)
        return idx, None

    ok = 0
    pool = ThreadPoolExecutor(WORKERS)
    futures = [pool.submit(run, j) for j in jobs]
    try:
        for fut in as_completed(futures, timeout=max(1.0, hard_deadline - time.time())):
            idx, text = fut.result()
            got = parse_scores(text, len(idx)) if text else {}
            ok += bool(got)
            for j, v in got.items():
                out[idx[j]] = v
    except FuturesTimeout:
        errors["dropped: hard deadline"] += sum(not f.done() for f in futures)
        try:
            client.chat.completions._backend.cancel()  # grader broker: abort in-flight requests
        except Exception:
            pass
    pool.shutdown(wait=False, cancel_futures=True)
    d = np.array(durations) if durations else np.zeros(1)
    stats = {"model": model, "batches": len(jobs), "requests": len(durations), "ok_batches": ok, "graded": int(np.isfinite(out).sum()),
             "rows": len(rows), "call_secs_median": round(float(np.median(d)), 1),
             "call_secs_max": round(float(d.max()), 1), "errors": dict(errors)}
    print(f"[approach6 llm] {stats}", file=sys.stderr, flush=True)
    return out
