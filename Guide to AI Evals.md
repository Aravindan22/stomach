---
title: Complete Beginner Guide to AI Evals (and Interview Prep)
style: ASD-STE100 (~80%)
sources:
  - Teresa Torres, "AI Evals: A Hands-On Guide for Product Teams" (https://www.producttalk.org/ai-evals/)
  - Marina Wyss, AI Evals Course (7-Module Video, Beefcake Fitness example)
tags: [ai-evals, llm, product-management, ai-engineering, interview-prep]
---

# Complete Beginner Guide to AI Evals (and Interview Prep)

> **Style note:** This guide uses **ASD-STE100 (~80% style)**. Sentences are short and direct. Verbs are active. Key industry terms stay in the guide so you know them for interviews.

---

## Table of Contents
1. [What Are AI Evals?](#1-what-are-ai-evals)
2. [Why Traditional Software Tests Fail for AI](#2-why-traditional-software-tests-fail-for-ai)
3. [Key Terms Glossary](#3-key-terms-glossary)
4. [Traces and Error Analysis](#4-traces-and-error-analysis)
5. [Rubrics and Inter-Rater Agreement](#5-rubrics-and-inter-rater-agreement)
6. [Building an Eval Suite](#6-building-an-eval-suite)
7. [Component-Level Evals (RAG, Tools, and Agents)](#7-component-level-evals-rag-tools-and-agents)
8. [LLM-as-a-Judge: Design, Alignment, and Biases](#8-llm-as-a-judge-design-alignment-and-biases)
9. [Multi-Turn, Multi-Agent, Production, and CI](#9-multi-turn-multi-agent-production-and-ci)
10. [How to Improve Your AI System](#10-how-to-improve-your-ai-system)
11. [Interview Prep: Top 12 Questions & Strong Answers](#11-interview-prep-top-12-questions--strong-answers)
12. [Hands-On Practice Checklist & Reading List](#12-hands-on-practice-checklist--reading-list)

---

## 1. What Are AI Evals?

**AI evals** (evaluations) measure if an AI product or workflow works well. An eval is a metric. It counts how often an AI makes a specific mistake.

You can use AI evals in two places:
- **Personal workflows:** Writing PRDs, summarizing meeting notes, or checking customer quotes.
- **Customer-facing products:** Chatbots, AI coaches, RAG assistants, or multi-step agents.

**Wengrow's Law** (Jay Wengrow) explains why evals matter:
> *There is a 100% chance that your LLM app will fail in unexpected ways in production.*

Real users type natural language in ways you never planned for. Good evals help you do three things:
1. Find failures before users do.
2. Count how often each failure happens.
3. Fix failures without breaking other parts of the app.

### Four Areas to Evaluate (Chip Huyen, *AI Engineering*)
1. **Domain:** Does the AI know your products, facts, and policies?
2. **Generation:** Is the answer clear and faithful to your source docs?
3. **Instructions:** Did the AI follow your rules (for example, plain text format)?
4. **Cost and latency:** How much does one answer cost, and how fast does it return?

### Before You Build vs. After You Build
- **Decide before you build:** Hard limits (latency budget, cost ceiling, output format) and business outcomes.
- **Discover after you build:** Specific AI failure modes. You usually find these only after you read real outputs.

### Evals as a Discovery Habit (Teresa Torres)
In *Continuous Discovery Habits*, product teams build ongoing feedback loops:
- **Clear outcomes** show if you build the right thing.
- **Customer interviews** show if you solve a real problem.
- **Assumption testing** shows if an idea will work.
- **AI evals** show if your AI changes reduce errors that matter to customers.

---

## 2. Why Traditional Software Tests Fail for AI

Regular code and Large Language Models (LLMs) work differently. Know these points for interviews:

1. **Deterministic vs. Probabilistic:** Regular code is deterministic (`add(2, 3)` always returns `5`). LLMs are probabilistic. The same input can return different outputs.
2. **Many right answers (semantic output):** For a support question or summary, hundreds of differently worded answers can be correct.
3. **Competing quality dimensions:** Accuracy, tone, safety, and completeness trade off. A more complete answer is usually longer.
4. **Grading needs language understanding:** Automated graders (like an LLM judge) can fail in the same ways your app fails.
5. **Pipelines fail silently:** If search pulls the wrong doc chunk, the LLM still writes a fluent, confident answer. Your logs show no crash.
6. **Outputs are not repeatable (even at `temperature = 0`):** Server batching changes floating-point math slightly. In one Thinking Machines test, the same prompt at `temperature = 0` ran 1,000 times and gave **80 different outputs**.
   - **Rule:** Run each test case multiple times (3 to 5 runs is a good start).

### Rule: Do Not Outsource What "Good" Looks Like
Generic vendor scores ("helpfulness", "conciseness") are not enough. Quality depends on context:
- A student learning astrophysics wants a long, detailed explanation.
- An astrophysics professor wants a short, direct answer.

**Humans stay in charge:** Humans find failure modes, write rules, and label data. Code checks and LLM judges only scale those human decisions.

### Classic NLP Metrics vs. Real Product Evals

| Metric | What It Measures | Good For | Weak For |
| :--- | :--- | :--- | :--- |
| **BLEU / ROUGE** | Word/phrase overlap with a reference | Translation, short summaries | Open-ended chat (good paraphrases score near 0) |
| **BERTScore** | Meaning similarity via embeddings | Comparing against a reference | Still needs a reference text |
| **Exact Match / F1** | Exact word or token match | Short factual answers, labels | Long, open-ended answers |
| **`pass@k`** | At least **1 of `k`** tries passes | Code generation (human picks 1) | Customer-facing apps |
| **`pass^k`** (*pass-hat-k*) | **ALL `k`** tries pass | Customer-facing apps (must work every time) | Exploration tasks |

> **Example for interviews:** If an app succeeds 75% of the time:
> - `pass@3` is about **98%** (at least one works).
> - `pass^3` is about **42%** (all three work in a row).
>
> For customer products, **`pass^k`** is usually the more honest metric.

---

## 3. Key Terms Glossary

| Term | Simple Definition |
| :--- | :--- |
| **AI Eval** | A method or metric that counts how often an AI output is right or has a specific error. |
| **Probabilistic** | Can give different outputs for the same input. |
| **Deterministic** | Always gives the same output for the same input. |
| **Semantic task** | A task about meaning and language, where answers can be better or worse. |
| **Hallucination** | When an AI makes up facts, quotes, or details not in the source data. |
| **Error analysis** | Manually reading AI outputs to find and group real mistakes. |
| **Trace** | The full record of one AI run (input, prompts, retrieved docs, tool calls, output). |
| **Span** | One nested step inside a trace (one LLM call, tool call, or agent handoff). |
| **Session** | All traces from the same multi-turn conversation. |
| **Annotation** | A human or judge label plus explanation attached to a trace. |
| **Rubric** | Written rules that define exactly what counts as a pass or fail. |
| **Cohen's kappa** | Agreement score between 2 reviewers after removing chance agreement. |
| **Baseline** | Eval scores of your current AI version *before* you make changes. |
| **Experiment variant** | A new version of your prompt, data, workflow, or model tested against the baseline. |
| **Test harness** | A script that automatically runs inputs, executes evals, and calculates scores. |
| **Trajectory** | The ordered list of steps and tool outputs an agent took. |
| **Guardrail** | A live check on every request that blocks or edits bad inputs/outputs. |

---

## 4. Traces and Error Analysis

Do not guess which metrics to build. First, look at real failures. That is **error analysis**.

### Step A: Collect Realistic Test Questions
Use the best source you have (in priority order):
1. **Real user logs** (best — for example, chat support logs).
2. **Other channels** (support emails, phone notes). Style differs from chat, so adapt them.
3. **Synthetic questions** (if you have no users yet):
   - Pick dimensions (for example: *topic* × *user persona*).
   - Hand-write ~20 combinations.
   - Ask an LLM to generate more combinations.
   - In a **separate step**, ask an LLM to write one question per combination.
   - Include lowercase text, missing product names, and typos so questions match real users.

*Personal workflow tip (Product Talk):* Even checking **1 full source and output** side by side can reveal key mistakes (for example, Teresa checked 1 of 17 interview transcripts, caught a wrong job title and merged fake quotes, then built evals for the other 16).

### Step B: Run Questions and Save Full Traces
Do not save only the final answer. Save everything the model saw so you can find the root cause later:
- User question, system prompt, retrieved chunks, tool calls and outputs, final answer, latency, and tokens.
- Start with a CSV/spreadsheet. In production, use an observability tool that supports **OpenTelemetry** (for example: **Arize Phoenix**, **Langfuse**, **LangSmith**, or **Braintrust**).

### Step C: Write General Requirements
Pull rules from three places: existing docs/policies, subject matter experts, and traces you read.
- Do **not** write narrow rules like *"never say hold power button 30 seconds."*
- Write general rules like *"only give troubleshooting steps that appear in our manuals."*

### Step D: Label Traces in Two Passes
1. **Open coding (Pass 1):**
   - Read one trace at a time (aim for **~100 traces total**, done in rounds of 50).
   - Write `pass` or a short plain-language note about what went wrong.
   - If you cannot tell, mark `unresolved` and list what info you need.
   - **Do not fix prompts yet.** Just collect notes.
   - **Separate the failure from the cause.** *Beefcake example:* The user wrote *"it keeps disconnecting"* without naming a product. The bot answered for the *Pulse* heart rate strap. The **failure** was *assumed the device*. In that trace, the **cause** was *retrieval* pulling the Pulse manual first.
2. **Axial coding (Pass 2):**
   - Group similar open codes into clear categories (**failure modes**).
   - Count how often each failure mode happens across *all* traces (including passes).
   - Check your list against the **5 action-app failure buckets**:
     - **Judgment:** Had the right info, still made the wrong call.
     - **Groundedness:** Used wrong source or claimed unsupported facts.
     - **Execution:** Skipped or broke a required step.
     - **Completion:** Said it finished a task, but it did not.
     - **Propagation:** An early mistake carried into later steps.
   - Prioritize what to fix first by **frequency × harm**. (A rare safety or medical mistake can outrank a common minor mistake.)

---

## 5. Rubrics and Inter-Rater Agreement

After you know your failure modes, write a **rubric**. A rubric makes sure two humans — or a human and an LLM judge — label the same trace the same way.

### The 6 Required Parts of Each Rubric Entry
Create **one entry per failure mode**:
1. **Name + 1-sentence definition** written in words you can observe in the trace.
2. **Pass and fail criteria** (explicit rules).
3. **Edge-case rules** (for example: typos count as naming the product; general fitness tips pass, unlisted device fixes fail).
4. **Examples:** At least 2 passing and 2 failing examples, including borderline cases.
5. **What to ignore:** Stop reviewers from grading tone when checking facts.
6. **Version number + changelog:** Bump the version on every rule change and relabel affected traces.

*Tip:* Treat your failure modes as a fixed vocabulary. Put unexpected issues in a "to discuss" list.

### Test Agreement With Cohen's Kappa
Have **at least 2 people** independently label the same **10–20 fresh traces** without talking.

Do **not** trust raw percentage agreement alone. If both reviewers mark 90% of traces as `pass`, they agree **82%** of the time by pure chance.

- **Cohen's kappa** corrects for chance agreement (2 reviewers):
  - `0` = no better than chance | `1` = perfect agreement.
  - **`> 0.6`** = acceptable | **`> 0.8`** = strong.
- **Fleiss's kappa:** Use for 3 or more reviewers.
- **Weighted kappa:** Use for 1–5 rating scales.

> **Course example:** Two reviewers disagreed on only 2 of 25 traces (**92%** raw agreement). Their Cohen's kappa was only **0.62** — barely acceptable.

**If kappa is low, fix the rubric first (not the reviewers).** Inspect disagreements, add missing rules or examples, and test on a new batch. If two humans cannot agree, an LLM judge will fail too.

---

## 6. Building an Eval Suite

An **eval suite** is your repeatable test set: inputs, required context/records, expected outcomes, and source notes.

### Vary Information Completeness
For groundedness/policy rules, test three cases:
- **Complete info:** Doc answers it fully → AI gives the exact answer.
- **Partial info:** Doc answers part → AI answers that part and states what is missing.
- **Missing info:** Doc does not cover it → AI says it does not know (does not invent).

### The 4 Types of AI Evals (Cost Hierarchy)

Always pick the **cheapest, simplest** check that applies your rule reliably:

| Eval Type | Cost & Speed | Best For | Examples (Product Talk + Beefcake) |
| :--- | :--- | :--- | :--- |
| **1. Golden Dataset / Reference-Based** | Medium (manual upkeep) | Small inputs/outputs with one right answer | Product classifier (`"Help with my rower"` → `Row`); checking if two opportunities mean the same thing |
| **2. Code Assertion** | Fast & nearly free | Exact matches, banned words, counts, formats, DB checks | Exact quote lookup; red-flag words (`"typically"`, `"usually"`, `"provided context"`); valid product list; counting child nodes |
| **3. LLM-as-a-Judge** | Slower & paid | Semantic rules that code cannot check | Grounded facts; leading/double-barreled/already-answered questions (*Interview Coach*); *"assumed the device"* |
| **4. Customer Feedback** | Live user data | Real-world value after launch | Thumbs up/down; follow-up questions (*TeresaBot*); user edits (*Vistaly*); image retries; repeating questions |

*Hybrid layering saves cost:* Run cheap code assertions on 100% of cases. Send **only the failing or complex cases** to an LLM judge. (Example: count tree child nodes with code; send only nodes that fail to an LLM judge to check for missing semantic groups.)

### Baseline, Experiments, and Statistical Significance
1. **Include hard cases — and track them separately.** If an AI passes 98 easy cases and fails the only 2 hard ones, overall pass rate is 98% — but it failed **100%** of hard cases.
2. **Keep fixed cases forever.** When a **capability case** (new fix) passes, move it into your **regression set** so future edits cannot break it silently.
3. **Record every change before you run it.** Track experiment ID, description, git commit SHA, and eval list in a YAML config:

```yaml
experiment_id: exp_002_policy_rule
description: "Add strict rule to state policies only from context"
git_commit_sha: "a1b2c3d"
model_snapshot: "your-model-version"
evals:
  - invented_policy_judge
  - leaked_rag_code_check
  - assumed_device_judge
```

4. **Automate with a test harness:** Write a script where each eval is a separate module with a `run` function that parses the AI output and returns a score.
5. **Check statistical significance with McNemar's test:**
   - When comparing version A vs. version B on the same questions, only the questions that **flipped** matter.
   - *Beefcake example:* Fixing invented policies dropped errors from `8/25` to `4/25` (4 fixed, 0 broke). McNemar's test gave **p ≈ 0.13** — *not* statistically significant at 0.05. Aim for **100+ test questions**.

---

## 7. Component-Level Evals (RAG, Tools, and Agents)

If you only grade the final answer, you might tweak the prompt when search or a tool is actually broken. Check each piece separately.

### 1. Evaluating Retrieval (RAG)
Build question-chunk pairs. If you generate questions from chunks with an LLM, steer style with real user examples (typos, casual wording), strip filler text, and review pairs by hand.

Key metrics:
- **Hit Rate:** Share of questions where at least 1 relevant chunk appeared in the top `K`.
- **Recall:** Share of *all* relevant chunks that appeared in the top `K` (important when an answer spans multiple chunks).
- **Precision:** Share of the top `K` chunks that are actually relevant (important when prompt space is tight).
- **MRR (Mean Reciprocal Rank):** Position of the first relevant chunk (`1st = 1`, `2nd = 1/2`, `3rd = 1/3`, averaged). Great when 1 chunk answers the question.
- **NDCG:** Measures order + graded relevance (needs graded labels; save for later).

### 2. Evaluating Generation (Groundedness / Faithfulness)
Split the AI answer into single claims. Check whether each claim is supported by the retrieved chunks.

Checker options:
- **Small classifiers:** Fast and cheap. Examples: **Vectara's HHEM** (scores 0 to 1) or **MiniCheck**.
- **LLM judges:** Flexible (for example, open faithfulness templates in Arize Phoenix). One unsupported claim fails the answer.
- **Decision models:** Fast/cheap typed probabilities and confidence scores. Send low-confidence cases to a stronger judge.

### 3. Evaluating Tools
Three easy automated checks:
1. **Call check:** Did it call the right tool with the right arguments?
2. **Outcome check:** Did the database state actually change (regardless of what the AI claimed)?
3. **Allowlist & schema check:** Does the tool exist? (*Beefcake* has no refund tool — catch any hallucinated `issue_refund` call.) Check required fields, types, and no tool call when none is needed.

**The 4 Tool Action Failures:**
1. Wrong action (opened a ticket instead of starting a return).
2. Right action, wrong details (looked up order `124` instead of `123` — dangerous if `124` is a real order!).
3. Missing required step (skipped `lookup_order` before `start_return`).
4. Prohibited action (returned an item outside the 30-day window).

*Practical tips:* Start every test from a clean environment. Mock tools in unit tests. When using structured JSON outputs, check the **values**, not just the schema shape.

### 4. Outcome vs. Process (Trajectory)
A **trajectory** is the ordered list of steps and tool outputs the agent took. Ask three questions:
1. Did all required steps happen?
2. Did they happen in the right order?
3. Was output from Step A used correctly in Step B?

**Never merge Outcome and Process into one score.**
- *Example:* The bot starts a return **without** calling `lookup_order`. The order happens to be inside the return window, so the **outcome passes**, but the **process failed** (it got lucky and broke policy). They require different fixes.

*Scope rule:* Give each eval only the context it needs. Checking a DB write needs only the DB state, not the whole chat.

---

## 8. LLM-as-a-Judge: Design, Alignment, and Biases

Use an LLM judge only *after* humans agree on a written rubric. Keep high-stakes decisions with humans.

### 3 Judge Formats
- **Pointwise:** Show 1 answer → return `pass`/`fail`.
- **Pairwise:** Show 2 answers → pick which is better (great for comparing prompt versions and tone).
- **Reference-guided:** Show the answer + a known good answer (great for factual checks).

Use **binary verdicts (`pass`/`fail` or `true`/`false`)** instead of 1–10 scales. LLMs handle categories better than numbers.

### The 6-Part Judge Prompt
1. **Role:** Tell the model it is an evaluator.
2. **App context:** Briefly describe your product.
3. **Single failure mode:** Check **one** specific rule per judge (never "is it helpful?").
4. **Clear pass/fail criteria:** Copy directly from your rubric + list what to ignore.
5. **Reasoning before verdict:** Force JSON with `reasoning` first, then `verdict`. This improves accuracy and helps you debug mistakes.
6. **Examples:** Include passing and failing examples from your rubric.

*Version every judge prompt and pin the judge model snapshot.* If the judge changes, past scores are no longer comparable. Use **only the trace slice** the judge needs.

### Align Your Judge With Humans
Do not assume a judge works. Treat it like a machine learning model:
1. Label **100–200 traces** by hand (include enough passes and fails, even for rare errors).
2. Split into **train / dev / test** sets.
3. Run the judge on **dev**. Read disagreements and edit the judge prompt (one change at a time).
4. Run **once** on the held-out **test** set to confirm it did not overfit.

### Judge Alignment Metrics
1. **TPR (True Positive Rate):** Of traces humans marked **pass**, how many did the judge pass?
2. **TNR (True Negative Rate):** Of traces humans marked **fail**, how many did the judge fail?
   - *You need both.* A broken judge that always says `pass` has 100% TPR and **0% TNR**. Around 50% is a coin flip. Aim high (for example, ~90% on both).
3. **Precision vs. Recall (when focusing on catching `fail`):**
   - **Recall (same as TNR):** Of all true failures, how many did the judge catch? *(High recall avoids sending bad answers to users.)*
   - **Precision:** Of all traces the judge flagged, how many really failed? *(High precision stops false alarms.)*

Also account for the judge's own error rate when you report final scores.

### Known Judge Biases (And How to Fix Them)

| Bias / Weak Spot | What Happens | Fix |
| :--- | :--- | :--- |
| **Position bias** | In pairwise tests, swapping A/B changed GPT-4 verdicts ~35% of the time | Run both orders (A,B and B,A); count only agreeing verdicts |
| **Length bias** | Prefers longer answers even if fluff | Tell the judge to penalize unnecessary length |
| **Self-preference bias** | Prefers outputs from its own model family | Use a different model family for judging if possible |
| **Confidence bias** | Passes wrong answers that sound polite/specific | Add tricky examples to the judge prompt |
| **Math / date blind spots** | Misses numeric rules (e.g., "40 days old > 30 days") | Check dates and numbers with code assertions |

*Cost tip:* Start with the strongest judge model to align it. Then test cheaper models and measure how much accuracy you lose. (Your judge model does not have to match your app model.)

---

## 9. Multi-Turn, Multi-Agent, Production, and CI

### Multi-Turn Conversations
1. Read the whole conversation first and give **one** `pass`/`fail` for the full goal.
2. For failures, find the **first turn** where things broke. Code that turn first so you do not count one root cause multiple times.
3. Add a **turn cap** (20 turns for a simple return is a bad UX).

Watch for three multi-turn failure patterns:
- **Instruction drift:** Followed a rule early, broke it later.
- **Context loss:** Forgot an order number given 3 turns ago.
- **Cross-turn evidence:** An evaluator reading only Turn 6 misses a lookup done in Turn 2.

**Testing multi-turn:** Use single-turn tests whenever possible. For true multi-turn issues, use:
- **`N-1` replay:** Feed the first `N-1` real turns and grade the next answer.
- **Scripted user:** Fixed messages — best for fair A/B comparisons.
- **Simulated user:** An LLM plays a persona — best for exploring edge cases (synthetic users are cleaner and politer than real humans).

### Multi-Agent Systems (MAST Taxonomy, 2025)
Check agent handoffs just like tool calls (for example, `transfer_to_orders_agent`).

From the **MAST** study (1,642 traces, 7 frameworks, human kappa 0.88), multi-agent systems fail in 3 main buckets:
1. **System design (44%):** Repeating steps, not knowing when to stop, ignoring the task spec.
2. **Misalignment between agents (32%):** Reasoning disagrees with action, failing to ask for clarification.
3. **Task verification (24%):** Checking work wrong, skipping checks, or stopping too early.

### Production Monitoring & Guardrails
- **Log everything** (with legal/privacy review for PII): code version, model snapshot, prompts, tool calls, retrieved chunks, errors, guardrails, tokens, cost, latency.
- **Sampling:** Run LLM judges on **1–10%** of high-volume traffic (higher at launch or for critical apps).
- **Keep humans reading:** Review judge flags, negative user feedback, outliers (slow/expensive runs), **and random traces** (to catch blind spots).
- **Watch human escalations:** Track missed escalations, unnecessary escalations, and destructive actions.
- **Guardrails vs. Evals:**
  - An **eval** runs *after* the fact (usually on a sample) to measure quality.
  - A **guardrail** runs *live on every request* to block bad inputs (prompt injection) or bad outputs (promising a refund).
  - Test guardrails as classifiers (bad messages let through vs. good messages blocked) and put adversarial attacks in your eval suite.

### Continuous Integration (CI) & The Gate Trap
Run a fast eval suite (~100 cases, mostly code checks) on every pull request (for example, GitHub Actions). Run heavier LLM-judge suites nightly or before releases.

> **The CI Gate Trap:** Never rely only on one overall suite score. In the course repo, the overall suite scored **92%** (passing a 90% bar), while **3 out of 4 individual checks failed their own gates.** Give every critical failure mode its own pass/fail gate.

---

## 10. How to Improve Your AI System

Evals do not just measure quality — they drive your improvement loop.

### The 5-Step Improvement Loop
1. **Pick one target pattern** from reviewer/judge explanations (not just raw scores).
2. **Form a hypothesis:** Propose one clear change.
3. **Make a fair comparison:** Keep test cases, evaluators, and unchanged models identical.
4. **Test BOTH groups:**
   - **Capability cases:** The failures you want to fix.
   - **Regression (known-good) cases:** Things that already worked (make sure nothing broke).
5. **Set your "good enough" bar BEFORE looking at results.** Then read every changed answer in both groups.

### The Fix Order (Hamel Husain)
Do not jump straight to changing models. Start at the simplest layer supported by the trace evidence:
1. **Data / Retrieval:** Info is missing, wrong, or not retrieved.
2. **Prompt:** Bot has the info, but instructions are unclear.
3. **Tools and Workflow:** Tool contracts are vague, or a required step should be enforced in code (not asked in the prompt).
4. **Model:** Layers 1–3 are solid, but the task is still too hard.
5. **Sampling settings (temperature, etc.):** Only when variability itself is the issue.

> **Real Lesson from *Beefcake* (`T20`):** Adding *"do not invent policies"* fixed invented refunds. On case `T20` (canceling mid-month), the bot now said *"I'm not sure, contact support."* That passed the *invented policy* check — **but the real policy was in the docs!** Opening the trace showed the **cause was retrieval**, not the prompt. Improvement happens in rounds: keep the prompt rule, fix retrieval next, and re-run all versions.

### 4 Sources of Production Evidence (After Launch)
1. **Monitoring** (automated evaluators on live traces).
2. **Manual review** (reading flagged and random traces).
3. **User feedback** (explicit ratings + behavior proxies like rephrasing 3 times, editing, or asking follow-ups).
4. **A/B testing** (comparing two versions on real traffic and business outcomes).

---

## 11. Interview Prep: Top 12 Questions & Strong Answers

Keep each spoken answer to **60–90 seconds**.

1. **What are AI evals, and why can't we just use unit tests?**
   > "AI evals measure how often an AI system meets our requirements. Unit tests assume deterministic code and one exact answer. LLMs are probabilistic — even at temperature 0, batching causes different outputs — and tasks are semantic, with pipelines failing silently. Evals track failure rates over repeated runs so we can ship safely."

2. **How do you start evaluating a brand-new AI feature?**
   > "I start with **error analysis**, not tools. I gather realistic questions, run them, and save full traces. I do open coding (plain notes), then axial coding (grouping failure modes and counting them). I prioritize by frequency times harm, write a clear rubric, check human agreement, and then automate starting with code checks."

3. **Should you use out-of-the-box eval metrics from vendors?**
   > "They can help for generic checks like basic faithfulness, but you cannot outsource what 'good' looks like. A student needs a detailed answer; a professor needs a short one. The product team has to define correctness for its users."

4. **`pass@k` vs. `pass^k` — what is the difference?**
   > "`pass@k` checks if *at least one* of `k` tries succeeds — great for code generation where a human picks the best try. `pass^k` checks if *all* `k` tries succeed — much better for customer-facing products where reliability matters. At 75% per run, `pass@3` is 98%, but `pass^3` is only 42%."

5. **What is Cohen's kappa, and why use it over raw agreement?**
   > "Raw agreement can mislead when one label dominates. If two reviewers mark 90% of traces as pass, they agree 82% of the time by chance. Cohen's kappa removes chance agreement (>0.6 acceptable, >0.8 strong). If kappa is low, I fix the rubric first before building an LLM judge."

6. **When do you use code assertions vs. golden datasets vs. LLM-as-a-Judge?**
   > "I follow a cost hierarchy: use **code assertions** first (exact matches, banned words, DB checks) because they are fast and free. Use **golden datasets** for small tasks with one right answer (classification/routing). Use **LLM-as-a-Judge** only for semantic checks that code cannot express, and layer code checks first to save cost."

7. **How do you evaluate a RAG pipeline step by step?**
   > "I split retrieval from generation. For **retrieval**, I track Hit Rate, Recall, Precision, and MRR against labeled question-chunk pairs. For **generation**, I measure groundedness/faithfulness — checking if each claim is supported by the retrieved chunks — using a small classifier (like Vectara HHEM or MiniCheck) or an LLM judge."

8. **Why separate outcome checks from trajectory (process) checks for agents?**
   > "Because they can disagree. An agent might skip `lookup_order` and call `start_return` directly. If the order happens to be returnable, the outcome passes, but the process broke policy — it just got lucky. Keeping them separate tells us exactly what to fix."

9. **How do you validate and trust an LLM-as-a-Judge?**
   > "I design a binary, single-failure-mode judge with reasoning before the verdict. Then I align it against 100–200 human-labeled traces split into train, dev, and test sets. I measure both **TPR** and **TNR** (plus precision and recall for catching failures), inspect disagreements, and run once on the held-out test set. I also guard against position, length, and self-preference biases."

10. **How do you know if a prompt change *really* improved your score?**
    > "I run the old and new versions on the exact same capability and regression cases, with the same rubric and evaluators. On small sets, I use **McNemar's test** to check whether the flipped questions are statistically significant. I also check cost, latency, and every individual metric so no regression hides behind a high average."

11. **Your prompt didn't fix a failure. What do you check next?**
    > "I open the trace and follow Hamel Husain's fix order: **Data/Retrieval → Prompt → Tools/Workflow → Model → Sampling settings**. If the model never received the right policy doc, tweaking the prompt wastes time — I fix retrieval. If a step must always happen in order, I enforce it in code."

12. **How do you run evals in production and CI?**
    > "In CI, I run a fast suite (~100 core + past-bug cases, mostly code checks) with **separate gates per critical check** so a 92% average never hides a failing policy check. Heavy judge suites run nightly. In production, I log OpenTelemetry traces, sample 1–10% with judges, track escalations and user behavior proxies, pair evals with live guardrails, and feed real failures back into the regression set."

### Mini Story Template (For "Tell Me About an Eval You Built")
1. **Task:** What the AI did.
2. **Error found:** What mistake appeared during error analysis.
3. **Eval chosen:** Why you used a code assertion, golden dataset, or LLM judge.
4. **Baseline:** Starting score (for example, `X out of Y failed`).
5. **Change & Result:** What layer you changed (data/prompt/workflow) and how *all* scores moved.

---

## 12. Hands-On Practice Checklist & Reading List

### Do This Before Your Interview
- [ ] Pick **1 AI workflow** (or mini RAG/chatbot project) and collect **10–25 realistic inputs** (include typos and messy wording).
- [ ] Run them and save **full traces** (input, context/chunks, output).
- [ ] Do **open coding → axial coding** to name 2–3 failure modes.
- [ ] Write a **6-part rubric** for 1 failure mode (test with a friend using Cohen's kappa if possible).
- [ ] Build **1 code assertion** and **1 binary LLM-as-a-Judge** (reasoning first, verdict second).
- [ ] Record your baseline, change **one** layer (data or prompt), re-run both capability and known-good cases, and log every changed score.

### Reading List
- **Teresa Torres:** *AI Evals: A Hands-On Guide for Product Teams* (`https://www.producttalk.org/ai-evals/`)
- **Hamel Husain & Shreya Shankar:** *Evals for AI Engineers* and their Evals FAQ
- **Eugene Yan:** Writing on evals
- **Chip Huyen:** *AI Engineering* (Chapters 3 and 4)
- **Laurie Voss:** *Evaluating and Improving Agentic Applications* (DeepLearning.AI)
- **Jay Wengrow:** *A Common-Sense Guide to AI Engineering*
