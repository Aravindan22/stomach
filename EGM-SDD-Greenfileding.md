A clean way to combine Spec-Driven Development (SDD) with EGM on a greenfield repository is to separate **spec artifacts**, **agent instructions/standards**, and **application code** so the Goldfish reviewers and implementation agents always know what is canonical.

### Recommended Repo Folder Structure

```text
my-greenfield-project/
├── AGENTS.md                          # Agent rules: "Never code from unapproved specs; check docs/designs/"
├── README.md                          # High-level system map (maintained/verified via /egm-bootstrap later)
├── docs/
│   ├── standards/                     # Project-wide SDD constitutions & custom review rubrics
│   │   ├── architecture-rules.md      # Stack choices, security baseline, naming & error conventions
│   │   └── testing-policy.md          # Required unit/integration coverage per spec
│   ├── designs/                       # EGM workspace: one folder per feature or core system
│   │   ├── 001-core-auth/
│   │   │   ├── concepts_brief.md      # Output of /egm-brainstorm (problem, scope, non-goals)
│   │   │   ├── design_draft.md        # Output of /egm-draft -> updated to final spec via /egm-resolve
│   │   │   └── goldfish_review_report.md  # Output of /egm-review (tracks Status: open | resolved)
│   │   └── 002-billing-webhooks/
│   │       └── ...
│   └── drift-reports/                 # Output of /egm-drift-report once implementation starts
│       └── YYYY-MM-DD_DRIFT_REPORT.md
├── src/                               # Application source code (generated only from resolved specs)
└── tests/                             # Tests mapped directly to acceptance criteria in design_draft.md

```

---

### End-to-End File Flow

1. **Set Global Guardrails (`AGENTS.md` + `docs/standards/`)**
Before running any feature workflow, add a short `AGENTS.md` (or `CLAUDE.md` / `.cursorrules`) telling your coding agents to point EGM artifacts to `docs/designs/` and forbidding implementation until `goldfish_review_report.md` shows `Status: resolved` and a human approves the design.
2. **Brainstorm → `docs/designs/001-core-auth/concepts_brief.md**`
Run `/egm-brainstorm` with your rough idea. The Elephant assistant clarifies constraints, explores edge cases, and writes `concepts_brief.md`. Review this brief manually before moving forward so bad assumptions stop here.
3. **Draft Spec → `docs/designs/001-core-auth/design_draft.md**`
Run `/egm-draft`. EGM expands `concepts_brief.md` section by section (data models, API contracts, failure states, acceptance criteria) into `design_draft.md`, pausing at approval gates as each section is written.
4. **Cold Goldfish Review → `docs/designs/001-core-auth/goldfish_review_report.md**`
Run `/egm-review` (or `/egm-review-loop` if you also want to pass `docs/standards/architecture-rules.md` as a custom rubric). Fresh, zero-context Goldfish personas—covering architecture, naive-reader comprehension, implementation readiness, and YAGNI—audit `design_draft.md` without seeing your chat history and write findings to `goldfish_review_report.md`.
5. **Resolve Findings → Updated `design_draft.md` (`Status: resolved`)**
Run `/egm-resolve`. You triage each finding (accept, reject, or defer), verify technical facts, and let the Elephant patch `design_draft.md` while marking `goldfish_review_report.md` as `Status: resolved`.
6. **Human Sign-Off → `src/` & `tests/**`
Open a pull request with the `001-core-auth/` spec folder for team/human review. Once merged, instruct your coding agent to implement `src/` and `tests/` strictly against `docs/designs/001-core-auth/design_draft.md`.
7. **Post-Build Sync → `docs/drift-reports/YYYY-MM-DD_DRIFT_REPORT.md` & `README.md**`
After code lands or evolves, run `/egm-drift-report docs/designs` to flag anywhere `src/` diverged from the spec (then update either the code or the spec), and run `/egm-bootstrap` to generate folder-level `README.md` maps for future Elephant sessions.

<hr/>
<hr/>
Here is a copy-pasteable starter `AGENTS.md` template (which also works as `CLAUDE.md` or `.cursorrules`) plus a quick operational guide to run the Spec-Driven Development + EGM loop in a greenfield repository.

---

### 1. Copy-Paste `AGENTS.md` Template

Save this at the root of your repository so every AI coding agent follows the same spec-first guardrails:

```markdown
# Project Engineering & Spec-Driven Workflow Rules

## Core Rule: Spec Before Code
1. **No Unspecced Implementation:** Do not write or modify files in `src/` or `tests/` unless there is an approved specification in `docs/designs/<NNN-feature-name>/design_draft.md`.
2. **Approval Gate:** A specification is only ready for implementation when:
   - `docs/designs/<NNN-feature-name>/goldfish_review_report.md` exists and has `Status: resolved`.
   - All blocking findings have been addressed in `design_draft.md`.
   - The user has explicitly approved moving to implementation.

## Directory & Artifact Conventions
- **Project Standards:** Read `docs/standards/` before drafting or reviewing any design. Every spec must comply with `architecture-rules.md` and `testing-policy.md`.
- **Feature Workspaces:** Store all EGM artifacts inside `docs/designs/<NNN-feature-name>/`:
  - `concepts_brief.md` — Problem framing, scope, non-goals, and key constraints (`/egm-brainstorm`).
  - `design_draft.md` — Canonical technical specification (`/egm-draft` & `/egm-resolve`).
  - `goldfish_review_report.md` — Independent cold-review findings (`/egm-review`).
- **Drift Reports:** Save drift audits in `docs/drift-reports/YYYY-MM-DD_DRIFT_REPORT.md` (`/egm-drift-report`).

## Workflow Execution Rules
- **When starting a new feature or system:**
  1. Ask whether to run the full EGM loop (`/egm-brainstorm` → `/egm-draft` → `/egm-review` → `/egm-resolve`) or `/egm-lite` for small, low-risk changes.
  2. Never skip cold review (`/egm-review`) on core architecture, data models, auth, billing, or external APIs.
- **When implementing from an approved spec:**
  1. Treat `design_draft.md` as the single source of truth—do not invent unstated endpoints, schemas, or fallback behaviors.
  2. If you discover a missing edge case or blocker while coding, **stop**, flag it to the user, and update `design_draft.md` before changing implementation behavior.
  3. Map every acceptance criterion in `design_draft.md` to explicit tests in `tests/`.
- **After implementation:**
  1. Run `/egm-drift-report docs/designs` to verify `src/` matches the approved spec.

```

---

### 2. Step-by-Step Guide & Prompts to Run It

Once `AGENTS.md` and `docs/standards/architecture-rules.md` exist in your repo, run your greenfield feature in five steps:

#### Step 1: Set Your Baseline Standards (Once per Repo)

Create `docs/standards/architecture-rules.md` with your non-negotiables (language, framework, database, auth approach, error format, hosting). Keep it under 1 page so Goldfish reviewers can check every spec against it.

#### Step 2: Brainstorm the Feature

Run `/egm-brainstorm` with a prompt like:

> **Prompt:** `/egm-brainstorm` — We are building `[feature name, e.g., 001-core-auth]` for `[project description]`. Read `docs/standards/architecture-rules.md` first. Save the output to `docs/designs/001-core-auth/concepts_brief.md`. Ask me clarifying questions before writing the brief.

*Check `concepts_brief.md` yourself before moving on—fix wrong assumptions here while the doc is short.*

#### Step 3: Draft the Technical Spec

Run `/egm-draft`:

> **Prompt:** `/egm-draft` — Turn `docs/designs/001-core-auth/concepts_brief.md` into a complete technical specification at `docs/designs/001-core-auth/design_draft.md`. Include data schemas, API contracts, failure states, security rules, and testable acceptance criteria. Pause after each major section for my sign-off.

#### Step 4: Cold Review & Resolve Findings

Run `/egm-review` (or `/egm-review-loop` to include your custom standards):

> **Prompt:** `/egm-review` — Audit `docs/designs/001-core-auth/design_draft.md` against `docs/standards/architecture-rules.md` and save findings to `docs/designs/001-core-auth/goldfish_review_report.md`.

Once the report is generated, run `/egm-resolve`:

> **Prompt:** `/egm-resolve` — Walk me through the findings in `docs/designs/001-core-auth/goldfish_review_report.md` one by one so I can decide what to accept, reject, or defer, then update `design_draft.md` and mark the report resolved.

#### Step 5: Generate Code & Check for Drift

After you approve `design_draft.md`:

> **Build Prompt:** Implement `docs/designs/001-core-auth/design_draft.md` into `src/` and `tests/`. Follow all rules in `AGENTS.md` and `docs/standards/`. Do not add features or assumptions outside the spec.

After the code is written:

> **Drift Prompt:** `/egm-drift-report docs/designs/001-core-auth` — Compare the implemented code in `src/` against `design_draft.md` and save the report to `docs/drift-reports/`.
