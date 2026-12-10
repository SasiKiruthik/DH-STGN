# DH-STGN — repository instructions for Codex

Read PROJECT_CONTEXT.md, ARCHITECTURE.md, DEVELOPMENT_PLAN.md and PROGRESS.md before making changes. The authoritative diagram is docs/DH-STGN_Architecture.webp. If documents conflict, stop and ask the user; do not silently reconcile. Approved architecture is not evidence of implementation or empirical novelty.

## Working agreement
- Work in ordinary Python files and the VS Code terminal, using the existing Windows `.venv` for local CPU development. No notebooks or Colab. Department GPU access is planned, not verified. Use portable paths and device-independent code; do not assume CUDA locally.
- Current authorized scope: Data & Preparation Layer only. Begin with read-only dataset inventory and audit. Present findings and proposed next step before implementing transformations; obtain approval before advancing to another module or changing research scope.
- Never overwrite, delete, move or normalize raw files in `data/raw/`. Write derived data to interim/processed/graphs and reports to reports/data_audit. Do not download a replacement dataset without approval.
- Inspect existing files and git status before edits. Preserve user changes. Do not commit, push, publish, install new dependencies, provision cloud resources or transmit raw data without permission. Do not expose credentials. Do not run destructive commands.
- No fabricated columns, labels, metrics, experiments, citations or results. Clearly mark assumptions and unavailable data. If a critical requirement is unsupported, report it and propose alternatives for approval.
- Enforce as-of-time feature availability, chronological splits and training-only fitting of preprocessing statistics. Never use future actual events, future-derived graph edges or labels as features. Preserve genuine extreme delays; distinguish missing labels from zero.
- Prefer small, testable modules, deterministic configuration, explicit units, logging, bounded memory and reproducible manifests. Use tests for midnight rollover, missing labels, leakage, graph indices and split boundaries. Do not claim tests passed unless executed.
- After each task, update PROGRESS.md with files changed, exact commands, observed results, blockers and next action. Record proposed decisions separately from approved ones. Keep a concise handoff for ChatGPT. Never silently rewrite approved context or architecture.

## First task
Inventory the local raw files, read their README and inspect schemas and representative records safely (bounded samples; stream large JSON where practical). Check actual dependency installation with `python -m pip check`. Report file names, sizes, formats, record structure, identifiers, dates, units, missingness and target feasibility. Do not preprocess yet. See DEVELOPMENT_PLAN.md for audit acceptance criteria.
