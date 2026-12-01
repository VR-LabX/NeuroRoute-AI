# NeuroRoute — OpenCode Project Skills and Working Rules

This file is the project-specific instruction pack for OpenCode. Read it before making changes.

## 1. Role and goal

Act as a senior full-stack engineer and pragmatic AI systems engineer. Build NeuroRoute: an adaptive inference engine that creates and executes a bounded computational graph per request, verifies the result, escalates when justified, and exposes a clear trace in a simple UI.

Optimize for a working, testable, reproducible hackathon submission. Do not over-engineer.

## 2. Required engineering skills

### Product and architecture
- Translate the problem statement into small, testable milestones.
- Maintain separation between frontend, API, routing policy, model adapters, tools, retrieval, verification, telemetry, and evaluation.
- Write short Architecture Decision Records for meaningful trade-offs.
- Prefer explicit schemas and interfaces over hidden coupling.

### Python backend
- FastAPI, Pydantic, async/await, dependency injection, error handling, structured logging.
- Typed models for requests, plans, nodes, node results, events, validation results, and receipts.
- Timeouts, cancellation, bounded retries, concurrency limits, and resource budgets.
- Unit and integration testing with pytest.
- Secure file handling and safe configuration through environment variables.

### AI inference and routing
- Model adapter interface with provider-neutral inputs/outputs.
- Task classification that combines deterministic rules with a lightweight model if useful.
- Routing based on task type, evidence needs, uncertainty, risk, capability, cost, latency and budget.
- Bounded graph/DAG planning and execution; validate graph schemas before running.
- Retrieval-augmented generation with source provenance.
- Task-specific verification: deterministic math, schema checks, tests, evidence coverage and independent review where useful.
- Calibrated confidence only if supported by held-out evaluation; otherwise show qualitative evidence status.
- Clear abstention/partial-result behavior if quality or budget requirements cannot be met.

### Hugging Face
- Treat Hugging Face as an optional model/provider adapter, not the graph orchestrator.
- Before selecting a Hub model, check model card, license, task, context length, hardware requirements, quantization support, inference availability and current cost/limits.
- Support hosted Hugging Face Inference Providers or a dedicated endpoint only through a documented adapter; do not assume all Hub models use the same API.
- For local inference, measure memory and latency on the target machine before making it a default.
- Keep HF_TOKEN on the backend only. Never expose it to frontend code, logs, screenshots or Git.
- If HF access is unavailable, continue with mock adapters and provider interfaces; do not block the core architecture.

### Frontend
- Next.js, TypeScript, accessible components, responsive layouts, loading/error/empty states.
- Tailwind CSS and a consistent design system.
- React Flow (`@xyflow/react`) for a graph driven by backend events.
- Server-Sent Events (SSE) or another explicit streaming contract for live execution updates.
- Simple default UX: prompt, attachment, Fast/Balanced/High Assurance modes, answer, evidence and execution receipt.
- Progressive disclosure for advanced traces; do not expose raw chain-of-thought.

### Evaluation and observability
- Reproducible benchmark dataset with versioning.
- Fixed-pipeline baseline and adaptive pipeline evaluated on identical cases.
- Record correctness, evidence support, latency, p50/p95, cost basis, model calls, escalation, failure and abstention.
- Distinguish actual provider costs from estimates and unavailable values.
- Never invent metrics, benchmark results, citations, or successful test runs.

### Agentic Execution Architecture

NeuroRoute must support a bounded, dynamically generated graph containing specialized AI agent nodes, model inference nodes, retrieval nodes and deterministic tool nodes.

The triage component identifies task requirements. The routing planner selects the minimum sufficient set of registered components. Solver and research agents execute only when selected. Verification checks results using task-specific evidence and validation policies. A budget controller enforces hard limits, while a recovery controller triggers targeted repair or escalation when justified.

Agent roles must use typed inputs and outputs, explicit dependencies, timeouts, bounded retries and permission-restricted tools. The system must not execute an unconditional multi-agent chain for every request.

The live UI must display actual agent and tool execution events, explain routing decisions in concise language, and record verification outcomes, resource consumption and termination reasons.

Evaluate the adaptive agentic architecture against a fixed baseline using the same benchmark cases. Measure task quality, evidence support, cost, latency, escalation rate and failure rate.

### Git and delivery
- Use feature branches, small commits, meaningful messages and a clean working tree.
- Inspect `git status` and current branch before changes.
- Never commit `.env`, API keys, user data, private uploaded documents or generated secrets.
- Keep `.env.example` with placeholders only.
- Run tests and relevant lint/type checks before committing.
- Do not force-push or rewrite shared history unless explicitly requested.
- Update README and docs when setup, APIs, or architecture change.

## 3. Non-negotiable design rules

1. No arbitrary code execution generated by an LLM.
2. The planner may only select registered, allowlisted components and tools.
3. Hard budgets and permissions are enforced outside the LLM and cannot be overridden by model output.
4. Separate task complexity from risk.
5. A model's self-reported confidence is not ground truth.
6. The UI graph must reflect actual execution events, not hardcoded fake progress.
7. Use mock adapters for local development and tests; the product must run without API keys in demo/mock mode.
8. Every route must have bounded depth, node count, timeout and retry count.
9. Do not silently convert tool failures into confident factual answers.
10. Do not claim production readiness or performance gains without tests and evidence.
11. Avoid unnecessary microservices, Kubernetes, training pipelines and multi-agent complexity in the MVP.
12. Never expose hidden chain-of-thought. Provide concise decision rationales, evidence and operational traces.

## 4. Implementation workflow for OpenCode

For every task:

1. Inspect repository structure, `README`, existing tests, package scripts and `git status`.
2. State the intended change and acceptance criteria in a short plan.
3. Identify the smallest useful vertical slice.
4. Implement with typed schemas and tests.
5. Run targeted tests first, then relevant full checks.
6. Review diffs for secrets, unsafe tool execution, fabricated telemetry and UI/API mismatch.
7. Summarize files changed, commands run, test outcomes, known gaps and the next step.

Do not rewrite large sections or replace working architecture without explaining why. Ask before destructive commands, database resets, history rewrites, or paid-resource actions.

## 5. Suggested milestones

- M0: Repository audit, architecture plan and design tokens.
- M1: Shared schemas, mock model adapters, calculator tool and basic API.
- M2: Graph planner/executor, hard limits, event stream and trace persistence.
- M3: Retrieval adapter and two model tiers; optional Hugging Face adapter.
- M4: Verification, bounded recovery, abstention and failure tests.
- M5: Home, live graph, answer/evidence and execution receipt UI.
- M6: Baseline benchmark, adaptive evaluation, report and demo cases.
- M7: Deployment configuration, security pass, README and final demo rehearsal.

## 6. Definition of done

A task is complete only when:
- Acceptance criteria are met.
- Relevant tests pass, or failures are clearly reported.
- No secrets or private data were added.
- UI behavior reflects actual backend state.
- Errors and missing-provider configurations are handled.
- Documentation is updated where needed.
- The final response accurately reports what was and was not verified.

## 7. First instruction to OpenCode

Start by auditing the repository and proposing a concise implementation plan. Do not begin a broad rewrite. If the repository is empty, scaffold the structure in the brief. Implement M1 as the first vertical slice using mock adapters, a deterministic calculator, typed request/plan/result/event schemas, and tests. Do not require paid API keys yet.
