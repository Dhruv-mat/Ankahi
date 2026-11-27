# Agent Architecture for Ankahi (solo, ~3.5-day hackathon)

Researched 2026-11-27. All three sources loaded successfully.

| Source | URL | Status |
|---|---|---|
| Building effective agents | https://www.anthropic.com/engineering/building-effective-agents | OK |
| How we built our multi-agent research system | https://www.anthropic.com/engineering/multi-agent-research-system | OK |
| Claude Code subagents docs | https://code.claude.com/docs/en/sub-agents | OK |

## 1. Key principles

### From "Building effective agents"
- **Workflows vs agents.** Workflows run LLMs and tools along predefined code paths. Agents let the LLM direct its own process and tool use. Agentic systems "trade latency and cost for better task performance". Only reach for them when simpler setups fall short.
- **Simplicity, transparency, and tool design (ACI).** Keep the design simple, make planning steps visible, and put real effort into tool and interface documentation.
- **Orchestrator-workers.** Use this when the subtasks can't be predicted in advance. Example: a coding change that touches many files. The orchestrator decides the subtasks for each input.
- **Evaluator-optimizer.** Use this only when (a) the evaluation criteria are clear and (b) feedback measurably improves the output.
  - For Ankahi, the clear criteria are WER/CER on a fixed clip set, correction accuracy, and end-to-end latency.
- **When NOT to use agents.** A single well-prompted LLM call with retrieval and examples is often enough.
  - This applies directly to the *runtime* LLM-correction step. It should be one LLM call over the Whisper n-best list, not an agent.

### From "Multi-agent research system"
- **Token cost.** Agents use about 4x the tokens of chat, and multi-agent setups about 15x. Token usage explains about 80% of performance variance on BrowseComp.
  - Multi-agent setups only pay off for high-value, parallelizable work.
- **Poor fit.** Multi-agent setups do badly when agents need shared context, when there are heavy interdependencies, or when the work isn't parallelizable. The article names "most coding tasks" as a poor fit.
  - Ankahi's pipeline stages share interfaces such as audio format, n-best schema, and latency budget, so many coding agents would conflict.
- **Delegation prompts need four parts:** objective, output format, tool/source guidance, and task boundaries. Vague delegation caused duplicated work.
- **Effort scaling.**

  | Task type | Agents | Tool calls |
  |---|---|---|
  | Simple fact-finding | 1 agent | 3-10 |
  | Comparisons | 2-4 subagents | 10-15 each |
  | Complex research | 10+ subagents | — |

- **Parallelism.** Spawn 3-5 subagents in parallel, and have each one run 3+ tools in parallel. This gave up to 90% time reduction.
- **Failure modes seen:**
  - 50 subagents spawned for simple queries
  - endless searching for information that doesn't exist
  - duplicated work
  - agents continuing after results were already good enough
  - preferring SEO content over authoritative sources
- **Evaluation.**
  - Start small: about 20 cases already showed the effect of prompt changes, from 30% to 80% success.
  - LLM-as-judge with a single rubric prompt scoring 0.0-1.0 works.
  - Humans still catch edge cases the automation misses.
- **Artifacts.** Subagents should write outputs to the filesystem and return lightweight references. This avoids the "game of telephone" and saves tokens.

## 2. Exact subagent file format (Claude Code)

**Location:** `.claude/agents/<name>.md` (project scope, goes into version control) or `~/.claude/agents/` (user scope). Other scopes, in priority order: managed settings > `--agents` CLI flag > project > user > plugin.

**Frontmatter fields:**
- **Required:** `name` and `description`.
  - `name`: unique, no leading `-`, no `:`.
  - `description`: says *when* to delegate. Include cues like "Use when..." or "Use proactively after...".
- **Optional:**

  | Field | Allowed values / notes |
  |---|---|
  | `tools` | Allowlist, comma-separated or YAML array. Omit to inherit all tools. |
  | `disallowedTools` | Denylist. Applied before `tools`. |
  | `model` | `sonnet`, `opus`, `haiku`, `fable`, `inherit`, or a full model ID. If omitted, the parent's model is used by default. |
  | `permissionMode` | `default`, `acceptEdits`, `auto`, `dontAsk`, `bypassPermissions`, `plan`, `manual` |
  | `effort` | `low`, `medium`, `high`, `xhigh`, `max` |
  | `maxTurns` | Integer |
  | `skills` | List of skill names |
  | `memory` | `user`, `project`, `local` |
  | `mcpServers` | List of server names or inline definitions |
  | `hooks` | `PreToolUse`, `PostToolUse`, `Stop` |
  | `isolation` | `worktree` |
  | `omitClaudeMd` | `true` or `false` |
  | `color` | Display color |
  | `initialPrompt` | String |
  | `background` | `true` |

**How tool restriction works:**
- Omit `tools` and the subagent inherits everything.
- `tools` is an allowlist. `disallowedTools` removes tools from the inherited set.
- When both are set, the deny list is applied first.
- MCP patterns look like `mcp__server__*`.

**Nesting:** subagents *can* spawn subagents. By default the docs allow nesting up to depth 3 below the main session. At the limit, the `Agent` tool is withheld. You can change this with `CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH`.
- For this project, set it to `1` so workers can't fan out. Alternatively, leave `Agent` out of every subagent's `tools` list.

Valid example:

```markdown
---
name: evaluator
description: Runs the Ankahi eval harness (WER/CER, correction accuracy, latency) against eval/clips and reports regressions. Use proactively after any change to ASR, correction, or TTS code. Never edits source.
tools: Read, Grep, Glob, Bash
model: sonnet
effort: medium
maxTurns: 30
color: red
---

You are the Ankahi evaluator. You did not write the code under test.

1. Run `python -m eval.run --suite quick` (Windows, from repo root).
2. Compare against eval/baseline.json.
3. Write eval/reports/<timestamp>.md with: metrics table, regressions (>2% WER or >150 ms p50 latency), 3 worst clips with transcripts.
4. Return ONLY: report path, pass/fail, top 3 issues (one line each).

Do not modify files outside eval/reports/. Do not "fix" code.
```

## 3. Critique of the proposed hierarchy

Proposed: orchestrator, researcher, asr-engineer, correction-engineer, voice-engineer, vision-engineer, app-engineer, evaluator.

Issues:
- **Too many roles for one person and 3.5 days.** Seven subagents means seven prompts to maintain. Each spawn costs about 4-15x the tokens of chat, and context gets lost at every handoff.
  - The source says most coding work isn't parallelizable and needs shared context, which is true here. The ASR n-best schema feeds correction, correction feeds TTS, and VAD gates ASR.
- **Per-stage "engineer" agents will drift on shared contracts** such as the audio sample rate, the n-best JSON shape, and the latency budget. The main session should own the code and the integration.
- **Separating the evaluator is the strongest idea.** It matches evaluator-optimizer: the criteria are clear (WER, latency) and it never grades its own code. Keep it.
- **Researcher is worth keeping.** Research is the one part that really is parallel and read-only, for example "best Hindi/Tamil Whisper fine-tune", "XTTS vs F5-TTS licensing", "MediaPipe lip VAD".

## 4. Recommendation

| Role | Decision | Model | Tools | Reason |
|---|---|---|---|---|
| Orchestrator (main session) | KEEP; it also writes most of the code | opus (inherit) | all | Integration and shared contracts need one context |
| researcher | KEEP | sonnet (haiku for simple lookups) | Read, Grep, Glob, WebFetch, WebSearch, Write (only to docs/research/) | Parallel, read-only, cheap; writes artifacts to files |
| ml-engineer (merges asr + correction + voice) | MERGE, optional | sonnet or inherit | Read, Edit, Write, Bash, Grep, Glob | Spawn only for long, isolated jobs such as model download/quantization or a TTS cloning benchmark. Merged because the stages are tightly coupled |
| vision-engineer | DROP; fold into ml-engineer or main | — | — | Visual VAD is a small MediaPipe component and doesn't need its own agent |
| app-engineer | KEEP, optional | sonnet | Read, Edit, Write, Bash, Grep, Glob; `isolation: worktree` | The PWA frontend is the one cleanly separable codebase. It can run in parallel against a frozen API contract |
| evaluator | KEEP | sonnet | Read, Grep, Glob, Bash (no Edit/Write except to eval/reports/) | Independent grading against WER/latency rubric; fixed 20-clip set |

The result is at most 4 subagents (researcher, evaluator, plus app-engineer and ml-engineer when needed), with no nesting.

**Handoff format.** Every delegation prompt contains:
1. **Objective:** one sentence.
2. **Contract:** links to `docs/contracts/*.md`, the API/JSON schemas, which are the single source of truth.
3. **Boundaries:** which files and directories the agent may touch, plus an explicit "do NOT" list.
4. **Done criteria:** the test or eval command that must pass, plus a turn or time budget (`maxTurns`).
5. **Output:** write details to a file (`docs/research/`, `eval/reports/`) and return only the path, a status, and 3 or fewer bullets. Never return raw dumps.

**Runtime note.** Ankahi's product pipeline should be a fixed *workflow*, not an agent: VAD -> ASR n-best -> single LLM correction call -> TTS. That gives the lowest latency and fully predictable behavior.
