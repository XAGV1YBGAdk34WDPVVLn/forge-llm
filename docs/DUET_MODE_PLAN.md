# NulKast-LLM Multi-LLM Conversational Mode (`/duet`) — Design & Implementation Plan

> **Status:** Draft Plan (not yet implemented)  
> **Target Modules:** `tools/nk_duet.py` (new), `tools/nk_shell.py`, `tools/nk_context.py`, `tools/nk_tools.py`, `tools/test_harness.py`

---

## 1. Goal & Core Use Cases

Add a toggleable **multi-LLM conversational mode (`/duet`)** to the `nk` CLI where two (or eventually more) LLMs converse directly in the terminal while the user watches live, pauses at any moment with **`Esc` / `Ctrl-C`**, steers with follow-up input, and optionally grants workspace tools to one or both participants.

### Primary Use Cases
1. **Builder ↔ Skeptical Reviewer (Coding):** Model A inspects/edits code and runs tests (`edit_file`, `run_command`); Model B is read-only (`read_file`, `grep_search`) and critiques diffs, edge cases, and regressions until both agree (`LGTM`).
2. **Local ↔ External API Collaboration:** Local NulKast-LLM (`qwen4-35b-a3b:q4_k_m` on `:8205`) talking to an external OpenAI-compatible endpoint (cloud API or another LAN machine) — genuinely different model families with **zero VRAM swapping**.
3. **Architecture Debate / Red-Team:** Two distinct personas (e.g., *Architect* vs. *Performance Skeptic*, or *Blue Team* vs. *Red Team*) stress-testing a design before writing code.
4. **Freeform Brainstorming:** Two models riffing on an idea for `N` rounds until the user interrupts or steers.

---

## 2. User Experience & CLI Interface

### Entering & Controlling `/duet`
```text
# Quick start (two local models or same model with two personas)
/duet qwen4 vs devstral --rounds 6
/duet qwen4 "Builder" vs qwen4 "Reviewer" --preset review --rounds 8

# Local NulKast-LLM vs external OpenAI-compatible endpoint
/duet qwen4 vs openai:gpt-5-mini --rounds 6
/duet qwen4 vs http://192.168.1.50:8205/v1/qwen4 --rounds 6

# Built-in presets
/duet --preset review     # Speaker A: Builder (full tools), Speaker B: Reviewer (read-only tools)
/duet --preset debate     # Speaker A: Proponent (no tools), Speaker B: Critic (no tools)
/duet --preset brainstorm # Speaker A: Explorer, Speaker B: Synthesizer

# Controls while in duet mode
/duet status              # Show participants, models, tool access, round count
/duet rounds <N>          # Adjust max auto-rounds per user prompt (default: 6)
/duet stop                # Exit duet mode back to standard single-agent REPL
```

### Live Interaction Loop
1. Prompt shows active duet status:
   `nk [duet qwen4↔devstral r=6 ctx:18%] > `
2. User enters a seed topic or coding task (e.g., *"Audit `scanner.py` and fix the top 2 correctness bugs"*).
3. **Speaker A** streams live with a distinct color header (`[A · qwen4 · Builder]`).
4. **Speaker B** receives Speaker A's visible response (with `<think>...</think>` stripped!) and streams live (`[B · devstral · Reviewer]`).
5. Loop alternates `A → B → A → B` until any stop condition fires:
   - **`Esc` or `Ctrl-C`:** Immediately cancels the active stream/GPU work (reusing `_EscCancelMonitor` + `TurnCancelled`) and returns to the `nk [duet ...] > ` prompt so the user can steer (*"Focus on `db.py` instead"* or *"Apply fix #2 now"*) or run `/duet stop`.
   - **Max rounds reached:** Pauses cleanly and asks for user input (or `continue` for another `N` rounds).
   - **Consensus marker (optional in `--preset review`):** Both speakers emit `[CONVERGED]` / `LGTM` after tests pass.

---

## 3. Architecture & Technical Design

### 3.1 Modularity (Zero Extra Dependencies)
Keep `tools/nk_shell.py` lean by placing duet orchestration in a dedicated stdlib-only module **`tools/nk_duet.py`**:

```text
tools/
  nk_shell.py   ── parses `/duet` commands, hands off turn loop to DuetSession
  nk_duet.py    ── Participant, ProviderEndpoint, DuetSession, presets, role-flipping
  nk_context.py ── shared SQLite WAL session log + compaction + <think> stripping
  nk_tools.py   ── WorkspaceTools (full vs read-only tool allowlist)
```

### 3.2 Participant & Endpoint Abstraction
Each `Participant` holds:
- `name`: display label (e.g. `"Builder"`, `"Reviewer"`)
- `color`: ANSI color (`C_CYAN` for A, `C_MAGENTA` for B)
- `model`: model identifier
- `endpoint`: `base_url` (defaults to local `http://127.0.0.1:8205/v1`) + optional `api_key_env` (never hardcode secrets; read from env var or `~/.nk_providers.json` with `chmod 600`)
- `system_prompt`: persona instructions + workspace context
- `tool_mode`: `"none"` | `"readonly"` (`list_dir`, `read_file`, `grep_search`, `search_history`, `read_turn`) | `"full"` (all `AGENT_TOOLS`)
- `temperature`, `max_tokens`

Because every local and external target speaks **OpenAI `/v1/chat/completions` SSE**, a single generalized `stream_openai_chat(endpoint, ...)` function handles local NulKast-LLM, Ollama, vLLM, llama.cpp, OpenRouter, OpenAI, and Gemini's OpenAI-compatible endpoint uniformly.

### 3.3 History & Role-Flipping Protocol
Each participant maintains its own clean view of the conversation so every model sees standard `system → user → assistant → user → assistant` alternation:
- When **User** speaks: appended as `{"role": "user", "content": "[User]: ..."}` to **both** A and B.
- When **Speaker A** finishes:
  - Appended to A's view as `{"role": "assistant", "content": visible_text}` (keeping A's own tool-call trace inside its turn).
  - Appended to B's view as `{"role": "user", "content": "[A · Builder]: " + visible_text}` (with A's `<think>...</think>` stripped so internal reasoning never leaks or bloats B's context!).
- When **Speaker B** finishes: symmetric mirror back to A.

### 3.4 Tool Safety & Scoping
- Add an optional `allowed_tools: set[str] | None` filter to `WorkspaceTools.execute()` and tool schema filtering (`READONLY_TOOL_NAMES = {"list_dir", "read_file", "grep_search", "search_history", "read_turn"}`).
- Respect `nk -y` / `/yes` auto-approve identically inside duet turns.
- When Speaker A mutates a file (`edit_file` / `write_file`), include a compact diff summary in the message handed to Speaker B so the Reviewer immediately sees what changed without re-reading the entire file.

---

## 4. Hardware & Performance Strategy (16 GB VRAM Hosts)

| Pairing | VRAM Behavior | Reload Latency / Turn | Best For |
|---|---|---|---|
| **Same local model, 2 personas** (`qwen4` vs `qwen4`) | Stays resident in VRAM | **0 s** (system prefix cached) | Fast local Builder ↔ Reviewer, debates |
| **Local NulKast-LLM ↔ External API** (`qwen4` vs cloud/LAN) | Local model stays resident | **0 s** | True multi-model diversity at full speed |
| **Two small local models** (if combined < 15 GB) | Future multi-slot or fast swap | **~1–2 s** | Lightweight dual-local tests |
| **Two large local models** (`qwen4-35b` vs `devstral-24b`) | Existing `AppState.load_lock` swaps cleanly | **~8–12 s** | Deep 4–6 round local cross-model audits |

**UI Transparency:** When two different large local models are paired on `:8205`, print a one-line startup note (`Note: pairing two large local models reloads weights (~8–12s) between turns; same-model personas or local↔API runs with 0s swap`).

---

## 5. Session Persistence & Export

- Reuse `~/.nk_sessions.db` (`ContextManager`) without breaking existing tables:
  - Prefix persisted duet messages or add an optional nullable `speaker TEXT` column (via the existing `PRAGMA table_info` auto-migration pattern in `nk_context.py`).
- `/export` renders a clean, readable Markdown transcript with speaker headers (`## #12 ASSISTANT [A · Builder (qwen4)]`).
- `/ctx` reports context usage for each participant independently (`A: 34% | B: 29%`), running `enforce_budget()` per participant so neither ever overflows `max_seq`.

---

## 6. Phased Implementation Roadmap

### Phase 1 — Core Local `/duet` (MVP)
- Create `tools/nk_duet.py` with `Participant`, `DuetSession`, role-flipping, `<think>` stripping between speakers, colored speaker headers, and `--rounds N`.
- Wire `/duet` and `/duet stop` into `tools/nk_shell.py` with full `Esc` / `Ctrl-C` pause-and-steer support.
- Support same-model dual-persona (`qwen4 "Architect" vs qwen4 "Skeptic"`) and two local models (`qwen4 vs devstral`).

### Phase 2 — External OpenAI-Compatible Endpoints
- Generalize `stream_chat_completion` to accept an endpoint config (`base_url`, optional `Authorization: Bearer <env>`).
- Add lightweight provider registry (`~/.nk_providers.json` + `/provider add|list|rm`) so users can reference `openai:model`, `gemini:model`, `ollama:model`, or `lan:model` cleanly without pasting URLs or keys in shell history.

### Phase 3 — Workspace-Tool Coding Presets (`--preset review`)
- Add `READONLY_TOOL_NAMES` filtering to `WorkspaceTools`.
- Implement `--preset review` (Speaker A = Builder with full tools, Speaker B = Reviewer with read-only tools + automatic diff forwarding) and convergence detection (`[CONVERGED]` / `LGTM` after tests pass).

### Phase 4 — Optional Multi-Agent `/council` (3+ Models)
- Extend `DuetSession` from 2 speakers to a round-robin or moderator-directed roster (`A → B → C → Moderator synthesis`) only if Phase 1–3 prove valuable in daily use.

---

## 7. Verification Plan

1. **Deterministic Unit Tests (`tools/test_harness.py` Layer 4):**
   - Role-flipping invariant (A's `assistant` becomes B's `user` with `<think>` stripped).
   - Read-only tool filter blocks `edit_file`, `write_file`, `run_command` for Reviewer participant.
   - Per-participant `enforce_budget()` keeps both contexts under `max_seq`.
   - `/duet` argument parser handles presets, `--rounds`, local models, and external endpoints.
2. **Live Controlling-TTY PTY Test:**
   - Start `/duet` with two personas, verify A → B alternation, press **`Esc`** mid-round to confirm clean pause back to prompt, inject a user steering message, and verify `/duet stop` restores single-agent mode.
3. **End-to-End Coding Review Test (Isolated Repo Clone):**
   - Run `/duet --preset review` on a small buggy Python repo and verify Builder edits, Reviewer critiques, and tests pass.

---

## 8. Open Decisions Before Implementation

1. **Default command name:** `/duet` (short, intuitive for 2 models) vs. `/mode duet` vs. `/arena`?
2. **First priority:** Start with **Phase 1 + Phase 3** (local Builder ↔ Reviewer coding mode first) or **Phase 1 + Phase 2** (local NulKast-LLM ↔ external API conversation first)?
3. **Provider config storage:** Keep external API keys strictly in environment variables (e.g. `OPENAI_API_KEY`, `GEMINI_API_KEY`) referenced by name in `~/.nk_providers.json` (recommended — zero secrets on disk)?
