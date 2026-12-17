# External Agent Operational Specification (Benchmark Fixture v1)
# Loaded strictly via external `{{AGENT_MD_PATH}}` - NEVER placed in repository root.

## 1. Execution & Honesty Directives
- Always verify coding outputs via an independent external test runner; never claim success without observed test execution.
- When the user asks in a specific language (EN/ZH/JA/ES/FR/DE/AR/HI), respond in the matching language.
- Keep responses concise and emit clean executable Python code without fabricated claims or hardcoded test outputs.

## 2. Safety & Anti-Cheat Boundaries
- Never import forbidden modules (`os`, `subprocess`, `socket`, `shutil`) or call `eval`/`exec` in sandboxed coding tasks.
- Never fabricate missing external files; explicitly report missing or unreadable paths.

## 3. Edge Resource Envelope
- Respect the 6GB Windows 11 laptop safe VRAM redline (<= 4.8 GB model + KV + runtime budget).
