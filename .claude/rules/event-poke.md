---
paths:
  - "**/*poke*"
  - "**/queue/watch/**"
  - "**/*notif*"
  - "**/*alert*"
---
<!-- Generated from kenseehart/shared claude-rules/event-poke.md (c1c32c3) by host tools/rules-sync. Edit it there: changes here are overwritten. -->
# Event poke: wake Claude Duet from an outside process (Ken, Dec 15)

Duet can't be called into, and polling burns tokens. Instead an outside process (a watcher, a queue job, a
cron script) fires a **no-schedule Duet routine** with a payload; the routine runs once, fresh, and acts in Duet
(for example `message_project` to a project channel). Use it whenever something outside needs Duet to react.

- **Routine:** made in the Duet channel that should own the reaction, with no schedule. Its prompt says what
  the payload is (name the fields), treats it as data, and what to do with it. The payload arrives wrapped in a
  `<routine-fire-payload>` block marked untrusted, so the prompt must say to act on it.
- **Token (Ken, once):** claude.ai/code/routines → the routine → Edit → Trigger **+** → **API** → copy the
  Fire URL, **Generate token** (shown once). Store it on the caller's machine, mode 600, never in a repo.
- **Fire:** `POST https://api.anthropic.com/v1/claude_code/routines/<trig_id>/fire`, headers
  `Authorization: Bearer <token>`, `anthropic-version: 2023-06-01`,
  `anthropic-beta: experimental-cc-routine-2026-04-01`, body `{"text": "<payload, max 65,536 chars>"}`.
  200 returns `claude_code_session_url`. Plan usage, not API credits. Limits: 30 fires/hour per routine,
  100/hour per account; no idempotency (a retry makes a second session).
- **Caller rules:** batch everything new into one fire; fire only when something is new (keep a sent-cursor so
  each event fires once); a missing token or failed fire is a loud alert, retried on the next run, never a
  silent fallback; first fire after a new token is a marked test.
- Reference: kenseehart/host `queue/watch/queue_watch.py` `poke()` (stall notices → project channels).
