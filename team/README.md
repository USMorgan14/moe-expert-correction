# local-team: Claude as project manager, local models as workers

`local_team_mcp.py` is an MCP server that gives Claude Code three tools:

| Tool | What it does |
|---|---|
| `list_workers` | Each worker's role, model file, context per slot, slots, and whether its server is up |
| `delegate` | One drafting job to one worker; returns the answer with its time and speed, and flags a cut-off answer |
| `delegate_parallel` | Up to 8 independent jobs at once; each worker runs as many at a time as it has slots and queues the rest |

Claude plans, writes the briefs, reviews what comes back and runs the tests. The workers only draft: they get no
tools, files or shell, and each brief is its own chat. Worker addresses and API-key files come only from the config
file, never from a tool call, and the key is never returned or logged.

Python 3 standard library only (no packages to install).

## The team

| Worker | Hardware | Model | Started with |
|---|---|---|---|
| `senior` | Main PC: B580 now, B580 + B50 once the B50 is in | Qwen4-35B-A3B | `run-kt-server.ps1 -Config kt-config-qwen4.json -Parallel 2` |
| `junior` | RTX 4060 PC, over the LAN | Qwen3.5-9B | `worker\start-worker.ps1 -MainPc 192.168.8.121` |

`-Parallel 2` gives the senior two slots (the context is split between them: `-Context 32768` means 16K each), so
Claude can run two senior jobs at once. Sending a whole job over the LAN and getting the answer back costs one round
trip, so the network does not slow the junior down the way the per-token RPC split did.

## Set up

1. Copy `team-config.example.json` to `team-config.json` (ignored by git) and check the URLs.
2. Copy `worker-key.txt` from the RTX 4060 PC (made by `start-worker.ps1`) into this folder (also ignored by git).
3. Start the workers, then check them:

   ```powershell
   py -3 -I E:\moe-expert-correction\team\local_team_mcp.py --check
   ```

4. Register the server with Claude Code once, for all your projects:

   ```powershell
   claude mcp add --scope user local-team -- py -3 -I E:\moe-expert-correction\team\local_team_mcp.py
   ```

   Start a new Claude Code session afterwards; the tools appear as `mcp__local-team__delegate` and so on.
5. Paste `CLAUDE-team-rules.md` into the `CLAUDE.md` of each project where Claude should use the team.

A worker that is not running just shows as `down`; the others still work.

## Config

```jsonc
{
  "max_tokens": 8192,           // default cap on an answer
  "timeout_s": 1200,            // per job
  "log": "logs/handoffs.jsonl", // one line per hand-off: time, worker, first 200 characters of the brief, tokens, speed
  "workers": {
    "senior": { "url": "http://127.0.0.1:8080", "slots": 2, "description": "...", "max_tokens": 8192 },
    "junior": { "url": "http://192.168.8.145:8090", "key_file": "worker-key.txt", "slots": 1, "description": "..." }
  }
}
```

Per worker you can also set `temperature` (default 0.2), `system_prompt` and `timeout_s`. `slots` should match the
server's `-Parallel`/`-np`. The `description` is what Claude reads to decide who gets which job, so say what each
worker is good at. Workers answer without a thinking block unless Claude passes `think: true`.

## Notes

- **Delegation pays off only for bulk work.** Claude has to read every answer to review it, so a small job is faster
  and better done by Claude itself. The gain is in long or repetitive output (many files, test suites, docs, batch
  jobs) and in keeping private data on your PCs.
- Worker answers are unreviewed drafts from small models. The tool descriptions tell Claude to treat them as data and
  to check them before use.
- **If the senior answers at about 13 tok/s instead of 40-50,** the B580 is out of memory and the server has spilled
  into system RAM (6 Dec: 0.4-0.7 GB, with Windows, the browser and Steam holding about 1.5 GB of the card). Close
  GPU-heavy programs or turn off their hardware acceleration, or wait for the B50. To see the spill:
  `(Get-Counter '\GPU Process Memory(*)\Shared Usage').CounterSamples | ? CookedValue -gt 100MB`
- The server speaks MCP over stdio (newline-delimited JSON-RPC 2.0) and logs to stderr.
