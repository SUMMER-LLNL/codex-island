# codex-island

A multi-tenant harness for parallel, sandboxed Codex sessions.

Each **island** is an isolated Codex session with its own workspace, home, 
temporary directory, a potential virtual environment, and logs. 
Sessions receive their own credentials and sandbox policy, so you can
serve multiple users while keeping their environments separate.

The core is two files:

- [`codex_island/sandbox.py`](codex_island/sandbox.py): creates the session tree, writes codex's `config.toml` and the
  `sandbox-config.yaml` the pre-sandboxed codex binary reads from its cwd, and opens one SDK thread.
- [`codex_island/cli.py`](codex_island/cli.py): a codex-shaped CLI (`codex-island "prompt"` / interactive / `--json`) that
  renders the stream and appends every notification to `logs/events.jsonl`.

## Install

Requires Python 3.12 or newer. Install from PyPI after the release is published:

```bash
pip install codex-island
```

For a development checkout:

```bash
uv sync --group dev
```

This installs the `codex-island` command; Python imports use `codex_island`.
Activate `.venv` or use `uv run codex-island` when working from a checkout.

## Run

```bash
codex-island --codex-bin /path/to/sandboxed/codex "Summarize the CSV files in the workspace"
codex-island --codex-bin ... --mount-venv ~/.venvs/analysis    # mount a python venv read-only, first on the agent's PATH
codex-island --codex-bin ... --allow-read ~/data               # extra read-only roots (datasets, reference files, ...)
codex-island --codex-bin ... --allow-ip tools.example          # a host the outer sandbox may reach (repeatable)
codex-island --codex-bin ... --gpu                            # GPUs inside codex's own sandbox
codex-island --codex-bin ...                                  # interactive: Ctrl-C interrupts a turn, /quit exits
                                                              # !CMD runs a shell command without the model
codex-island --codex-bin ... --json "prompt" > events.jsonl    # raw notifications on stdout, like `codex exec --json`
codex-island --codex-bin ... --plain "prompt"                  # agent messages as raw text, not formatted Markdown
codex-island --codex-bin ... --thumbnails on "plot it"         # thumbnails of the agent's images (default: auto)
codex-island --dry-run                                        # print the generated config.toml and sandbox-config.yaml
codex-island --resume last "now plot it"                      # continue the latest session (or --resume sess_<id>)
```

Agent messages stream in as raw text while the agent writes. A completed message that uses Markdown (a
table, a heading, a list, code, bold or a link) is then shown again, formatted, in an "assistant" panel; one
that did not stream is shown formatted only. `--plain` keeps the raw text.

Each image the agent views or generates is listed, and in terminals that draw iTerm2 inline images (iTerm2,
WezTerm) shown as a thumbnail of at most 640x320 pixels and 256 KB. `--thumbnails on` sends them to any
terminal, `--thumbnails off` never does; `transcript.log` lists the images without them.

Defaults match `~/.codex/config.toml`, override with flags: `--base-url`,
`--api-key-env`, `--query-param k=v`, `-m/--model`, `--effort`. Anything else in `config.toml` can be set with
`-c key=value` exactly like `codex -c` (TOML values), e.g. `-c 'mcp_servers.sim.command="sim-mcp"'`.

Codex's start-up sync of its curated plugins is off (`features.plugins = false`): codex-island does not use
them. Turn it back on with `-c features.plugins=true`.

### `!` shell commands

In an interactive session, a line starting with `!` runs the rest as a shell command, without the model, as in
Codex's own interface: `!ls -la ..`, `!nvidia-smi | head`. It runs in the workspace through the thread's
shell (pipes, redirects and quoting work), with the agent's environment and PATH, and its output is rendered
like the agent's commands. The command and its output join the thread's history, so the model sees them on
the next turn. Ctrl-C interrupts it.

Codex runs these outside its *own* sandbox (they are the user's), so codex-island runs them only inside an
outer sandbox such as blackhole, which confines the whole app-server. Without one, a `!` line is refused
with a note. Inside blackhole a `!` command reaches what the app-server does, as in `danger-full-access`:
more than the agent's commands in `workspace-write`, but only what the policy above mounts.

## What an island looks like

```
.sessions/sess_<id>/
  sandbox-config.yaml     read by the codex wrapper (process cwd is this directory)
  codex_home/config.toml  CODEX_HOME; rollouts and sqlite land here too
  workspace/              the thread's cwd, the agent's project folder
  home/  tmp/             HOME and TMPDIR of the agent's shell commands (tmp/ is a tmpfs mount)
  bwrap-shim/bwrap        only with --gpu: passes the GPUs into codex's own sandbox (see below)
  logs/events.jsonl       every app-server notification (method + payload), including those sent outside
                          turns, such as each MCP server's start-up status
  logs/transcript.log     the rendered transcript, same as the terminal
  logs/app-server.stderr.log  everything the app-server writes to stderr (`-v stderr` also shows it)
  logs/session.json       the codex-island command line (CLI runs), codex command and
                          version, model, and the sandbox mode in effect (also written into config.toml);
                          the codex thread id, the session spec, sha256 digests of the binary,
                          sandbox-config.yaml and config.toml, and one `resumes` entry per resume
  logs/input_history      the prompts typed in interactive mode, for Up/Down recall (never in $HOME)
```

The generated policy mounts `codex_home`, `workspace` and `home` read-write, the codex binary's directory
plus every `--allow-read` root read-only, and a fresh tmpfs over `tmp`:

```yaml
mounts:
  paths:
    - "ro:/opt/codex/bin"
    - "rw:/.../sess_<id>/codex_home"
    - "rw:/.../sess_<id>/workspace"
    - "rw:/.../sess_<id>/home"
    - "tmpfs:/.../sess_<id>/tmp"
    - "tmpfs:/.../sess_<id>/logs"
```

The tmpfs over `tmp/` is empty at every launch and lives in memory: scratch files never reach the session tree
and do not survive a resume. (The `codex` wrapper bind-mounts its own state, `tmp/.codex`, over it, so that
part is kept on disk.) Without the outer sandbox the yaml is not read, and `tmp/` is an ordinary directory.

Each `--allow-ip` (`SessionSpec.allow_ips`) adds a host name or IP address to a
`network.allow_ips` block:

```yaml
network:
  allow_ips:
    - "tunnel.example"
    - "192.0.2.10"
```

Pass `--sandbox-config FILE` to use a hand-written yaml verbatim (not with `--allow-ip` or `--gpu`).

The session root is not mounted, so inside the sandbox it is an empty directory holding only the mount points
above. Blackhole masks the yaml with `/dev/null` (it shows up as a character device, `1, 3`), so the policy can
be neither read nor rewritten. `logs/` gets an empty tmpfs of its own: codex-island writes the logs from
outside the sandbox, and the tmpfs keeps them hidden even when another mount contains the session.

Two things keep this true:

- The `codex` wrapper mounts its working directory read-write (`--add rw:$SANDBOX_WORKDIR`, by default
  `$PWD`). The app-server runs in the session root, so codex-island sets `SANDBOX_WORKDIR` to the workspace;
  otherwise the whole session root, logs and shim included, would be writable and `tmp/` no tmpfs.
- A mount that contains the sessions directory, such as an editable install of a checkout holding
  `.sessions/` (through `--mount-venv`) or an `--allow-read` of a parent directory, would show every other
  session to the agent. codex-island then mounts an empty tmpfs over the sessions directory right after
  that mount, and the session's own mounts after the tmpfs, so inside the sandbox the sessions directory holds
  only this session's mount points:

  ```yaml
      - "ro:/home/me/codex-island"              # editable install of the checkout holding .sessions/
      - "tmpfs:/home/me/codex-island/.sessions" # hides every session
      - "rw:/home/me/codex-island/.sessions/sess_<id>/codex_home"
      ...
  ```

  This relies on blackhole mounting in list order, a later mount covering an earlier one at or under its
  path. A mount *inside* the sessions directory, such as `--allow-read` naming another session, is an explicit
  request: it is mounted after the tmpfs, and codex-island warns that the agent can read it.

Codex's own sandbox (bubblewrap on Linux, Seatbelt on macOS) is `workspace-write` by default, inside an outer
sandbox or not. Pass `--codex-sandbox read-only` or `danger-full-access` for another mode. An outer sandbox is
detected from the `SANDBOX_ENGINE` variable sandbox wrappers set (e.g. `blackhole`), read from the launched
process's environment; where that cannot be read (no `/proc`, as on macOS), none is assumed.

`danger-full-access` with no outer sandbox runs the agent's commands with your full user permissions. Before
starting the thread, codex-island warns and asks `Run unsandboxed anyway? [y/N]`; without a terminal to ask on
(e.g. piped input) it refuses. Pass `--dangerously-allow-unsandboxed` to run without asking. The consent is
never recorded: a resume of such a session asks again (or needs the flag again). Library callers pass
`allow_unsandboxed=True` or a `confirm_unsandboxed` callback to `Session.open`; otherwise it raises
`UnsandboxedRefused`.

### GPUs inside codex's own sandbox

Blackhole exposes the node's GPU devices, but codex's `workspace-write` and `read-only` sandboxes run each
command under bubblewrap with a fresh, minimal `/dev`, and no codex setting adds device nodes
(`writable_roots` binds paths `nodev`: they appear but cannot be opened). With `--gpu`, codex-island writes a
shim to `bwrap-shim/bwrap` in the session root, mounts it read-only and puts it first on the agent's PATH
(`shell_environment_policy.set.PATH`), where codex looks for `bwrap`. The shim re-execs the real `bwrap`
with `--dev-bind-try` for each GPU node right after codex's `--dev /dev`, so the agent's commands can open
the GPUs. Its sha256 is recorded with the other digests and checked on resume.

At every launch, resumes included, `--gpu` also gives the agent's commands:

- the GPU selection of the job: `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `GPU_DEVICE_ORDINAL`,
  `CUDA_VISIBLE_DEVICES` and `NVIDIA_VISIBLE_DEVICES`, as set where codex-island runs (codex's
  `inherit = "core"` would drop them), so the agent uses only the GPUs the allocation was given;
- the GPU tools: `$ROCM_PATH/bin` (also `ROCM_HOME`, `HIP_PATH`, `CUDA_HOME`, `CUDA_PATH`) and every directory
  on the launching PATH whose name contains `rocm`, `hip`, `cuda`, `nvidia` or `nvhpc`, after the venv and
  before the system directories (`module load rocm` first, so `rocminfo`, `rocm-smi` and `hipcc` are found).

These are passed with the thread's per-launch config, never written to `config.toml`, so a resume under a new
allocation gets that allocation's GPUs. At start-up codex-island checks that a GPU device (`/dev/kfd`,
`/dev/dri/renderD*` or `/dev/nvidia*`) is visible and warns if none is; `-v` shows the ones found, and
`logs/session.json` records them for each launch.

Under `danger-full-access` codex runs no bubblewrap and the shim goes unused; the GPUs blackhole exposes are
reachable as is.

The shim depends on codex internals: it finds `bwrap` on PATH and passes `--dev /dev` (checked with codex
0.169). If a later codex stops passing `--dev`, the shim writes a warning to the command's stderr, which the
agent sees in its output, and runs the command unchanged, so the GPUs are missing rather than the command
failing. `tests/test_gpu.py` has an integration test that runs a real codex binary's sandbox and checks that
a GPU device and the selection variables arrive; it runs where a GPU and codex are available.

### Venv mounts for your own sandboxes

`codex-island venv-mounts` prints the same read-only mounts `--mount-venv` grants, for sandboxing other
programs with blackhole: each venv, its interpreter's symlink targets and base prefix, and the source
directories of its editable installs. Several venvs are combined into one list, without duplicates.

```bash
codex-island venv-mounts ~/.venvs/server ~/.venvs/tools > venv-mounts.yaml    # mounts.paths: [ro:...]
blackhole --config venv-mounts.yaml --config my-policy.yaml -- ~/.venvs/server/bin/python app.py
codex-island venv-mounts --format paths ~/.venvs/server                       # one directory per line
```

Blackhole merges `--config` files, so the generated mounts can sit next to a hand-written policy. Run
the venv's `bin/python` directly inside the sandbox; activating the venv is not needed.

## Resuming

In a shell:

```bash
codex-island --resume sess_<id> "follow-up prompt"   # or --resume last; omit the prompt for interactive
```

When a session exits, the CLI prints the command that resumes it, as `claude` and `codex` do, e.g.,
`To continue this session, run codex-island --resume sess_<id>`. A non-default `--sessions-dir` is included as
given, so run the command from the same directory as the session.

In Python:

```python
from codex_island.sandbox import load_session

session = load_session(Path(".sessions"), "last")  # or a sess_<id>
codex, thread = await session.open(env={...})  # resumes session.thread_id
```

## License

Copyright (c) 2026, Lawrence Livermore National Security, LLC.
Produced at the Lawrence Livermore National Laboratory.

SPDX-License-Identifier: Apache-2.0

LLNL-CODE-2021559
