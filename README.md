# SID

[![SID demo video (click to watch on YouTube)](https://img.youtube.com/vi/FhVtRFA5GEg/maxresdefault.jpg)](https://youtu.be/FhVtRFA5GEg)

An agent that operates an Android virtual machine and a virtual Linux PC with DeepSeek-V4.1-Flash-1214, plus a web UI to watch and control both from your tailnet.

- Android 15 (with Play Store) on the Android Emulator (QEMU/KVM), inside Docker
- Tool-calling agent that reads the UI tree and takes screenshots when it needs to see
- Live screen in the browser; tap, swipe, scroll and type (including Japanese) by hand
- Streaming view of the model's thinking, answers and tool calls, with Markdown rendering
- Long conversations are compacted into searchable notes

The web UI and the status messages are in Japanese. The agent replies in the language of your task.

## Requirements

- Linux x86_64 with `/dev/kvm`
- Docker, usable by your user
- Tailscale (the web UI is published only on the tailnet address)
- `python3` and `curl` on the host
- An OpenAI-compatible API that serves the model with tool calling, `reasoning_content`, streaming and image input

## Setup

Create `.env` next to `run.sh`:

```sh
SID_LLM_KEY=your-api-key
SID_LLM_URL=http://host.docker.internal:8101/v1   # default
SID_MODEL=deepseek-v4.1-flash                     # default
```

Then:

```sh
./run.sh start    # also: stop | restart | status | logs
```

The first start builds the Docker image, downloads the Android SDK into `sdk/` and creates the virtual device in `avd/`. It accepts the Android SDK licenses for you, so read them first. `run.sh` prints the URL of the web UI (port 8620).

| Variable | Default | Meaning |
|---|---|---|
| `SID_PORT` | `8620` | Web UI port |
| `SID_COMPACT_TOKENS` | `65536` | Compact the history above this size |
| `SID_MAX_STEPS` | `6000` | Stop a task after this many steps |

## Using the web UI

The phone is on the left and the chat with SID is on the right.

| Action on the screen | On the phone |
|---|---|
| Click | Tap |
| Drag | Swipe |
| Mouse wheel | Scroll |
| Right click | Back |
| Keyboard (after clicking the screen) | Type |

You can send more instructions while SID is working, stop it, or take over the screen yourself.

## Architecture

```
browser ──tailnet──> container "sid" (only the web port is published)
                      ├ sid/server.py   screen streaming, manual control, chat
                      ├ sid/agent.py    agent loop ──> LLM API
                      ├ sid/device.py   gRPC (screen, touch) + adb
                      └ Android Emulator
```

| Directory | Contents |
|---|---|
| `sdk/` | Android SDK |
| `avd/` | Virtual device. Apps and data survive restarts |
| `data/` | Logs, history (`history.jsonl`) and compacted notes (`memory/`) |

## How the model is used

- **Parallel tool calls:** several actions in one turn, such as tap, type and Enter.
- **Reasoning:** `reasoning_content` stays in the history so the model can follow multi-step work.
- **Vision on demand:** the model normally gets a numbered list of UI elements. A screenshot is sent at the start of a task, when the list is too poor, or when the model asks for one. The server used during development reuses its prefix cache only while the set of images stays the same, so sending fewer images made steps much faster.
- **Only what changed:** each screen (phone and PC) is sent in full once. After that SID waits for the screen to come to rest, compares it with what the model last saw, and sends only the changed rectangles with their positions (`sid/screen.py`). A full picture is sent again when most of the screen changed or the earlier pictures were compacted away. This applies to pictures; the phone's list of UI elements is still sent in full.
- **Mid-conversation system messages:** for instructions sent while a task runs and for manual takeovers.

## Compaction and search

The × button on the phone and PC panels hides a screen and stops its video stream (the toggle buttons in the header bring it back); SID can still use both. To benchmark the changed-region mode, create `data/full_pictures` to force whole pictures.

Above `SID_COMPACT_TOKENS`, everything but the latest turns becomes a bullet list. The bullets and the original transcript are saved in `data/memory/`. SID can search them with its `search_memory` tool, and you can search them from the web UI, also after a restart. If summarizing fails, the bullets are extracted from the action history instead.

This has been tested with the real model at a threshold of 6000 tokens, not yet at the full 65536.

## Security

- **There is no authentication.** Anyone who can reach the port on your tailnet can see and control the phone. Keep this in mind before signing in to a Google account.
- The server checks the `Host` and `Origin` headers to block DNS rebinding and cross-site requests.
- `avd/` and `data/` hold the phone's data and your conversations. Do not commit or share them.

## Known issues

- The emulator has crashed with a segmentation fault from time to time, for example on Play Store pages. It now runs with `-gpu swangle -feature -Vulkan`. Eight tries on a failing page passed after the change, but the root cause is unknown. After a crash the container restarts by itself, the conversation is lost, and earlier emulator logs are kept in `data/`.
- If the model server runs out of GPU memory, SID retries. If errors persist, check the model server.

## Virtual PC

A second container (`sid-pc`) runs an XFCE desktop (1280x800) with Blender 4.5 LTS, Firefox and a terminal. It is shown next to the phone in the web UI, and both can be used at the same time.

- SID can click and type on it, run shell commands (`pc_run`) and run Python inside the open Blender window (`blender_python`).
- Files live in `pchome/`, which is `/home/sid` inside the PC.
- Rendering is done on the CPU (Mesa llvmpipe, Cycles on CPU). The container is limited to 16 CPUs and 32 GB (`SID_PC_CPUS`, `SID_PC_MEMORY` in `.env`).
- SID reaches it over a Unix socket in `data/pcsock/`, so it publishes no port.
- **The agent can run any command inside this container**, which has network access, including to services on the host that listen on all interfaces. Nothing from the host is mounted except `pchome/` and the socket directory.
- `./run.sh restart` leaves a running PC alone. Use `./run.sh restart-pc` to recreate it (unsaved work is lost).
