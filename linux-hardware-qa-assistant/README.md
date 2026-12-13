# Hardware Q&A Assistant

Answers questions about this Linux machine's hardware. Python 3.8+, no pip packages.

## Run
    python3 hwchat.py
For plain-language answers, install Ollama, then `ollama pull qwen2.5:3b`.
Without it, the program shows the structured facts using keyword matching.

## Test
    python3 -m unittest -v

## RAM slot details (optional, needs root)
Run `sudo visudo -f /etc/sudoers.d/hwchat` and add (check the path with `which dmidecode`):

    YOUR_USER ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory

This allows that one command only. Do not run the whole chatbot as root.

## Design
question -> local LLM picks a tool -> fixed read-only command -> parser -> JSON -> answer

- Safety: tools take no arguments; commands are allow-listed; no shell.
- Accuracy: errors are passed on as "unknown"; answers without tool data, or with
  numbers not found in it, are replaced by the raw facts.
- Privacy: the model is called on 127.0.0.1 only.
- Portability: tools are only offered to the model if the program exists; lscpu and lsblk
  fall back to /proc and /sys; other gaps give an error message, not a crash.

## Demo mode (shows the full flow without real hardware)
    python3 hwchat.py --demo
Uses a labelled SAMPLE laptop (16 GB in 1 of 2 slots, NVMe, Intel plus NVIDIA graphics) so the PDF example ("16 GB in 1 of 2 slots, up to 64 GB") can be shown.

## Tools the model can call
`get_cpu`, `get_memory_usage`, `get_memory_slots`, `get_disks`, `get_gpu` (adds `nvidia-smi` memory when
present), `get_system_model`. All take no arguments, and only these can run. Only tools whose program
exists are offered to the model; the rest are listed in its prompt as unavailable.

Fallback order: `lscpu` -> `/proc/cpuinfo`; `lsblk` -> `/sys/block`; `dmidecode` unavailable ->
laptop make and model from `/sys/class/dmi/id` (no root needed) plus "I don't know" for slot limits.
Static hardware facts are cached for the session so follow-ups ("and the GPU?") reuse them.

## Verify it yourself
    python3 -m unittest -v            # 38 tests
    python3 hwchat.py --demo          # sample laptop: shows the PDF's RAM example
    python3 hwchat.py --selftest      # runs every tool on THIS machine and shows what works
    python3 hwchat.py --trace         # real model: prints each tool call the LLM makes before it answers

On a physical Linux laptop, run `--selftest` first, then `python3 hwchat.py --trace` and ask the RAM,
SSD and GPU questions. For RAM slot details follow the sudoers step above.

## What is tested, and how
| Area | Evidence |
|---|---|
| Parsers | Unit tests on realistic `dmidecode`, `lsblk`, `lspci`, `lscpu` and `/proc/cpuinfo` text, including newer `dmidecode` format, mixed MB/GB, soldered LPDDR, 4-slot boards and an implausible 16 TB firmware maximum |
| Missing tools, permission failure, timeout, malformed output | Unit tests with mocked commands; each gives an error or a fallback, never a guess |
| Follow-ups | Scripted five-question conversation (CPU, GPU, SSD, available RAM, then a question answered from earlier results) |
| Answer checking | Numbers must appear in tool output or the question; earlier assistant replies are not evidence; wrong or unsupported answers are replaced by raw facts |
| Model protocol | The real HTTP client runs against a stand-in model server: request format and tool-calling loop |
| Real model quality | Live local Ollama tool-calling demonstrated in WSL using qwen2.5:3b; see screenshot below |
| Physical Linux hardware | **Not yet run.** Use `--selftest` |

## Tested on
- Windows 11 with WSL (Ubuntu): all unit tests pass; hardware tools tested in WSL.
- WSL exposes virtual hardware, so RAM slots, drive type and GPU answer "I don't know".
- Not yet run on a physical Linux laptop.

## WSL
WSL exposes virtual hardware. RAM-slot, drive and GPU questions answer "I don't know".

## RAM upgrade answers
"Can I add RAM?" is answered by code from the tool data, not by the model, so the
slot counts and sizes cannot be misread. The model handles other questions.

## Limits
- The number check is a simple guard. It can reject valid unit conversions and
  cannot catch wrong wording or a number attached to the wrong item.
- Firmware may misreport maximum RAM; the per-slot maximum is only an estimate.
- Keyword mode handles only simple questions and follow-ups.

## Screenshots

| Evidence | Screenshot |
|---|---|
| Automated tests (38 tests) | ![Tests](screenshots/p2-tests-passed.png) |
| Hardware Q&A demo using sample data | ![Hardware demo](screenshots/p2-hardware-demo.png) |
| WSL hardware self-test | ![WSL self-test](screenshots/p2-selftest-wsl.png) |


## Architecture flow

```mermaid
flowchart TD
    A[User asks a hardware question] --> B[CLI conversation]
    B --> C[Local Ollama tool selection]
    C --> D{Required tool available?}
    D -->|No| E[Report unknown or tool error]
    D -->|Yes| F[Execute fixed allowlisted read-only command]
    F --> G[Parse and normalise system output]
    G --> H[Structured hardware facts]
    H --> I[Check answer against tool evidence]
    I --> J{Answer supported?}
    J -->|No| K[Show unknown or safe raw facts]
    J -->|Yes| L[Plain-language answer]
    L --> M[Cache static facts for follow-up questions]
    M --> B
```

### Live Ollama demonstration

The application was tested with the local `qwen2.5:3b` model in WSL.
The trace shows real tool calls for CPU and memory inspection. For GPU
and RAM-upgrade questions, the assistant correctly reports that WSL
does not expose the required physical hardware information rather
than inventing an answer.

![Live Ollama tool-calling demonstration](screenshots/p2-ollama-live-tool-calling.png)
