"""Read-only hardware tools. The model picks a tool by name; it never writes commands."""
import json, os, platform, re, shutil, subprocess

# The only commands this program can run. Fixed arguments, no shell.
COMMANDS = {
    "lscpu": ["lscpu"],
    "lsblk": ["lsblk", "-J", "-b", "-d", "-o", "NAME,MODEL,SIZE,TRAN,ROTA,TYPE"],
    "lspci": ["lspci", "-mm"],
    "dmidecode": ["dmidecode", "-t", "memory"],
    "nvidia-smi": ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
}

DEMO = os.environ.get("HW_DEMO") == "1"  # sample laptop, for showing the full flow

DEMO_OUTPUT = {
    "lscpu": "Architecture: x86_64\nCPU(s): 8\nModel name: Intel(R) Core(TM) i5-1135G7\n"
             "Core(s) per socket: 4\nSocket(s): 1\n",
    "lsblk": '{"blockdevices":[{"name":"nvme0n1","model":"Sample NVMe 512GB",'
             '"size":512110190592,"tran":"nvme","rota":false,"type":"disk"}]}',
    "lspci": '00:02.0 "VGA compatible controller" "Intel Corporation" "Iris Xe Graphics" -r8c "" ""\n'
             '01:00.0 "3D controller" "NVIDIA Corporation" "GA107M [GeForce RTX 3050 Mobile]" -ra1 "" ""\n',
    "nvidia-smi": "NVIDIA GeForce RTX 3050, 4096 MiB\n",
    "dmidecode": "Handle 0x1, DMI type 16\nPhysical Memory Array\n\tUse: System Memory\n"
                 "\tMaximum Capacity: 64 GB\n\tNumber Of Devices: 2\n\n"
                 "Handle 0x2, DMI type 17\nMemory Device\n\tSize: 16 GB\n\tLocator: DIMM A\n"
                 "\tType: DDR4\n\tSpeed: 3200 MT/s\n\n"
                 "Handle 0x3, DMI type 17\nMemory Device\n\tSize: No Module Installed\n"
                 "\tLocator: DIMM B\n",
}

def run(key):
    """Return (output, error). Exactly one of them is None."""
    if DEMO:
        return DEMO_OUTPUT[key], None
    argv = list(COMMANDS[key])
    path = shutil.which(argv[0], path="/usr/sbin:/usr/bin:/sbin:/bin")
    if not path:
        return None, f"{argv[0]} is not installed"
    argv[0] = path
    if key == "dmidecode" and os.geteuid() != 0:
        argv = ["sudo", "-n"] + argv  # never prompts for a password
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=10,
                           env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, str(e)
    if p.returncode != 0:
        why = "needs root permission" if key == "dmidecode" else p.stderr.strip()
        return None, f"{key} failed: {why}"
    return p.stdout, None

def is_wsl():
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False

def gb(n):
    return round(n / 1024**3, 1)

def parse_cpu(text):
    d = dict(l.split(":", 1) for l in text.splitlines() if ":" in l)
    d = {k.strip(): v.strip() for k, v in d.items()}
    if not d.get("Model name") and not d.get("CPU(s)"):
        raise ValueError("no CPU fields in lscpu output")
    return {"model": d.get("Model name"), "architecture": d.get("Architecture"),
            "logical_cpus": d.get("CPU(s)"), "cores_per_socket": d.get("Core(s) per socket"),
            "sockets": d.get("Socket(s)")}

def parse_disks(text):
    out = []
    for d in json.loads(text)["blockdevices"]:
        if d.get("type") != "disk" or d["name"].startswith(("loop", "ram", "zram")):
            continue
        rota = d.get("rota") in (True, "1")
        out.append({"name": d["name"], "model": d.get("model"),
                    "size_gb": gb(int(d["size"])), "interface": d.get("tran"),
                    "is_nvme": d.get("tran") == "nvme" or d["name"].startswith("nvme"),
                    "rotational": rota})
    return out

def parse_gpus(text):
    out = []
    for line in text.splitlines():
        f = re.findall(r'"([^"]*)"', line)
        if len(f) >= 3 and any(c in f[0] for c in ("VGA", "3D controller", "Display")):
            out.append({"vendor": f[1], "model": f[2]})
    return out

def to_gb(s):
    m = re.match(r"(\d+)\s*(MB|GB|TB)", s or "")
    if not m:
        return None
    return int(m[1]) * {"MB": 1 / 1024, "GB": 1, "TB": 1024}[m[2]]

SOLDERED = {"Row Of Chips", "Chip", "Die"}   # SMBIOS form factors that are not removable sticks
MAX_PLAUSIBLE_GB = 1024                     # some firmware reports nonsense such as 16 TB

def parse_dmi(text):
    slots, max_gb, count, arrays = [], 0, 0, 0
    for block in text.split("\n\n"):
        lines = [l.strip() for l in block.splitlines()]
        d = dict(l.split(": ", 1) for l in lines if ": " in l)
        if "Physical Memory Array" in lines and d.get("Use") == "System Memory":
            arrays += 1
            max_gb += to_gb(d.get("Maximum Capacity")) or 0
            count += int(d.get("Number Of Devices", 0))
        if "Memory Device" in lines:
            slots.append({"slot": d.get("Locator"), "size_gb": to_gb(d.get("Size")),
                          "type": d.get("Type"), "speed": d.get("Speed"),
                          "form_factor": d.get("Form Factor")})
    if not arrays and not slots:
        raise ValueError("no memory information found")
    used = [s for s in slots if s["size_gb"]]
    sane_max = max_gb if 0 < max_gb <= MAX_PLAUSIBLE_GB else None
    return {"installed_gb": sum(s["size_gb"] for s in used) or None,
            "slots_total": count or None, "slots_used": len(used) if slots else None,
            "board_max_gb": sane_max, "board_max_reported_gb": max_gb or None, "modules": used,
            "slots_free": count - len(used) if count and slots else None,
            "estimated_max_per_slot_gb": sane_max // count if sane_max and count else None,
            "soldered": bool(used) and all(m["form_factor"] in SOLDERED for m in used),
            "note": "Maximum is what firmware reports. Check the maker's manual; "
                    "soldered RAM can appear as a slot. Per-slot figure is "
                    "board maximum divided by slots, an estimate."}

def cpu_fallback(text=None):
    """Used when lscpu is missing or unreadable: build the same fields from /proc/cpuinfo."""
    if text is None:
        try:
            with open("/proc/cpuinfo") as f:
                text = f.read()
        except OSError as e:
            return {"error": str(e)}

    def field(block, key):
        for line in block.splitlines():
            k, _, v = line.partition(":")
            if k.strip().lower() == key:
                return v.strip()
        return None
    procs = [b for b in text.split("\n\n") if field(b, "processor") is not None]
    if not procs:
        return {"error": "no processor information in /proc/cpuinfo"}
    first = procs[0]
    sockets = {field(b, "physical id") for b in procs if field(b, "physical id") is not None}
    return {"model": field(first, "model name") or field(first, "hardware") or field(first, "model"),
            "architecture": platform.machine() or None, "logical_cpus": str(len(procs)),
            "cores_per_socket": field(first, "cpu cores"), "sockets": str(len(sockets) or 1)}

def disks_fallback():
    """Used when lsblk is missing: read /sys/block."""
    out = []
    try:
        for name in sorted(os.listdir("/sys/block")):
            if name.startswith(("loop", "ram", "zram")):
                continue
            def rd(p):
                with open(f"/sys/block/{name}/{p}") as f:
                    return f.read().strip()
            out.append({"name": name, "model": None, "size_gb": gb(int(rd("size")) * 512),
                        "interface": None, "is_nvme": name.startswith("nvme"),
                        "rotational": rd("queue/rotational") == "1"})
    except (OSError, ValueError) as e:
        return {"error": str(e)}
    return out

def parse_nvidia(text):
    out = []
    for line in text.strip().splitlines():
        name, _, mem = line.partition(",")
        m = re.match(r"\s*(\d+)\s*MiB", mem)
        out.append({"name": name.strip(), "vram_mb": int(m[1]) if m else None})
    return out

def system_model():
    """Laptop make and model from /sys/class/dmi/id (readable without root).
    Used as a fallback when dmidecode cannot be run, so the user at least gets the model to look up."""
    info = {}
    for key, fname in (("vendor", "sys_vendor"), ("model", "product_name"), ("version", "product_version")):
        try:
            with open(f"/sys/class/dmi/id/{fname}") as f:
                info[key] = f.read().strip()
        except OSError:
            info[key] = None
    if DEMO:
        return {"vendor": "Sample Vendor", "model": "Sample Laptop 15", "version": "1.0"}
    if not any(info.values()):
        return {"error": "the system model is not exposed on this machine"}
    return info

def _command_tool(key, parser, fallback=None):
    def tool():
        text, err = run(key)
        if err:
            if fallback and "not installed" in err:
                return fallback()
            return {"error": err}
        try:
            return parser(text)
        except (ValueError, KeyError) as e:
            if fallback:
                return fallback()
            return {"error": f"could not parse {key} output: {e}"}
    return tool

def memory_usage():
    if DEMO:
        return {"usable_total_gb": 15.5, "available_gb": 9.2}
    try:
        with open("/proc/meminfo") as f:
            d = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in f}
        return {"usable_total_gb": gb(d["MemTotal"]), "available_gb": gb(d["MemAvailable"])}
    except (OSError, KeyError, ValueError) as e:
        return {"error": str(e)}

def _physical_only(tool, what):
    """WSL exposes virtual devices, so don't report them as the laptop's hardware."""
    def wrapped():
        if is_wsl() and not DEMO:
            return {"error": f"WSL shows only virtual hardware, so {what} can't be checked. "
                             "Run this on real Linux."}
        return tool()
    return wrapped

def gpu_tool():
    """GPU names from lspci, plus memory from nvidia-smi when an NVIDIA driver is present."""
    base = _command_tool("lspci", parse_gpus)()
    if isinstance(base, list):
        text, err = run("nvidia-smi")
        if not err:
            try:
                return {"gpus": base, "nvidia_smi": parse_nvidia(text)}
            except ValueError:
                pass
    return base

TOOLS = {
    "get_cpu": (_command_tool("lscpu", parse_cpu, lambda: cpu_fallback()), "CPU model and core counts"),
    "get_memory_usage": (memory_usage, "How much RAM there is and how much is free"),
    "get_memory_slots": (_physical_only(_command_tool("dmidecode", parse_dmi), "RAM slots and upgrade limits"),
                         "RAM slots, modules, maximum capacity, upgrade options"),
    "get_disks": (_physical_only(_command_tool("lsblk", parse_disks, lambda: disks_fallback()), "your real drive type"), "Drives, sizes, SSD/HDD, NVMe"),
    "get_system_model": (_physical_only(system_model, "your laptop model"), "Laptop make and model"),
    "get_gpu": (_physical_only(gpu_tool, "your real GPU"), "Graphics cards"),
}

REQUIRES = {"get_memory_slots": "dmidecode", "get_gpu": "lspci"}

def available_tools():
    """Only offer the model tools whose program exists on this distro."""
    return {n: t for n, t in TOOLS.items()
            if DEMO or REQUIRES.get(n) is None
            or shutil.which(REQUIRES[n], path="/usr/sbin:/usr/bin:/sbin:/bin")}


def selftest():
    """Run every tool once and show what works on THIS machine. Useful on a new laptop or distro."""
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()} ({platform.machine()})")
    root = os.geteuid() == 0 if hasattr(os, "geteuid") else "n/a"
    print(f"WSL: {is_wsl()}   running as root: {root}   sample data: {DEMO}")
    for prog in ("lscpu", "lsblk", "lspci", "dmidecode", "nvidia-smi", "sudo"):
        print(f"  {prog:<11}", shutil.which(prog, path="/usr/sbin:/usr/bin:/sbin:/bin") or "not found")
    failures = 0
    for name, (fn, _) in TOOLS.items():
        r = fn()
        if isinstance(r, dict) and "error" in r:
            failures += 1
            print(f"[FAIL] {name}: {r['error']}")
        else:
            print(f"[ ok ] {name}: {json.dumps(r)[:220]}")
    print(f"{len(TOOLS) - failures} of {len(TOOLS)} tools returned data.")
    return failures
