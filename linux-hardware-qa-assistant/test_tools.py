import contextlib, http.server, io, json, os, subprocess, threading, unittest
from unittest import mock
import tools, hwchat

DMI = """Handle 0x1, DMI type 16
Physical Memory Array
\tUse: System Memory
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x2, DMI type 17
Memory Device
\tSize: 16 GB
\tLocator: DIMM A
\tType: DDR4

Handle 0x3, DMI type 17
Memory Device
\tSize: No Module Installed
\tLocator: DIMM B
"""

class Tests(unittest.TestCase):
    def setUp(self):
        hwchat.clear_cache()

    def test_memory(self):
        r = tools.parse_dmi(DMI)
        self.assertEqual((r["installed_gb"], r["slots_used"], r["slots_total"],
                          r["board_max_gb"]), (16, 1, 2, 64))
        self.assertEqual((r["slots_free"], r["estimated_max_per_slot_gb"]), (1, 32))

    def test_nvme(self):
        r = tools.parse_disks('{"blockdevices":[{"name":"nvme0n1","model":"X",'
            '"size":512110190592,"tran":"nvme","rota":false,"type":"disk"}]}')
        self.assertTrue(r[0]["is_nvme"])

    def test_gpu(self):
        r = tools.parse_gpus('00:02.0 "VGA compatible controller" "Intel" "UHD 620" "" ""')
        self.assertEqual(r[0]["model"], "UHD 620")

    def test_unknown_tool_rejected(self):
        self.assertIn("error", hwchat.call_tool("rm -rf /"))

    def test_wsl_refuses_without_model(self):
        with mock.patch.object(tools, "is_wsl", return_value=True), \
             mock.patch.object(hwchat, "ask_model", side_effect=AssertionError):
            for q in ("Can I add more RAM?", "Is my SSD NVMe?", "And what about the GPU?"):
                self.assertTrue(hwchat.answer_with_model([], q).startswith("I don't know"))

    def test_demo_matches_pdf_example(self):
        with mock.patch.object(tools, "DEMO", True):
            r = tools.TOOLS["get_memory_slots"][0]()
        self.assertEqual((r["installed_gb"], r["slots_used"], r["slots_total"],
                          r["board_max_gb"], r["slots_free"]), (16, 1, 2, 64, 1))

    def test_missing_lsblk_uses_sys_fallback(self):
        with mock.patch.object(tools, "is_wsl", return_value=False), \
             mock.patch.object(tools, "run", return_value=(None, "lsblk is not installed")), \
             mock.patch.object(tools, "disks_fallback", return_value=[{"name": "sda"}]):
            self.assertEqual(tools.TOOLS["get_disks"][0](), [{"name": "sda"}])

    def test_missing_dmidecode_is_hidden_from_model(self):
        with mock.patch.object(tools.shutil, "which", return_value=None):
            self.assertNotIn("get_memory_slots", tools.available_tools())

    def test_upgrade_answer_is_exact_and_skips_model(self):
        with mock.patch.object(tools, "DEMO", True), \
             mock.patch.object(hwchat, "ask_model", side_effect=AssertionError):
            a = hwchat.answer_with_model([], "Can I add more RAM, and how much?")
        self.assertIn("16 GB in 1 of 2 slots", a)
        self.assertIn("up to 64 GB", a)
        self.assertIn("1 more stick(s) of up to about 32 GB", a)
        self.assertNotIn("2 slots available", a)

    def test_nvidia_parser_and_gpu_tool(self):
        self.assertEqual(tools.parse_nvidia("NVIDIA RTX 3050, 4096 MiB\n"),
                         [{"name": "NVIDIA RTX 3050", "vram_mb": 4096}])
        with mock.patch.object(tools, "DEMO", True):
            r = tools.TOOLS["get_gpu"][0]()
        self.assertEqual(r["nvidia_smi"][0]["vram_mb"], 4096)
        self.assertEqual(r["gpus"][0]["model"], "Iris Xe Graphics")

    def test_static_results_are_cached_for_follow_ups(self):
        calls = []
        with mock.patch.dict(tools.TOOLS, {"get_gpu": (lambda: calls.append(1) or [{"model": "X"}], "gpu")}), \
             mock.patch.object(tools, "DEMO", True):
            hwchat.call_tool("get_gpu")
            hwchat.call_tool("get_gpu")
        self.assertEqual(len(calls), 1)

    def test_slots_failure_falls_back_to_laptop_model(self):
        def fake(name):
            return ({"error": "dmidecode needs root"} if name == "get_memory_slots"
                    else {"vendor": "Dell", "model": "XPS 13"})
        with mock.patch.object(hwchat, "call_tool", side_effect=fake):
            msg = hwchat.unknown(["get_memory_slots"])
        self.assertIn("I don't know", msg)
        self.assertIn("Dell XPS 13", msg)

DMI_4_SLOTS = """# dmidecode 3.4
Getting SMBIOS data from sysfs.

Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 4

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tSize: 8 GB
\tForm Factor: SODIMM
\tLocator: DIMM A
\tType: DDR4
\tSpeed: 3200 MT/s
\tVolatile Size: 8 GB
\tNon-Volatile Size: None

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tSize: 8192 MB
\tForm Factor: SODIMM
\tLocator: DIMM B
\tType: DDR4

Handle 0x0013, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tForm Factor: SODIMM
\tLocator: DIMM C

Handle 0x0014, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tForm Factor: SODIMM
\tLocator: DIMM D
"""

DMI_SOLDERED = """Handle 0x0001, DMI type 16
Physical Memory Array
\tUse: System Memory
\tMaximum Capacity: 16 GB
\tNumber Of Devices: 2

Handle 0x0002, DMI type 17
Memory Device
\tSize: 8 GB
\tForm Factor: Row Of Chips
\tLocator: Controller0-ChannelA
\tType: LPDDR5

Handle 0x0003, DMI type 17
Memory Device
\tSize: 8 GB
\tForm Factor: Row Of Chips
\tLocator: Controller0-ChannelB
\tType: LPDDR5
"""

DMI_BOGUS_MAX = DMI_4_SLOTS.replace("Maximum Capacity: 64 GB", "Maximum Capacity: 16 TB")

CPUINFO_X86 = """processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i5-1135G7 @ 2.40GHz
physical id\t: 0
cpu cores\t: 4

processor\t: 1
model name\t: Intel(R) Core(TM) i5-1135G7 @ 2.40GHz
physical id\t: 0
cpu cores\t: 4
"""

def call(name):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": {}}}]}

def say(text):
    return {"role": "assistant", "content": text}

def scripted(*messages):
    it = iter(messages)
    return lambda m: next(it)

class Base(unittest.TestCase):
    def setUp(self):
        hwchat.clear_cache()

class FollowUps(Base):
    def chat(self, history, question, *script):
        with mock.patch.object(hwchat, "ask_model", side_effect=scripted(*script)):
            return hwchat.answer_with_model(history, question)

    def test_maximum_after_disk_question_is_not_a_ram_answer(self):
        history = [{"role": "system", "content": hwchat.SYSTEM}]
        with mock.patch.object(tools, "DEMO", True):
            self.chat(history, "Is my SSD NVMe?", call("get_disks"), say("Yes, nvme0n1 is NVMe."))
            a = self.chat(history, "What about its maximum capacity?", call("get_disks"),
                          say("The disk nvme0n1 is 476.9 GB."))
            self.assertNotIn("slots", a)
            self.assertIsNone(hwchat.upgrade_answer("What is the maximum?", history))
            self.assertIsNotNone(hwchat.upgrade_answer("What is the maximum?",
                                 [{"role": "user", "content": "How much RAM do I have?"}]))
            self.assertIsNone(hwchat.upgrade_answer("Can I upgrade my SSD?"))
            self.assertIsNotNone(hwchat.upgrade_answer("Can I add more RAM?"))

    def test_how_much_ram_means_installed_ram_and_beats_usage(self):
        with mock.patch.object(tools, "DEMO", True):
            a = hwchat.installed_ram_answer("How much RAM do I have?")
            self.assertIn("16 GB of RAM installed, in 1 of 2 slots", a)
            self.assertIsNone(hwchat.installed_ram_answer("How much RAM is free right now?"))
            self.assertIsNone(hwchat.installed_ram_answer("Can I upgrade my RAM?"))
            self.assertIsNone(hwchat.installed_ram_answer("What CPU do I have?"))
            h = [{"role": "system", "content": hwchat.SYSTEM}]
            with mock.patch.object(hwchat, "ask_model", side_effect=AssertionError("model must not be used")):
                self.assertEqual(hwchat.answer_with_model(h, "How much RAM do I have?"), a)

    def test_installed_ram_falls_back_to_usage_when_slots_unavailable(self):
        with mock.patch.object(hwchat, "call_tool", return_value={"error": "dmidecode not installed"}):
            self.assertIsNone(hwchat.installed_ram_answer("How much memory do I have?"))

    def test_five_question_conversation_with_follow_ups(self):
        history = [{"role": "system", "content": hwchat.SYSTEM}]
        with mock.patch.object(tools, "DEMO", True):
            a1 = self.chat(history, "What CPU do I have?", call("get_cpu"),
                           say("You have an Intel(R) Core(TM) i5-1135G7 with 8 logical CPUs and 4 cores per socket."))
            a2 = self.chat(history, "And what about the GPU?", call("get_gpu"),
                           say("Intel Iris Xe Graphics, and an NVIDIA GeForce RTX 3050 Mobile with 4096 MB."))
            a3 = self.chat(history, "Is my SSD NVMe?", call("get_disks"),
                           say("Yes, nvme0n1 is an NVMe drive of 476.9 GB."))
            a4 = self.chat(history, "How much RAM is available?", call("get_memory_usage"),
                           say("There is 15.5 GB in total and 9.2 GB is available."))
            # a follow-up answered from earlier tool results, with no new tool call
            a5 = self.chat(history, "Which of those drives is the NVMe one?", say("It is nvme0n1."))
        for a in (a1, a2, a3, a4, a5):
            self.assertIsNotNone(a)
        self.assertIn("4096", a2)
        self.assertEqual(sum(1 for m in history if m.get("role") == "tool"), 4)

    def test_ram_then_follow_up_about_upgrade_uses_code_answer(self):
        history = [{"role": "system", "content": hwchat.SYSTEM}]
        with mock.patch.object(tools, "DEMO", True):
            self.chat(history, "How much RAM do I have?", call("get_memory_usage"), say("15.5 GB total, 9.2 GB available."))
            with mock.patch.object(hwchat, "ask_model", side_effect=AssertionError):
                a = hwchat.answer_with_model(history, "And can I add more?")
        self.assertIn("16 GB in 1 of 2 slots", a)

    def test_keyword_mode_follow_ups(self):
        last = []
        with mock.patch.object(tools, "DEMO", True):
            self.assertIn("cpu:", hwchat.answer_with_keywords("what cpu do i have", last))
            self.assertIn("gpu:", hwchat.answer_with_keywords("and what about the gpu?", last))
            self.assertIn("gpu:", hwchat.answer_with_keywords("and that?", last))     # 'that' means the last topic

class Grounding(Base):
    def chat(self, history, question, *script):
        with mock.patch.object(hwchat, "ask_model", side_effect=scripted(*script)), \
             mock.patch.object(tools, "DEMO", True):
            return hwchat.answer_with_model(history, question)

    def test_wrong_number_rejected(self):
        h = [{"role": "system", "content": "s"}]
        self.assertIsNone(self.chat(h, "What CPU do I have?", call("get_cpu"), say("You have 16 logical CPUs.")))

    def test_numbers_from_earlier_assistant_text_are_not_evidence(self):
        h = [{"role": "system", "content": "s"}, {"role": "user", "content": "earlier"},
             {"role": "assistant", "content": "You have 32 GB"},
             {"role": "tool", "tool_name": "get_cpu", "content": json.dumps({"model": "X", "logical_cpus": "8"})}]
        self.assertIsNone(self.chat(h, "What CPU do I have?", say("It has 32 cores.")))
        self.assertIsNotNone(self.chat(h, "What CPU do I have?", say("It has 8 logical CPUs.")))

    def test_answer_without_any_tool_is_rejected(self):
        h = [{"role": "system", "content": "s"}]
        self.assertIsNone(self.chat(h, "What CPU do I have?", say("An Intel chip, probably.")))

    def test_wrong_tool_for_the_question_is_rejected(self):
        h = [{"role": "system", "content": "s"}]
        self.assertIsNone(self.chat(h, "What CPU do I have?", call("get_gpu"), say("Intel Iris Xe Graphics.")))

    def test_restating_units_is_allowed(self):
        self.assertTrue(hwchat.grounded("About 477 GB", "size_gb 476.9"))
        self.assertTrue(hwchat.grounded("8 GB", '{"size_mb": 8192}'))
        self.assertFalse(hwchat.grounded("500 GB", "size_gb 476.9"))

    def test_trace_flag_prints_tool_calls(self):
        out = io.StringIO()
        with mock.patch("sys.argv", ["hwchat.py", "--trace"]), contextlib.redirect_stdout(out):
            self.chat([{"role": "system", "content": "s"}], "What CPU do I have?", call("get_cpu"),
                      say("You have an Intel(R) Core(TM) i5-1135G7."))
        self.assertIn("[tool call] get_cpu", out.getvalue())

class FakeModelServer(http.server.BaseHTTPRequestHandler):
    script, seen = [], []
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeModelServer.seen.append(body)
        data = json.dumps({"message": FakeModelServer.script.pop(0)}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def log_message(self, *a): pass

class OllamaProtocol(Base):
    """Runs the real HTTP client against a stand-in model server: proves the tool-calling loop and
    request format, not the quality of a real model (run `python3 hwchat.py --trace` for that)."""
    def test_tool_calling_loop_over_http(self):
        srv = http.server.HTTPServer(("127.0.0.1", 0), FakeModelServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        FakeModelServer.seen = []
        FakeModelServer.script = [call("get_cpu"), say("You have an Intel(R) Core(TM) i5-1135G7 with 8 logical CPUs.")]
        try:
            with mock.patch.dict(os.environ, {"OLLAMA_URL": f"http://127.0.0.1:{srv.server_address[1]}/api/chat"}), \
                 mock.patch.object(tools, "DEMO", True):
                a = hwchat.answer_with_model([{"role": "system", "content": "s"}], "What CPU do I have?")
        finally:
            srv.shutdown(); srv.server_close()
        self.assertIn("i5-1135G7", a)
        first, second = FakeModelServer.seen
        self.assertIn("get_cpu", [t["function"]["name"] for t in first["tools"]])
        self.assertEqual(second["messages"][-1]["role"], "tool")           # tool result was sent back
        self.assertEqual(second["messages"][-1]["tool_name"], "get_cpu")

    def test_remote_model_endpoint_is_refused(self):
        with mock.patch.dict(os.environ, {"OLLAMA_URL": "http://example.com/api/chat"}):
            with self.assertRaises(ValueError):
                hwchat.model_url()

class MissingToolsAndFailures(Base):
    def test_missing_programs_are_reported(self):
        with mock.patch.object(tools, "is_wsl", return_value=False), mock.patch.object(tools.shutil, "which", return_value=None):
            for name in ("get_gpu", "get_memory_slots"):
                self.assertIn("not installed", tools.TOOLS[name][0]()["error"])
            self.assertNotIn("get_gpu", tools.available_tools())
            self.assertNotIn("get_memory_slots", tools.available_tools())

    def test_permission_failure_is_reported_and_uses_fixed_sudo_command(self):
        done = subprocess.CompletedProcess([], 1, "", "sudo: a password is required")
        with mock.patch.object(tools, "is_wsl", return_value=False), mock.patch.object(tools.os, "geteuid", return_value=1000), \
             mock.patch.object(tools.shutil, "which", return_value="/usr/sbin/dmidecode"), \
             mock.patch.object(tools.subprocess, "run", return_value=done) as run:
            r = tools.TOOLS["get_memory_slots"][0]()
        self.assertIn("root permission", r["error"])
        self.assertEqual(run.call_args[0][0], ["sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"])
        self.assertFalse(run.call_args[1].get("shell", False))

    def test_command_timeout_is_reported(self):
        with mock.patch.object(tools, "is_wsl", return_value=False), mock.patch.object(tools.shutil, "which", return_value="/usr/bin/lspci"), \
             mock.patch.object(tools.subprocess, "run", side_effect=subprocess.TimeoutExpired("lspci", 10)):
            self.assertIn("timed out", tools.TOOLS["get_gpu"][0]()["error"])

    def test_malformed_output(self):
        with mock.patch.object(tools, "is_wsl", return_value=False), mock.patch.object(tools, "run", return_value=("not json at all", None)):
            with mock.patch.object(tools, "disks_fallback", return_value=[{"name": "sda"}]):
                self.assertEqual(tools.TOOLS["get_disks"][0](), [{"name": "sda"}])     # falls back to /sys
            self.assertIn("could not parse", tools.TOOLS["get_memory_slots"][0]()["error"])
        with mock.patch.object(tools, "run", return_value=("garbage", None)), mock.patch.object(tools, "cpu_fallback", return_value={"model": "from /proc"}):
            self.assertEqual(tools.TOOLS["get_cpu"][0](), {"model": "from /proc"})

    def test_failed_tool_gives_i_dont_know_not_a_guess(self):
        with mock.patch.object(tools, "DEMO", False), mock.patch.object(tools, "is_wsl", return_value=False), \
             mock.patch.object(tools, "run", return_value=(None, "lspci is not installed")), \
             mock.patch.object(hwchat, "ask_model", side_effect=AssertionError):
            self.assertTrue(hwchat.answer_with_model([], "What GPU do I have?").startswith("I don't know"))

class HardwareVariants(Base):
    def upgrade(self, dmi):
        with mock.patch.object(hwchat, "call_tool", return_value=tools.parse_dmi(dmi)):
            return hwchat.upgrade_answer("Can I add more RAM, and how much?")

    def test_modern_dmidecode_four_slots_mixed_units(self):
        r = tools.parse_dmi(DMI_4_SLOTS)
        self.assertEqual((r["installed_gb"], r["slots_used"], r["slots_total"], r["slots_free"],
                          r["board_max_gb"], r["estimated_max_per_slot_gb"], r["soldered"]), (16, 2, 4, 2, 64, 16, False))
        a = self.upgrade(DMI_4_SLOTS)
        self.assertIn("16 GB in 2 of 4 slots", a)
        self.assertIn("2 more stick(s) of up to about 16 GB each, 48 GB in total", a)

    def test_soldered_memory_cannot_be_upgraded(self):
        self.assertTrue(tools.parse_dmi(DMI_SOLDERED)["soldered"])
        self.assertIn("soldered", self.upgrade(DMI_SOLDERED))

    def test_implausible_firmware_maximum_is_not_trusted(self):
        r = tools.parse_dmi(DMI_BOGUS_MAX)
        self.assertIsNone(r["board_max_gb"])
        a = self.upgrade(DMI_BOGUS_MAX)
        self.assertTrue(a.startswith("I don't know"))
        self.assertIn("looks wrong", a)

    def test_all_slots_full(self):
        full = DMI_4_SLOTS.replace("No Module Installed", "8 GB")
        self.assertIn("All slots are full", self.upgrade(full))

    def test_garbage_dmidecode(self):
        with self.assertRaises(ValueError):
            tools.parse_dmi("hello world")

    def test_cpu_fallback_matches_lscpu_fields(self):
        r = tools.cpu_fallback(CPUINFO_X86)
        self.assertEqual((r["logical_cpus"], r["cores_per_socket"], r["sockets"]), ("2", "4", "1"))
        self.assertIn("i5-1135G7", r["model"])
        self.assertTrue(r["architecture"])
        self.assertIn("error", tools.cpu_fallback("no cpu here"))
        arm = tools.cpu_fallback("processor\t: 0\nmodel name\t: ARMv8 Processor rev 4 (v8l)\n")
        self.assertIn("ARMv8", arm["model"])

    def test_selftest_runs_every_tool(self):
        out = io.StringIO()
        with mock.patch.object(tools, "DEMO", True), contextlib.redirect_stdout(out):
            failures = tools.selftest()
        self.assertEqual(failures, 0)
        self.assertIn("6 of 6 tools returned data", out.getvalue())

if __name__ == "__main__":
    unittest.main()
