import json, os, tempfile, threading, time, unittest, urllib.error, urllib.request
from gb10_monitor import readings as r, server


def fake_machine(root, parts, shared):
    """A /sys tree and /proc/cpuinfo with the given core types and L3 groups."""
    for core, part in enumerate(parts):
        group, l3 = next((g, l) for g, l in shared if core in r.cpu_list(g))
        for i, (size, who) in {2: ("2048K" if part == r.BIG else "512K", str(core)), 3: (l3, group)}.items():
            d = f"{root}/cpu{core}/cache/index{i}"; os.makedirs(d)
            for name, value in (("size", size), ("shared_cpu_list", who)):
                with open(f"{d}/{name}", "w") as f: f.write(value + "\n")
    with open(f"{root}/cpuinfo", "w") as f: f.write("".join(f"processor\t: {i}\nCPU part\t: {p}\n\n" for i, p in enumerate(parts)))
    return r.topology(f"{root}/cpuinfo", root)


class Readings(unittest.TestCase):
    def test_topology(self):
        with tempfile.TemporaryDirectory() as d:
            t = fake_machine(d, ([r.SMALL] * 5 + [r.BIG] * 5) * 2, [("0-9", "8192K"), ("10-19", "16384K")])
        self.assertEqual(t, r.DEMO_TOPOLOGY)

    def test_other_processors_are_refused(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(r.NotGB10):
            fake_machine(d, ["0xd4f"] * 20, [("0-19", "8192K")])
        with tempfile.TemporaryDirectory() as d, self.assertRaises(r.NotGB10):
            fake_machine(d, [r.SMALL] * 10 + [r.BIG] * 10, [("0-9", "8192K"), ("10-19", "16384K")])

    def test_cpu_list(self):
        self.assertEqual(r.cpu_list("0-3,8,10-11"), [0, 1, 2, 3, 8, 10, 11])

    def test_cpu_times_count_disk_waits_as_idle(self):
        self.assertEqual(r.cpu_times("cpu  9 9 9 9 9 9 9 9 0 0\ncpu7 10 1 5 70 9 2 3 0 0 0\nintr 1"), {7: (11, 10, 100)})

    def test_task_name_with_brackets_and_spaces(self):
        rest = ["S"] + ["0"] * 10 + ["30", "12"] + ["0"] * 23 + ["17"] + ["0"] * 5
        self.assertEqual(r.task_stat("42 (a) b (c) " + " ".join(rest)), ("a) b (c", 42, 17))

    def test_gpu_fields_that_are_not_supported(self):
        self.assertEqual(r.gpu_line("51, 2580, [N/A], 43\n"), {"busy": 51.0, "mhz": 2580.0, "watt": None, "temp": 43.0})
        self.assertIsNone(r.gpu_line("No devices were found"))

    def test_memory(self):
        self.assertEqual(r.memory("MemTotal: 100 kB\nMemFree: 10 kB\nMemAvailable: 60 kB"), {"total": 102400, "used": 40960})


def helper(folder, script):
    """A stand-in for gb10-sm-sampler."""
    path = f"{folder}/sampler"
    with open(path, "w") as f: f.write("#!/bin/sh\n" + script + "\n")
    os.chmod(path, 0o755); return path


class Sms(unittest.TestCase):
    line = {"busy": [25.0] * 192, "tensor": [1.0] * 48, "rt": [0.0] * 48}

    def test_line(self):
        self.assertEqual(r.sm_line(json.dumps(self.line)), self.line)
        for bad in ("", "{", "[]", "{}", json.dumps({**self.line, "busy": [1.0] * 48}), json.dumps({**self.line, "rt": None})): self.assertIsNone(r.sm_line(bad))

    def test_helper_is_read_and_stopped(self):
        with tempfile.TemporaryDirectory() as d:
            s = r.Sms(helper(d, f"echo nonsense; echo '{json.dumps(self.line)}'; exec sleep 60")); limit = time.time() + 5
            while s.read() is None and time.time() < limit: time.sleep(.02)
            self.assertEqual(s.read(), self.line); s.stop(); self.assertIsNotNone(s.p.returncode); self.assertFalse(s.is_alive())

    def test_old_values_are_not_shown(self):
        s = r.Sms("no-such-helper"); s.value, s.at = self.line, time.time() - 10; self.assertIsNone(s.read())

    def test_without_helper(self):
        s = r.Sms("no-such-helper"); self.assertIsNone(s.read()); s.stop()

    def test_helper_without_the_right(self):
        with tempfile.TemporaryDirectory() as d:
            s = r.Sms(helper(d, f"echo x >> {d}/starts; exit 1"), pause=.05); s.join(5); self.assertFalse(s.is_alive()); self.assertIsNone(s.read()); s.stop()
            with open(f"{d}/starts") as f: self.assertEqual(f.read(), "x\n")

    def test_helper_that_ends_is_started_again(self):
        with tempfile.TemporaryDirectory() as d:
            s = r.Sms(helper(d, f"echo x >> {d}/starts; echo '{json.dumps(self.line)}'"), pause=.05); limit = time.time() + 5
            while time.time() < limit and (not os.path.exists(f"{d}/starts") or os.path.getsize(f"{d}/starts") < 6): time.sleep(.02)
            s.stop(); self.assertFalse(s.is_alive()); self.assertGreaterEqual(os.path.getsize(f"{d}/starts"), 6)


class Web(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sampler = server.Sampler(r.Demo); cls.sampler.start()
        cls.web = server.Server(("127.0.0.1", 0), server.make_handler(cls.sampler, r.DEMO_TOPOLOGY, {"localhost", "spark"}))
        threading.Thread(target=cls.web.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls): cls.web.shutdown(); cls.web.server_close()

    def get(self, path, host="127.0.0.1"):
        q = urllib.request.Request(f"http://127.0.0.1:{self.web.server_port}{path}", headers={"Host": host})
        with urllib.request.urlopen(q, timeout=8) as a: return a.read()

    def test_data(self):
        a, b = (json.loads(self.get("/data")) for _ in range(2))
        self.assertEqual(len(a["cores"]), 20); self.assertEqual(r.sm_line(json.dumps(a["sms"])), a["sms"]); self.assertTrue(a["demo"]); self.assertGreater(b["time"], a["time"])

    def test_page_and_topology(self):
        self.assertIn(b"GB10 Monitor", self.get("/")); self.assertEqual(json.loads(self.get("/topology")), r.DEMO_TOPOLOGY)

    def test_hosts(self):
        for host in ("spark:8453", "localhost", "192.0.2.7:8453", "[::1]:8453"): self.get("/", host)
        for host in ("evil.example", "spark.evil.example", ""):
            with self.assertRaises(urllib.error.HTTPError) as e: self.get("/data", host)
            self.assertEqual(e.exception.code, 403); e.exception.close()

    def test_no_other_files(self):
        for path in ("/server.py", "/../server.py", "/index.html"):
            with self.assertRaises(urllib.error.HTTPError) as e: self.get(path)
            self.assertEqual(e.exception.code, 404); e.exception.close()


if __name__ == "__main__":
    unittest.main()
