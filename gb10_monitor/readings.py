"""Readings of a GB10 machine from /proc, /sys and nvidia-smi. Standard library only."""
import json, math, os, shutil, subprocess, threading, time

TICK = os.sysconf("SC_CLK_TCK")
BIG, SMALL = "0xd85", "0xd87"          # Arm part numbers of Cortex-X925 and Cortex-A725
CPU = "/sys/devices/system/cpu"


class NotGB10(Exception):
    pass


def text(path):
    with open(path) as f: return f.read().strip()


def cpu_list(s):
    """'0-3,8' -> [0, 1, 2, 3, 8]"""
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def size(s):
    """'8192K' -> bytes"""
    return int(s[:-1]) * {"K": 2**10, "M": 2**20}[s[-1]] if s[-1] in "KM" else int(s)


def cpu_parts(cpuinfo):
    """Core number -> Arm part number."""
    out, core = {}, None
    for line in cpuinfo.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "processor": core = int(value)
        elif key.strip() == "CPU part": out[core] = value.strip()
    return out


def topology(cpuinfo="/proc/cpuinfo", root=CPU):
    """The two clusters, larger L3 first, each with its big and small cores. Raises NotGB10 on any other processor."""
    parts, clusters = cpu_parts(text(cpuinfo)), {}
    if sorted(parts.values()) != [BIG] * 10 + [SMALL] * 10:
        raise NotGB10("This processor is not a GB10 (10 Cortex-X925 and 10 Cortex-A725 cores expected).")
    for core, part in sorted(parts.items()):
        cache = f"{root}/cpu{core}/cache"
        shared = text(f"{cache}/index3/shared_cpu_list")
        c = clusters.setdefault(shared, {"l3": size(text(f"{cache}/index3/size")), "big": [], "small": [], "l2": {}})
        kind = "big" if part == BIG else "small"
        c[kind].append(core)
        c["l2"][kind] = size(text(f"{cache}/index2/size"))
    out = sorted(clusters.values(), key=lambda c: -c["l3"])
    if [(len(c["big"]), len(c["small"])) for c in out] != [(5, 5), (5, 5)]:
        raise NotGB10("The cores are not arranged as in a GB10 (two clusters of 5 + 5 expected).")
    return out


def cpu_times(stat):
    """Core -> (user, system, all) in ticks. Waiting for disks counts as idle."""
    out = {}
    for line in stat.splitlines():
        if line.startswith("cpu") and line[3].isdigit():
            name, *v = line.split()
            us, ni, sy, idle, io, irq, soft, steal = map(int, v[:8])
            out[int(name[3:])] = (us + ni, sy + irq + soft, us + ni + sy + idle + io + irq + soft + steal)
    return out


def task_stat(s):
    """(name, ticks used, core it last ran on). The name may itself hold spaces and brackets."""
    a, b = s.index("("), s.rindex(")")
    v = s[b + 2:].split()
    return s[a + 1:b], int(v[11]) + int(v[12]), int(v[36])


def read_task(path):
    try:
        with open(path, errors="replace") as f: return task_stat(f.read())
    except (OSError, ValueError, IndexError):
        return None                     # it has ended


class Threads:
    """The threads that used each core. The kernel only tells the core a thread was last seen on; one that moved is counted there."""
    def __init__(self): self.proc, self.task = {}, {}

    def read(self, seconds):
        cores, procs, tasks, first = {}, {}, {}, not self.proc
        for pid in filter(str.isdigit, os.listdir("/proc")):
            p = read_task(f"/proc/{pid}/stat")
            if not p: continue
            procs[pid], old = p[1], self.task.get(pid, {})
            if self.proc.get(pid) == p[1]:      # used no time: do not open its threads
                tasks[pid] = old
                continue
            tasks[pid] = new = {}
            try: ids = os.listdir(f"/proc/{pid}/task")
            except OSError: continue
            for tid in ids:
                t = read_task(f"/proc/{pid}/task/{tid}/stat")
                if not t: continue
                new[tid] = t[1]
                used = 0 if first else t[1] - old.get(tid, 0)      # a thread not seen before began in this interval
                if used > 0: cores.setdefault(t[2], []).append([t[0], p[0], min(100, round(100 * used / TICK / seconds))])
        self.proc, self.task = procs, tasks
        return {c: sorted(v, key=lambda x: -x[2])[:4] for c, v in cores.items()}


def clock(core):
    """Measured average clock in MHz, None while the core sleeps (the kernel then answers "try again"). scaling_cur_freq only repeats the allowed maximum."""
    try: f = os.open(f"{CPU}/cpu{core}/cpufreq/cpuinfo_avg_freq", os.O_RDONLY)
    except OSError: return None
    try: return int(os.read(f, 64)) // 1000
    except (OSError, ValueError): return None
    finally: os.close(f)


def memory(meminfo):
    m = {k: int(v.split()[0]) * 1024 for k, v in (line.split(":") for line in meminfo.splitlines())}
    return {"total": m["MemTotal"], "used": m["MemTotal"] - m["MemAvailable"]}


def gpu_line(line):
    """One line of nvidia-smi; fields it does not support become None."""
    v = []
    for x in line.split(","):
        try: v.append(float(x))
        except ValueError: v.append(None)
    return dict(zip(("busy", "mhz", "watt", "temp"), v)) if len(v) == 4 else None


def end(p):
    """Stops a program that was started here."""
    p.terminate()
    try: p.wait(3)
    except subprocess.TimeoutExpired: p.kill(); p.wait()


class Gpu(threading.Thread):
    """One nvidia-smi process that prints a line a second.

    Only these four fields are read. Do not add confidential-compute queries or `nvidia-smi dmon -s m`:
    nvmlDeviceGetConfComputeMemSizeInfo crashed the driver of a DGX Spark (580.159.03) until the next reboot.
    """
    def __init__(self):
        super().__init__(daemon=True)
        self.value, self.at = None, 0
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "1000"],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.p = None
        else:
            self.start()

    def run(self):
        for line in self.p.stdout:
            v = gpu_line(line)
            if v: self.value, self.at = v, time.time()

    def read(self): return self.value if time.time() - self.at < 4 else None

    def stop(self):
        if self.p: end(self.p)


def sm_line(line):
    """One line of gb10-sm-sampler; None if it is not what is expected."""
    try: v = json.loads(line)
    except ValueError: return None
    want = {"busy": 192, "tensor": 48, "rt": 48}      # busy: four quarters for each SM
    ok = isinstance(v, dict) and all(isinstance(v.get(k), list) and len(v[k]) == n for k, n in want.items())
    return {k: v[k] for k in want} if ok else None


class Sms(threading.Thread):
    """The optional helper gb10-sm-sampler (see sampler/). Without it the SMs are drawn without readings."""
    def __init__(self, command="gb10-sm-sampler", pause=5):
        super().__init__(daemon=True)
        self.path, self.pause = shutil.which(command), pause
        self.value, self.at, self.p, self.over, self.lock = None, 0, None, threading.Event(), threading.Lock()
        if self.path: self.start()

    def run(self):
        """Starts the helper, and again if it ends after it gave readings; without the right to read it gives none."""
        while True:
            with self.lock:
                if self.over.is_set(): return
                try: self.p = subprocess.Popen([self.path], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
                except OSError: return
            before = self.at
            with self.p.stdout as lines:
                for line in lines:
                    v = sm_line(line)
                    if v: self.value, self.at = v, time.time()
            self.p.wait()
            if self.at == before or self.over.wait(self.pause): return

    def read(self): return self.value if time.time() - self.at < 4 else None

    def stop(self):
        with self.lock: self.over.set()
        if self.p: end(self.p)
        if self.path: self.join(5)


class Machine:
    """Real readings. next() waits until a second has passed since the last one."""
    def __init__(self):
        self.gpu, self.sms, self.threads = Gpu(), Sms(), Threads()
        self.threads.read(1)
        self.t, self.c = time.time(), cpu_times(text("/proc/stat"))

    def next(self):
        time.sleep(max(0.05, self.t + 1 - time.time()))
        t, c = time.time(), cpu_times(text("/proc/stat"))
        who, cores = self.threads.read(t - self.t), {}
        for i in c:
            if i not in self.c: continue
            u, s, a = (y - x for x, y in zip(self.c[i], c[i]))
            a = max(a, 1)
            cores[i] = {"busy": round(100 * (u + s) / a), "user": round(100 * u / a), "system": round(100 * s / a), "mhz": clock(i), "threads": who.get(i, [])}
        self.t, self.c = t, c
        return {"time": t, "cores": cores, "gpu": self.gpu.read(), "sms": self.sms.read(), "memory": memory(text("/proc/meminfo"))}

    def stop(self): self.gpu.stop(); self.sms.stop()


DEMO_TOPOLOGY = [{"l3": 16 * 2**20, "big": [15, 16, 17, 18, 19], "small": [10, 11, 12, 13, 14], "l2": {"big": 2**21, "small": 2**19}},
                 {"l3": 8 * 2**20, "big": [5, 6, 7, 8, 9], "small": [0, 1, 2, 3, 4], "l2": {"big": 2**21, "small": 2**19}}]


class Demo:
    """Made-up values, marked as such on the page: to see the tool without a GB10 and for pictures without the names of anyone's programs."""
    JOBS = {5: ("render", 78), 6: ("decode", 46), 7: ("train", 97), 8: ("train", 91), 15: ("train", 94), 16: ("loader", 33), 17: ("loader", 28), 0: ("web", 12), 2: ("logger", 6), 11: ("sync", 18), 12: ("io", 9)}

    def next(self):
        time.sleep(1)
        t, cores = time.time(), {}
        for i in range(20):
            name, level = self.JOBS.get(i, ("", 1))
            v = max(0, min(100, round(level + (0 if level < 3 else 5 * math.sin(t / 3 + i)))))
            cores[i] = {"busy": v, "user": round(v * .9), "system": v - round(v * .9), "mhz": (3900 if i % 10 > 4 else 2800) if v else None, "threads": [[name, name, v]] if name else []}
        g = round(82 + 9 * math.sin(t / 4))
        busy = [max(0, min(100, round(g - 4 + 9 * math.sin(k * 1.7 + t / 3) - (45 if k // 4 in (10, 11, 35) else 0), 1))) for k in range(192)]
        sms = {"busy": busy, "tensor": [round(sum(busy[8 * (i // 2):8 * (i // 2) + 8]) / 8 * .55, 1) for i in range(48)], "rt": [0.0] * 48}
        return {"time": t, "cores": cores, "gpu": {"busy": g, "mhz": 2520, "watt": 60 + g / 4, "temp": 61}, "sms": sms, "memory": {"total": 120 * 2**30, "used": 71 * 2**30}, "demo": True}

    def stop(self): pass
