# GB10 Monitor

What each part of an NVIDIA GB10 is doing now, drawn on the chip. For the DGX Spark and the other GB10 computers. Needs Python 3.10 or newer, nothing else.

![The page with example data](docs/preview.png)

## Start

```bash
git clone https://github.com/JimmyToluene/gb10-monitor && cd gb10-monitor
python3 -m gb10_monitor
```

Then open <http://127.0.0.1:8453>. To install the command `gb10-monitor`: `pipx install .`

| Option | |
|---|---|
| `--host ADDRESS` | Listen on this address too, for other computers; may be repeated. Default: this computer only |
| `--port N` | Default 8453 |
| `--allow-name NAME` | Another host name under which the page is opened |
| `--demo` | Example data, on any computer |

There is no password, and the page shows the names of running programs: open it only to networks you trust. To start it at login, see [docs/gb10-monitor.service](docs/gb10-monitor.service).

## Readings for each SM

Without this step the GPU has one value and the SMs are drawn without a level. With it, each of the 48 SMs has its own.

```bash
make -C sampler                 # gets NVIDIA's NvPerf library from their release page and builds the helper
make -C sampler check           # optional: tests it, without the GPU
sudo make -C sampler install
```

The GPU counts per SM in hardware, for all programs together, graphics included. Reading the counters needs the right `CAP_PERFMON`. The last command gives it to one small program, `/usr/local/bin/gb10-sm-sampler`; the web server stays without rights and starts the helper only while a page is open. After it, every user of the computer can read these counters. To undo: `sudo make -C sampler uninstall`.

- The library is NVIDIA's, under the licence in its archive, and is not part of this repository. The headers in `sampler/nvperf` are theirs too (Apache 2.0).
- Cost, measured on a DGX Spark: fixed GPU work took 0.5 % longer (arithmetic) and 0.3 % longer (copying).
- Checked with work on chosen SMs: all 48 light up at the place where the driver's own table has them.
- Only one program at a time can sample the counters. While Nsight runs, the SMs have no readings here.
- The values of single units are kept by the library but have no documented interface. At each start the helper writes known numbers and compares what the library reads back; it stops if they differ.

## Readings

Once a second, and only while a page is open.

| | Source | Limits |
|---|---|---|
| Core: busy | `/proc/stat` | |
| Core: clock | `cpuinfo_avg_freq` | None while the core sleeps |
| Core: threads | `/proc/PID/task` | Counted on the core where the thread was last seen. Threads that end within the second are missed, so a busy core can be without a name |
| GPU: busy, clock, power, temperature | `nvidia-smi` | Busy means work in at least one SM. One value for all 48 |
| SM: busy, for each quarter | Counter `smsp__cycles_active` | Share of the clocks in which the quarter had work. Not how much of its units was used. At low load it reads higher than the GPU value: about 5 % against 1 % on an idle desktop |
| SM: tensor cores | `sm__pipe_tensor_cycles_active_realtime` | One value for the two SMs of a TPC |
| SM: RT cores | `rtcore__cycles_executed` | One value for the two SMs of a TPC |
| Memory in use | `/proc/meminfo` | |

Parts without a reading are drawn without a level: FP32 units, caches, texture units, fabric, C2C, video units, memory traffic.

The monitor keeps itself on the small cores. With one viewer it used about 1.4 % of one small core, without the browser.

**If you extend it:** the NVML call `nvmlDeviceGetConfComputeMemSizeInfo` crashed the driver of a DGX Spark (580.159.03) until a reboot. `nvidia-smi dmon -s m` asks for the same kind of value; it was not tried.

## Drawing

Not to scale; parts with readings are drawn wider.

- Package and dies: after Figures 2 and 6 of NVIDIA's *GB10 Superchip* white paper (WP-12718-001_v02).
- GPC and SM: after Figures 4 and 5 of NVIDIA's *RTX Blackwell GPU Architecture* white paper. The GB10 paper gives the same 128 CUDA cores and one RT core per SM, but counts one tensor core per SM instead of four.
- Assumed: which cluster on the die has the 16 MB L3, that the unlabelled band next to C2C is the L2, and 6 TPCs in each GPC.
- The system level cache is left out: the die figure does not show it.

## Tested on

DGX Spark, driver 610.43.02, Linux 6.17, Python 3.12. Other GB10 computers should work the same but were not tried. Tests: `python3 -m unittest discover tests`

MIT licence. Not affiliated with NVIDIA.
