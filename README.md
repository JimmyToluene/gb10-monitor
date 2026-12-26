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

## Readings

Once a second, and only while a page is open.

| | Source | Limits |
|---|---|---|
| Core: busy | `/proc/stat` | |
| Core: clock | `cpuinfo_avg_freq` | None while the core sleeps |
| Core: threads | `/proc/PID/task` | Counted on the core where the thread was last seen. Threads that end within the second are missed, so a busy core can be without a name |
| GPU: busy, clock, power, temperature | `nvidia-smi` | Busy means work in at least one SM. One value for all 48 |
| Memory in use | `/proc/meminfo` | |

NVIDIA's tools give no live value for a single SM. Parts without a reading are drawn without a level: SMs, caches, fabric, C2C, video units, memory traffic.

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
