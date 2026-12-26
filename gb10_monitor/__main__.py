import argparse, os, sys
from . import __version__, readings, server


def main():
    p = argparse.ArgumentParser(prog="gb10-monitor", description="Live view of an NVIDIA GB10 chip in the browser.")
    p.add_argument("--host", action="append", metavar="ADDRESS", help="address to listen on, may be repeated (default 127.0.0.1, this computer only)")
    p.add_argument("--port", type=int, default=8453)
    p.add_argument("--allow-name", action="append", default=[], metavar="NAME", help="further host name under which the page is opened")
    p.add_argument("--demo", action="store_true", help="made-up values, works on any computer")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args()
    if a.demo:
        source, topology = readings.Demo, readings.DEMO_TOPOLOGY
    else:
        try: source, topology = readings.Machine, readings.topology()
        except (readings.NotGB10, OSError) as e: sys.exit(f"{e}\nTo see the page anyway: gb10-monitor --demo")
        try: os.sched_setaffinity(0, [c for k in topology for c in k["small"]]); os.nice(5)     # stay off the big cores
        except OSError: pass
    try: server.serve(a.host or ["127.0.0.1"], a.port, source, topology, a.allow_name)
    except OSError as e: sys.exit(f"Cannot listen: {e}")


if __name__ == "__main__":
    main()
