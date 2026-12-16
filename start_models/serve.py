#!/usr/bin/env python3
"""Start a language model with the resources a task needs.

Each start script next to this file serves one model in one fixed shape: one request at a time in a window of 162K tokens, say. A caller that
sends three requests at once, or needs only 30K, gets that same shape. serve.py takes the shape from the caller instead, checks it against the
card, and starts llama-server in it:

    python3 serve.py list                                            the models of catalog.toml, and the largest window each fits
    python3 serve.py plan  bonsai25-27b-mtp --slots 3 --ctx 140000    what that shape reserves (VRAM, RAM, CPU threads), and the command
    python3 serve.py fit   bonsai25-27b-mtp --slots 3                 the largest window that fits with 3 slots
    python3 serve.py start bonsai25-27b-mtp --slots 3 --ctx 140000    (in the container) the same, then llama-server in its place
    python3 serve.py status                                          what the running server reserved

The shape:
  --slots N       requests the server works on at once (llama.cpp -np). The slots share one KV cache (--kv-unified):
  --ctx T         its size in tokens. One request may use all of it; requests at once share it (the caller keeps them inside it)
  --spec S        on | off | auto: drafting with the model's MTP head. It speeds up writing and slows reading a long prompt; auto = on if the model has one
  --threads N     CPU threads (llama.cpp -t); default: the physical cores
  --cpu-moe N     (mixture-of-experts models) keep the experts of N layers in RAM; auto (default): as few as the window allows

A shape that does not fit is refused, with the largest window that would fit. llama.cpp's own --fit is turned off: it fits a model by moving layers
to the CPU, which keeps the server up and makes it many times slower without saying so.

The memory check uses the card's free memory now (sysfs), so a program that holds part of the card (another container, a game) counts.

`start` replaces itself with llama-server (exec): the process stays the one `pkill -f llama-server` stops, with the environment it was started with
(VM_RUN of local_Videomaker). Before that it writes what it reserved to <run_dir>/llm-<port>.json.

Only the standard library (Python 3.11+): it runs in the container and on the host, and local_Videomaker imports it to plan with the same numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

GIB = 1024 ** 3
HERE = Path(__file__).resolve().parent
CATALOG = HERE / "catalog.toml"
ROUND = 1024                                     # windows are whole multiples of this many tokens


class Refused(Exception):
    """The shape does not fit, or names something the catalog does not have."""


@dataclass(frozen=True)
class Shape:
    slots: int = 1
    ctx: int = 32768
    spec: bool | None = None                     # None: on if the model has an MTP head
    threads: int | None = None                   # None: the physical cores
    cpu_moe: int | None = None                   # None: as few as the window allows (mixture-of-experts models; 0 for the others)


# ---------------------------------------------------------------------------------------------------------------- the catalog
def load_catalog(path=None) -> dict:
    with open(path or CATALOG, "rb") as f:
        return tomllib.load(f)


def model(cat: dict, name: str) -> dict:
    try:
        return cat["models"][name]
    except KeyError:
        raise Refused(f"no model {name!r} in the catalog (it has: {', '.join(cat.get('models', {}))})") from None


def is_moe(m: dict) -> bool:
    return bool(m.get("moe_layers"))


# ---------------------------------------------------------------------------------------------------------------- the card
def free_vram_gib(cat: dict, sys_root="/sys/class/drm") -> float | None:
    """Free memory of the models' card now (sysfs), None if it cannot be read (no sysfs in the container, another driver)."""
    mach = cat["machine"]
    pci, want = mach.get("gpu_pci"), mach["vram_gib"] * GIB
    best = None
    for dev in sorted(Path(sys_root).glob("card*/device")):
        try:
            total = int((dev / "mem_info_vram_total").read_text())
            used = int((dev / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            continue
        if pci and dev.resolve().name == pci:
            return (total - used) / GIB
        if not pci and abs(total - want) < 0.03 * want:
            best = (total - used) / GIB
    return best


def budget_gib(cat: dict, free_gib: float | None = None) -> float:
    """What a model may take of the card: all of it but the margin, or what is free now but the margin, whichever is less."""
    mach = cat["machine"]
    whole = mach["vram_gib"] - mach["vram_margin_gib"]
    return whole if free_gib is None else min(whole, free_gib - mach["vram_margin_gib"])


# ---------------------------------------------------------------------------------------------------------------- the estimate
def _spec(m: dict, shape: Shape) -> bool:
    return bool(m.get("mtp")) and (shape.spec is None or shape.spec)


def estimate(cat: dict, name: str, shape: Shape, free_gib: float | None = None) -> dict:
    """What ``shape`` reserves: VRAM by part, RAM, CPU threads, and whether it fits the budget."""
    m, mach = model(cat, name), cat["machine"]
    cpu_layers = (shape.cpu_moe or 0) if is_moe(m) else 0
    in_ram = cpu_layers * m.get("expert_gib", 0.0) / max(1, m.get("moe_layers", 1))
    parts = {"weights": m["weights_gib"] - in_ram,
             "kv": shape.ctx * m["kv_kib_per_token"] / 1024 ** 2,
             "state": shape.slots * m.get("state_mib_per_slot", 0) / 1024,
             "compute": m.get("compute_gib", 1.0),
             "vision": m.get("vision_gib", 0.0) if m.get("mmproj") else 0.0,
             "draft": m.get("draft_gib", 0.0) if _spec(m, shape) else 0.0}
    total = sum(parts.values())
    budget = budget_gib(cat, free_gib)
    return {"model": name, "slots": shape.slots, "ctx": shape.ctx, "spec": _spec(m, shape), "threads": shape.threads or mach["cpu_cores"],
            "cpu_moe": cpu_layers, "vram_gib": {k: round(v, 2) for k, v in {**parts, "total": total}.items()}, "budget_gib": round(budget, 2),
            "ram_gib": round(in_ram + m.get("host_gib", 0.5), 2), "fits": total <= budget,
            "measured": shape.ctx <= m.get("largest_ctx_measured", 0) and shape.slots == 1}


def fit_ctx(cat: dict, name: str, slots: int = 1, spec: bool | None = None, cpu_moe: int | None = None, free_gib: float | None = None) -> int:
    """The largest window (tokens, a multiple of ROUND, at most the model's max_ctx) that fits with ``slots``; 0 if none does."""
    m = model(cat, name)
    if is_moe(m) and cpu_moe is None:
        cpu_moe = m["moe_layers"]                                     # everything that can go to RAM goes: the largest window
    rest = estimate(cat, name, Shape(slots, 0, spec, None, cpu_moe), free_gib)
    room = rest["budget_gib"] - rest["vram_gib"]["total"]
    if room <= 0:
        return 0
    tokens = int(room * 1024 ** 2 / m["kv_kib_per_token"])
    return min(m.get("max_ctx", tokens), tokens // ROUND * ROUND)


def resolve(cat: dict, name: str, shape: Shape, free_gib: float | None = None) -> tuple[Shape, dict]:
    """The shape with nothing left open (drafting, threads, the layers in RAM) and its estimate; Refused if it does not fit."""
    m, mach = model(cat, name), cat["machine"]
    if shape.slots < 1 or shape.ctx < ROUND:
        raise Refused(f"a shape needs at least 1 slot and {ROUND} tokens (got {shape.slots} slots, {shape.ctx} tokens)")
    if shape.ctx > m.get("max_ctx", shape.ctx):
        raise Refused(f"{name} was trained for {m['max_ctx']} tokens; {shape.ctx} asked for")
    shape = replace(shape, spec=_spec(m, shape), threads=shape.threads or mach["cpu_cores"])
    if not is_moe(m):
        shape = replace(shape, cpu_moe=0)
    elif shape.cpu_moe is None:                                       # as few layers in RAM as the window allows: RAM is slower than the card
        for n in range(m["moe_layers"] + 1):
            if estimate(cat, name, replace(shape, cpu_moe=n), free_gib)["fits"]:
                shape = replace(shape, cpu_moe=n)
                break
        else:
            shape = replace(shape, cpu_moe=m["moe_layers"])
    est = estimate(cat, name, shape, free_gib)
    if not est["fits"]:
        most = fit_ctx(cat, name, shape.slots, shape.spec, None if is_moe(m) else 0, free_gib)
        free = f" ({free_gib:.1f} GiB of the card are free now)" if free_gib is not None else ""
        raise Refused(f"{name} with {shape.slots} slots and {shape.ctx} tokens needs {est['vram_gib']['total']:.1f} GiB of VRAM, {est['budget_gib']:.1f} "
                      f"may be used{free}; the largest window that fits with {shape.slots} slots is {most} tokens")
    if est["ram_gib"] > mach["ram_gib"] * 0.75:
        raise Refused(f"{name} would hold {est['ram_gib']:.1f} GiB of RAM ({shape.cpu_moe} layers of experts), more than three quarters of {mach['ram_gib']}")
    return shape, est


def argv(cat: dict, name: str, shape: Shape, port: int | None = None) -> list[str]:
    """The llama-server command line of a resolved shape."""
    m, mach, ll = model(cat, name), cat["machine"], cat["llama"]
    a = [m.get("binary", ll["binary"]), "-m", m["file"], "--device", ll["device"], *ll.get("common", []),
         "-c", str(shape.ctx), "-np", str(shape.slots), "--kv-unified", "--fit", "off",
         "--cache-type-k", m.get("cache_type", "f16"), "--cache-type-v", m.get("cache_type", "f16"),
         "--threads", str(shape.threads or mach["cpu_cores"])]
    if shape.cpu_moe:
        a += ["--n-cpu-moe", str(shape.cpu_moe)]
    if shape.spec:
        a += m.get("spec_args", [])
    if m.get("mmproj"):                                           # the vision tower: without it llama-server refuses every image
        a += ["--mmproj", m["mmproj"]]
        if m.get("image_max_tokens"):
            a += ["--image-max-tokens", str(m["image_max_tokens"])]
    a += m.get("sampling", [])
    a += m.get("extra_args", [])                                  # per-model flags, e.g. RAM caps (--cache-ram, -ctxcp)
    a += ["--host", mach["host"], "--port", str(port or mach["port"])]
    return a


def environment(cat: dict) -> dict:
    env = dict(os.environ)
    for k, v in cat.get("env", {}).items():
        env[k] = f"{v}:{env[k]}" if k == "LD_LIBRARY_PATH" and env.get(k) else v
    return env


# ---------------------------------------------------------------------------------------------------------------- the command line
def _shape(a) -> Shape:
    spec = {"on": True, "off": False, "auto": None}[a.spec]
    cpu_moe = None if a.cpu_moe in (None, "auto") else int(a.cpu_moe)
    return Shape(a.slots, a.ctx or 0, spec, a.threads, cpu_moe)


def _say(est: dict) -> str:
    v = est["vram_gib"]
    parts = ", ".join(f"{k} {v[k]:.2f}" for k in ("weights", "kv", "state", "compute", "vision", "draft") if v[k])
    note = "" if est["measured"] else "   (not measured on this card: watch rocm-smi after the load)"
    return (f"{est['model']}: {est['slots']} slot{'s' if est['slots'] != 1 else ''}, {est['ctx']} tokens, drafting {'on' if est['spec'] else 'off'}, {est['threads']} threads"
            + (f", experts of {est['cpu_moe']} layers in RAM" if est["cpu_moe"] else "")
            + f"\n  VRAM {v['total']:.2f} of {est['budget_gib']:.2f} GiB ({parts}); RAM {est['ram_gib']:.1f} GiB{note}")


def main(args=None) -> int:
    ap = argparse.ArgumentParser(prog="serve.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "plan", "fit", "start", "status"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--spec", choices=["on", "off", "auto"], default="auto")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--cpu-moe")
    ap.add_argument("--port", type=int)
    ap.add_argument("--free-gib", type=float, help="the card's free memory, if sysfs cannot say (default: read it; the whole card if it cannot be read)")
    ap.add_argument("--catalog", default=str(CATALOG))
    ap.add_argument("--json", action="store_true", help="plan/fit/status: print JSON")
    ap.add_argument("--dry-run", action="store_true", help="start: print the command instead of running it")
    a = ap.parse_args(args)
    cat = load_catalog(a.catalog)
    free = a.free_gib if a.free_gib is not None else free_vram_gib(cat)
    try:
        if a.action == "list":
            for name, m in cat["models"].items():
                most = fit_ctx(cat, name, 1, None, None if is_moe(m) else 0, free)
                print(f"{name:22s} {m['weights_gib']:5.1f} GiB  {'MTP ' if m.get('mtp') else '    '}{'MoE ' if is_moe(m) else '    '}{'images ' if m.get('mmproj') else '       '}"
                      f"largest window with 1 slot: {most}")
            return 0
        if a.action == "status":
            run = Path(cat["machine"]["run_dir"])
            found = []
            for f in sorted(run.glob("llm-*.json")):
                r = json.loads(f.read_text())
                r["running"] = Path(f"/proc/{r.get('pid')}").exists()
                found.append(r)
            print(json.dumps(found, indent=1) if a.json else "\n".join(f"{'running' if r['running'] else 'gone   '} {_say(r['estimate'])}" for r in found) or "nothing")
            return 0
        if not a.model:
            ap.error(f"{a.action} needs a model")
        if a.action == "fit":
            m = model(cat, a.model)
            n = fit_ctx(cat, a.model, a.slots, {"on": True, "off": False, "auto": None}[a.spec],
                        None if (is_moe(m) and a.cpu_moe in (None, "auto")) else int(a.cpu_moe or 0), free)
            print(json.dumps({"model": a.model, "slots": a.slots, "ctx": n}) if a.json else n)
            return 0
        if not a.ctx:
            ap.error(f"{a.action} needs --ctx")
        shape, est = resolve(cat, a.model, _shape(a), free)
        cmd = argv(cat, a.model, shape, a.port)
        if a.action == "plan" or a.dry_run:
            print(json.dumps({"shape": asdict(shape), "estimate": est, "argv": cmd}, indent=1) if a.json else _say(est) + "\n  " + shlex.join(cmd))
            return 0
        run = Path(cat["machine"]["run_dir"])                         # start
        run.mkdir(parents=True, exist_ok=True)
        (run / f"llm-{a.port or cat['machine']['port']}.json").write_text(json.dumps(
            {"model": a.model, "file": model(cat, a.model)["file"], "shape": asdict(shape), "estimate": est, "argv": cmd, "pid": os.getpid(),
             "vm_run": os.environ.get("VM_RUN"), "free_gib_at_start": free, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        print(_say(est), flush=True)
        print("  " + shlex.join(cmd), flush=True)
        os.execve(cmd[0], cmd, environment(cat))                     # llama-server takes this process's place (and its id)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
