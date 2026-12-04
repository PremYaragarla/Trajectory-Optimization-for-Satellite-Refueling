"""Collision-free approach of the Soyuz to a hold point on the ISS docking axis.

    RRT-Connect -> shortcut -> timed warm start -> corridor SCP (IPOPT)
    -> fly the best plan in mjorbit -> browser viewer

    pixi run python examples/docking/rendezvous_planner/run.py [--compare] [--no-viewer]

--compare also solves the keep-out-sphere baseline and times warm vs cold starts.
"""

import argparse
import time

import numpy as np
from collision import CollisionChecker
from config import CLEARANCE, CORRIDOR_BUFFER, HOLD_DISTANCE, KEEP_OUT, N_NODES, SCP_ROUNDS, SEED
from corridor import Corridor
from rrt import rrt_connect, shortcut, time_parameterize
from solver import TrajectorySolver
from tracking import fly, reference_orbit


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="baseline + warm/cold timing")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    checker = CollisionChecker()
    rng = np.random.default_rng(SEED)
    start, goal = checker.start, HOLD_DISTANCE * checker.dock_axis
    out = {}

    # 1. Geometric path and warm start.
    raw, out["trees"] = rrt_connect(start, goal, checker.is_free, checker.edge_free, rng)
    path = shortcut(raw, checker.edge_free, rng)
    T, guess = time_parameterize(path, N_NODES)
    out.update(raw_path=raw, path=path)
    print(f"[plan] RRT path {length(raw):.0f} m -> shortcut {length(path):.0f} m "
          f"(straight line {np.linalg.norm(goal - start):.0f} m), T = {T:.0f} s")

    # 2. Verification: nodes and 11 points per segment at least CLEARANCE from the ISS
    # (is_free, confirmed by the exact LP gap where it flags a point).
    exact = Corridor(checker)

    def free(p):
        return checker.is_free(p) or exact.gap(p) >= CLEARANCE

    def report(label, sol):
        r = sol["x"][:, 0:3]
        nodes = sum(free(p) for p in r)
        edges = sum(all(free(p) for p in np.linspace(r[k], r[k + 1], 11))
                    for k in range(N_NODES))
        print(f"[plan] {label}: {sol['status']}, {sol['iterations']} it, "
              f"{sol['solve_time'] * 1e3:.0f} ms, fuel {sol['fuel']:.3f} m/s, slack "
              f"{sol['max_slack']:.1e} m; free nodes {nodes}/{N_NODES + 1}, "
              f"edges {edges}/{N_NODES}")
        return nodes + edges == 2 * N_NODES + 1

    r_eci, v_eci = reference_orbit()
    x0, xf = guess["x"][0], np.r_[goal, np.zeros(3)]  # end at rest at the hold point

    if args.compare:  # baseline: same solver, only a keep-out sphere at the port
        base = TrajectorySolver(keep_out=KEEP_OUT).solve(x0, xf, T, r_eci, v_eci, guess=guess)
        report("baseline (keep-out sphere)", base)
        out["baseline"] = base["x"][:, 0:3]

    # 3. Corridor rounds (successive convexification): planes around the latest
    # plan, re-solve inside a trust region; keep the best collision-free round.
    corridor = Corridor(checker, clearance=CLEARANCE + CORRIDOR_BUFFER)
    solver, ref, warm, best = None, guess["x"][:, 0:3], guess, None
    for rnd in range(1, SCP_ROUNDS + 1):
        tic = time.perf_counter()
        normals, offsets, closest = corridor.build(ref)
        print(f"[plan] round {rnd}: {np.count_nonzero(offsets > -1e8)} planes built in "
              f"{time.perf_counter() - tic:.1f} s (closest hull margin {closest:.2f} m)")
        planes = (normals, offsets, ref)
        if solver is None or normals.shape[1] > solver.n_planes:
            solver = TrajectorySolver(n_planes=normals.shape[1] + 4)  # room to grow
        sol = solver.solve(x0, xf, T, r_eci, v_eci, planes=planes, guess=warm)
        ok = report(f"round {rnd}", sol) and sol["success"] and sol["max_slack"] < 1e-6
        improved = best is None or sol["fuel"] < best[0]["fuel"] * (1 - 5e-3)
        if ok and (best is None or sol["fuel"] < best[0]["fuel"]):
            best = (sol, planes)
        if not (ok and improved):
            break
        ref, warm = sol["x"][:, 0:3], sol
    if best is None:
        raise RuntimeError("no collision-free corridor round")
    plan, planes = best
    print(f"[plan] best plan: fuel {plan['fuel']:.3f} m/s")
    out.update(plan=plan["x"][:, 0:3], corridor=(plan["x"][:, 0:3], planes[0], planes[1]),
               flight_plan=plan)

    if args.compare:  # same final corridor, RRT warm start vs straight-line cold start
        w = solver.solve(x0, xf, T, r_eci, v_eci, planes=planes, guess=guess)
        c = solver.solve(x0, xf, T, r_eci, v_eci, planes=planes, guess=None)
        print(f"[plan] warm start {w['iterations']} it {w['solve_time'] * 1e3:.0f} ms; "
              f"cold start {c['iterations']} it {c['solve_time'] * 1e3:.0f} ms ({c['status']})")

    # 4. Fly it in the full simulation (J2, drag, SRP, magnetic).
    out["flown"] = fly(checker, plan)["r"][::20]

    if not args.no_viewer:
        from viz import PlannerViz

        PlannerViz(checker, out).run()


if __name__ == "__main__":
    main()
