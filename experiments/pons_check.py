"""Cross-check the exact solver labels against Pascal Pons's public online solver (https://connect4.gamesolver.org).

    python3 experiments/pons_check.py

Compares every 8th position of data/solver_positions.csv (50 positions): the sign of the online score for each
playable column (win / draw / loss for the mover) must equal our label.  Run from the repository root.
"""
import csv, json, subprocess, time
rows = list(csv.DictReader(open("data/solver_positions.csv")))
sel = rows[::8]            # every 8th position -> 50 positions
bad = 0; n = 0; cells = 0
for r in sel:
    seq = r["sequence"]
    url = f"https://connect4.gamesolver.org/solve?pos={seq}"
    try:
        sc = json.loads(subprocess.run(["curl","-sL","--max-time","30",url],capture_output=True,text=True).stdout)["score"]
    except Exception as e:
        print("ERR", r["id"], e); continue
    mine = [None if v == "x" else int(v) for v in r["values"].split()]
    n += 1
    for m, s in zip(mine, sc):
        if m is None:
            continue
        cells += 1
        theirs = 0 if s == 0 else (1 if s > 0 else -1)
        if s == 100:          # their code for "column full"
            continue
        if theirs != m:
            bad += 1; print("MISMATCH", r["id"], seq, mine, sc); break
    time.sleep(0.4)
print(f"positions compared: {n}, move values compared: {cells}, positions with a mismatch: {bad}")
