"""Reduce compact GPU audit outputs. Spectral errors are ratios, never percentages."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import os
import statistics

if __package__:
    from .download_data import DATA
    from .gpu_validate_grid import ROOT, MODES, PAIRS, load_map
else:
    from download_data import DATA
    from gpu_validate_grid import ROOT, MODES, PAIRS, load_map

POINT_LIMIT = .05
MAP_LIMIT = .01


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    """Only jointly valid solutions enter norms; retain denominators in the table."""
    good = [x for x in rows if x["ok"]]
    result = dict(total=len(rows), valid=len(good), failed=len(rows)-len(good),
                  above_5pct=sum(x["problem"] for x in good))
    for k in ("A_f","A_c"):
        denom = sum(x[k+"_ref2"] for x in good)
        result[k] = (sum(x[k+"_err2"] for x in good)/denom)**.5 if denom else None
        if good:
            worst = max(good, key=lambda x:x[k])
            result.update({k+"_median_point":statistics.median(x[k] for x in good),
                           k+"_max":worst[k], k+"_worst":worst["target"],
                           k+"_above_5pct":sum(x[k]>POINT_LIMIT for x in good)})
    for k in ("d_mu","d_n_f","d_nu"):
        if good:
            result["max_abs_"+k] = max(abs(x[k]) for x in good)
            result["median_abs_"+k] = statistics.median(abs(x[k]) for x in good)
    if rows and "attempt" in rows[0]:
        result.update(repeat_checked=sum(x["repeated"] for x in rows),
                      repeat_identical=sum(x["identical"] is True for x in rows),
                      retried=sum(x["retried"] for x in rows),
                      filled=sum(bool(x["fill"]) for x in rows),
                      missing=sum(x["iterations"] is None for x in rows))
    result["passes"] = bool(good and len(good)==len(rows) and not result["above_5pct"]
                            and max(result["A_f"],result["A_c"])<=MAP_LIMIT)
    return result


def row(base, ok, errors):
    if ok and (not errors or errors["A_f"] is None or errors["A_c"] is None):
        raise ValueError("Missing or undefined spectrum metric for a valid pair")
    return dict(**base, ok=ok, problem=not ok or max(errors["A_f"],errors["A_c"])>POINT_LIMIT,
                **(errors or {}))


def screen(pts, pairs):
    """Blind flags from calculated quantities only. Score them after flagging."""
    index = {(x["name"],x["target"],x["mode"]):x for x in pairs}
    results = []
    for x in pts:
        if x["mode"]!="mixed":
            continue
        def distinct(mode):
            return index[x["name"],x["target"],mode]["problem"]
        basic = not x["ok"] or x["retried"] or bool(x["fill"])
        flags = dict(retry=basic, fp64=distinct("fp64__mixed"),
                     reverse=distinct("mixed__reverse"), parallel=distinct("mixed__parallel"))
        flags["fp64_or_retry"] = flags["fp64"] or basic
        flags["fp64_or_reverse_or_retry"] = flags["fp64_or_retry"] or flags["reverse"]
        results.append(dict(name=x["name"], target=x["target"], **flags, mixed_problem=x["problem"]))
    counts = []
    for key in results[0]:
        if key in ("name","target","mixed_problem"):
            continue
        bad = sum(r["mixed_problem"] for r in results)
        tp = sum(r[key] and r["mixed_problem"] for r in results)
        flagged = sum(r[key] for r in results)
        counts.append(dict(rule=key, total=len(results), flagged=flagged, mixed_problems=bad,
                           detected=tp, missed=bad-tp, false_flags=flagged-tp,
                           precision=tp/flagged if flagged else None, recall=tp/bad if bad else None))
    return results, counts


def validate(path, directory):
    d=json.loads(path.read_text())
    source=directory/(path.stem+".npz")
    if path.stem!=d["name"] or hashlib.sha256(source.read_bytes()).hexdigest()!=d["sha256"]:
        raise ValueError(f"Wrong archive for {path}")
    r,targets,a=load_map(source)
    if targets!=d["targets"] or [x["target"] for x in d["rows"]]!=targets or vars(a)!=d["settings"]:
        raise ValueError(f"Grid/settings mismatch for {path}")
    if json.loads(str(r["params_json"]))!=d["params"]:
        raise ValueError("Parameters changed")
    return d


def generate(directory, destination, partial=False):
    files=sorted((destination/"grid").glob("*.json"))
    if not files or (not partial and (len(files)!=86 or {p.stem for p in files}!={p.stem for p in directory.glob("*.npz")})):
        raise ValueError("Expected complete set of 86 reports")
    specs, pts, pairs, maps, pairmaps = [], [], [], [], []
    for path in files:
        d=validate(path,directory)
        name=d["name"]
        spec = dict(name=name,**d["params"]["point"],**d["settings"],points=len(d["rows"]),
                    targets=" ".join(map(str,d["targets"])), sha256=d["sha256"], device=d["device"],
                    cupy=d["cupy"], numpy=d["numpy"], **d["params"]["thf"])
        specs.append(spec)
        for mode in MODES:
            block=[]
            for x in d["rows"]:
                m=x["modes"][mode]
                # A parallel point without a seed has no solution to compare.
                repeated = "identical" in m and "sha" in m
                block.append(row(dict(name=name,mode=mode,target=x["target"],ref_nu=x["ref_nu"],
                    ref_mu=x["ref_mu"],ref_nf=x["ref_nf"],nu=m.get("nu"),mu=m.get("mu"),n_f=m.get("n_f"),
                    converged=m.get("converged"),iterations=m.get("iterations"),dsig=m.get("dsig"),
                    ddm=m.get("ddm"),attempt=m.get("attempt"),fill=m.get("fill",""),
                    retried=any(s.get("rng") in (1001,1002) for s in m["log"]),
                    repeated=repeated,identical=m["identical"] if repeated else None,
                    repeat_ok=m.get("repeat_ok") if repeated else None,
                    n_calls=sum("rng" in s for s in m["log"])), m["ok"], m.get("official")))
            pts.extend(block)
            maps.append(dict(name=name,mode=mode,**metrics(block)))
        for a,b in PAIRS:
            block=[]
            label=a+"__"+b
            for x in d["rows"]:
                ok=x["modes"][a]["ok"] and x["modes"][b]["ok"]
                block.append(row(dict(name=name,mode=label,target=x["target"],
                                      left_ok=x["modes"][a]["ok"],right_ok=x["modes"][b]["ok"]),
                                 ok,x["pairs"].get(label)))
            pairs.extend(block)
            pairmaps.append(dict(name=name,mode=label,**metrics(block)))
    for fname,records in (("models",specs),("official_points",pts),("official_maps",maps),
                           ("problems",[x for x in pts if x["problem"]]),("gpu_pairs_points",pairs),
                           ("gpu_pairs_maps",pairmaps)):
        write_csv(destination/(fname+".csv"),records)
    summary=[]
    for data,by_map,kind in [(pts,maps,"official"),(pairs,pairmaps,"gpu")]:
        groups=defaultdict(list)
        for x in data:
            groups[x["mode"]].append(x)
        for mode,records in groups.items():
            selected=[x for x in by_map if x["mode"]==mode]
            complete=[x for x in selected if not x["failed"]]
            summary.append(dict(kind=kind,mode=mode,maps=len(selected),complete=len(complete),
                                pass_maps=sum(x["passes"] for x in selected),**metrics(records),
                                median_Af_complete=statistics.median(x["A_f"] for x in complete) if complete else None,
                                median_Ac_complete=statistics.median(x["A_c"] for x in complete) if complete else None))
    write_csv(destination/"summary.csv",summary)
    by_nu=defaultdict(list)
    for x in pts+pairs:
        by_nu[x["mode"],x["target"]].append(x)
    write_csv(destination/"by_nu.csv",[dict(mode=k[0],target=k[1],**metrics(v)) for k,v in sorted(by_nu.items())])
    # Coverage-matched aggregate across all independently started forward modes.
    idx=defaultdict(dict)
    for x in pts:
        idx[x["name"],x["target"]][x["mode"]]=x
    common=[group for group in idx.values() if all(group[m]["ok"] for m in MODES[:3])]
    write_csv(destination/"common.csv",[dict(mode=m,**metrics([g[m] for g in common])) for m in MODES[:3]])
    flags, detection = screen(pts, pairs)
    write_csv(destination/"mixed_flags.csv", flags)
    write_csv(destination/"mixed_detection.csv", detection)
    for x in summary:
        print(x["mode"],x["valid"],x["failed"],x["above_5pct"],x["pass_maps"],
              *(round(100*x[k],3) if x[k] is not None else "-" for k in ("A_f","A_c")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path(os.getenv("CASCADE_HUNTERS_DATA",DATA))/"theory/ipt")
    parser.add_argument("--out",type=Path,default=ROOT/"outputs/gpu_validation")
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    generate(args.input,args.out,args.partial)
