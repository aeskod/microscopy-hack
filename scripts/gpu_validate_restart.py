"""Re-solve frozen control-map checkpoints, without fitting an initial state to the reference."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

if __package__:
    from .download_data import DATA
    from .gpu_validate_grid import ROOT, CONTROL, load_map, observables, distance, valid
    from .gpu_validate_saved import direct_report_check
else:
    from download_data import DATA
    from gpu_validate_grid import ROOT, CONTROL, load_map, observables, distance, valid
    from gpu_validate_saved import direct_report_check


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(os.environ.get("CASCADE_HUNTERS_DATA",DATA))/"theory/ipt")
    parser.add_argument("--out",type=Path, default=ROOT/"outputs/gpu_validation")
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    report=direct_report_check(ROOT)
    (a.out/"direct_from_npz.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if not all(row.get("matches_report") for row in report["comparisons"]):
        raise RuntimeError("Expected complete raw direct benchmark on the WSL host")
    ref,targets,settings=load_map(a.input/(CONTROL+".npz"))
    for name in ("IPT_U","IPT_U2","IPT_T0"):
        os.environ.pop(name,None)
    sys.path[:0]=[str(ROOT/"src"),str(ROOT/"external/tbg-ipt/src")]
    rows=[]
    with tempfile.TemporaryDirectory() as work:
        params=Path(work)/"model.json"
        params.write_text(str(ref["params_json"]))
        os.environ.update(IPT_TERMS="lmf",IPT_PARAMS=str(params))
        from ipt_gpu import solve_resident
        for target in (.9,1.8):
            i=targets.index(target)
            truth={key:ref[key][i] for key in ("A_f","A_c","mu","n_f","nu")}
            sources=[ROOT/"outputs"/p/f"nu_{target:+.2f}.npz" for p in
                     ("cpu-grid-01","perf40/full","perf5/cli","streams/final/parallel_01")]
            if target==1.8:
                sources += [ROOT/f"outputs/perf5/branches/full-mixed0-seed{n}.npz" for n in (2001,2002)]
            for source in sources:
                with np.load(source) as s:
                    assert np.array_equal(s["w"],ref["w"]) and float(s["T"])==settings.T
                    assert json.loads(str(s["params_json"]))["thf"]==json.loads(str(ref["params_json"]))["thf"]
                    assert valid(s,target)
                    seed={k:s[k] for k in ("w","dm","sig","mu")}
                    initial=observables(s)
                for tol in (5e-3,5e-4,5e-5):
                    result=solve_resident(target,settings.T,settings.sample_len,settings.wmax,settings.dw,
                                          eta=settings.eta,seed=seed,mix=.1,maxit=400,verbose=False,
                                          tol_sig=tol,tol_dm=tol/10)
                    new=observables(result)
                    row=dict(target=target,source=str(source.relative_to(ROOT)),tol_sig=tol,tol_dm=tol/10,
                             mix=.1,limit=400,iterations=len(result["hist"]),ok=valid(result,target),
                             dsig=result["hist"][-1,7],ddm=result["hist"][-1,8])
                    for label,l,r in [("before",truth,initial),("after",truth,new),("movement",initial,new)]:
                        delta=distance(l,r)
                        row.update({label+"_"+k:delta[k] for k in ("A_f","A_c","d_mu","d_n_f")})
                    rows.append(row)
    with (a.out/"restart.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),"restart solves;",report["raw_comparisons_performed"],"raw comparisons")


if __name__=="__main__":
    main()
