"""Rerun the v2.3 experiments and compare numeric cells with archived tables.

python digits/verify_v23.py --root . --output audit_output/recomputed
The archive's ml/, results/, disk_experiment.py and reproduce.py are required.
"""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
import platform
import re
import subprocess
import sys


def compare_cells(a,b):
    if a==b:
        return 0.
    x,y=float(a),float(b)
    if not (isfinite(x) and isfinite(y) and isclose(x,y,abs_tol=1e-10,rel_tol=1e-11)):
        raise AssertionError((a,b))
    return abs(x-y)


def compare_csv(old,new):
    with old.open(encoding="utf-8-sig",newline="") as a, new.open(encoding="utf-8-sig",newline="") as b:
        oldrows,newrows=list(csv.reader(a)),list(csv.reader(b))
    assert oldrows and len(oldrows)==len(newrows) and oldrows[0]==newrows[0],(old,new)
    maximum=0.
    for i,(arow,brow) in enumerate(zip(oldrows[1:],newrows[1:]),1):
        assert len(arow)==len(brow)==len(oldrows[0]),i
        for col,(a,b) in enumerate(zip(arow,brow)):
            try:
                maximum=max(maximum,compare_cells(a,b))
            except (AssertionError,ValueError) as err:
                raise AssertionError((old.name,i,oldrows[0][col],a,b)) from err
    return {"rows":len(oldrows)-1, "max_abs_numeric_difference":maximum}


def compare(root,output):
    result={}
    for name,src,sub in [
            ("median_risk.csv","results","scalar"),("anisotropy.csv","results","scalar"),
            ("accuracy_runs.csv","ml","accuracy"),("accuracy_summary.csv","ml","accuracy"),
            ("marge_resume.csv","ml","margin"),("marge_tirages.csv","ml","margin"),
            ("rotation_runs.csv","ml","rotation"),("rotation_summary.csv","ml","rotation"),
            ("rotation_ranges.csv","ml","rotation")]:
        result[name]=compare_csv(root/src/name,output/sub/name)
    a=(root/"disk-experiment-results.txt").read_text(encoding="utf-8-sig")
    b=(output/"disk_run.txt").read_text(encoding="utf-8-sig")
    numbers=r"[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?"
    aa,bb=re.findall(numbers,a),re.findall(numbers,b)
    assert len(aa)==len(bb)==15
    result["disk-experiment-results.txt"]={"rows":3,"max_abs_numeric_difference":
                                            max(compare_cells(x,y) for x,y in zip(aa,bb))}
    saved=json.loads((root/"results"/"validation.json").read_text(encoding="utf-8-sig"))
    calc=json.loads((output/"scalar"/"validation.json").read_text(encoding="utf-8-sig"))
    result["validation.json"]={k:compare_cells(saved[k],calc[k]) for k in saved
                               if isinstance(saved[k],(float,int))}
    report={"tables":result,"tolerances":{"absolute":1e-10,"relative":1e-11},
            "environment":{k:calc[k] for k in ("numpy","scipy","python")},
            "platform":platform.platform(),"fixed_training_and_test":True}
    (output/"reproduction_comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report


def run(root,output,compare_only=False):
    root,output=Path(root).resolve(),Path(output).resolve()
    if output==root or output in (root/"ml",root/"results"):
        raise ValueError("Choose an output directory separate from archived files.")
    output.mkdir(exist_ok=True,parents=True)
    if not compare_only:
        ml=root/"ml"
        if not (ml/"optdigits.zip").is_file():
            raise FileNotFoundError("The bundled offline dataset ml/optdigits.zip is required.")
        archive=str(ml/"optdigits.zip")
        for label,args in [
            ("scalar",[root/"reproduce.py","--output",output/"scalar"]),
            ("disk",[root/"disk_experiment.py"]),
            ("accuracy",[ml/"classify_digits.py","--archive",archive,"--output",output/"accuracy"]),
            ("margin",[ml/"marges.py","--archive",archive,"--output",output/"margin"]),
            ("rotation",[ml/"rotation_digits.py","--model-dir",ml,"--archive",archive,
                         "--reference",ml/"accuracy_runs.csv","--output",output/"rotation"])]:
            print(f"Recomputing {label}",flush=True)
            with (output/(label+"_run.txt")).open("w",encoding="utf-8") as log:
                subprocess.run([sys.executable,*map(str,args)],cwd=root,stdout=log,check=True)
    return compare(root,output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--output",type=Path,default=Path("recomputed"))
    parser.add_argument("--compare-only",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.root,args.output,args.compare_only),indent=2))
