"""Arm-arm clearance table (sort, test seeds 100000-100029) incl. refined surface distances where available."""
import glob, json, os
OUT = "/home/qhhu/yushi/proj/exp/audit_fairness/out/"
ref = {}
for f in glob.glob(OUT + "refine_*.json"):
    for e in json.load(open(f))["episodes"]:
        if "error" not in e:
            ref[(os.path.basename(f)[7:-5], e["seed"])] = e
rows = []
for f in sorted(glob.glob(OUT + "sort_*.json")):
    tag = os.path.basename(f)[:-5]
    eps = [e for e in json.load(open(f))["episodes"] if "error" not in e]
    hp = [e for e in eps if e["n_hull_pen"] > 0]; h1 = [e for e in eps if e["n_hull_lt1cm"] > 0]
    bp = [e for e in eps if e["n_box_pen"] > 0]; b1 = [e for e in eps if e["n_box_lt1cm"] > 0]
    s1 = [e for e in eps if ref.get((tag, e["seed"]), {}).get("n_surf_lt1cm", 0) > 0]
    s3 = [e for e in eps if ref.get((tag, e["seed"]), {}).get("n_surf_lt3mm", 0) > 0]
    missing = [e["seed"] for e in h1 if (tag, e["seed"]) not in ref]
    det = "; ".join(f"{e['seed']}{'(S)' if e['success'] else '(F)'} hull {100*e['min_hull']:.1f}cm/{e['n_hull_lt1cm']}st box {100*e['min_box']:.1f}cm"
                    + (f" surf {100*ref[(tag,e['seed'])]['min_surface']:.2f}cm/{ref[(tag,e['seed'])]['n_surf_lt1cm']}st<1cm,{ref[(tag,e['seed'])]['n_surf_lt3mm']}st<3mm"
                       if (tag, e['seed']) in ref and ref[(tag, e['seed'])]['min_surface'] is not None else "") for e in h1)
    print(f"{tag:38s} succ {sum(e['success'] for e in eps):2d}/{len(eps)} | eps hull<0 {len(hp)} hull<1cm {len(h1)} | box<0 {len(bp)} box<1cm {len(b1)} | surface<1cm {len(s1)} surface<3mm {len(s3)}"
          + (f" [refine missing {missing}]" if missing else "") + (f"\n      {det}" if det else ""))
