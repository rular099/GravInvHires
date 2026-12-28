"""AC0: use only the original generator, in its own environment, without exporting samples."""
import csv,os,sys,json,time,resource
from pathlib import Path
import numpy as np

def main():
    root=Path(os.environ["DATA_ROOT"])
    sys.path.insert(0,os.environ['GENERATOR_ROOT'])
    from stations import draw,POOLS
    from geology import density,structure
    import gravity
    tags=np.load(Path(os.environ['GENERATOR_ROOT'])/'choices.npz',allow_pickle=False)['tags']
    op=gravity.operators()
    start=time.monotonic()
    with (root/'index.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    records=[]
    for scene in range(1,13):
        for r in [r for r in rows if int(r["scenario"])==scene and r['split']=='train'][:3]:
            rng=np.random.default_rng(int(r['seed']))
            c,d2=draw(rng,POOLS[r['split']],tags)
            unit,block,recipe=structure(scene,c,rng)
            rho,p=density(c,d2,unit,recipe,rng)
            g=gravity.compute(rho,op)[1].astype('f4')
            truth=np.load(root/r['density'],allow_pickle=False)
            obs=np.load(root/r['fields'],allow_pickle=False)
            with np.load(root/r['metadata'],allow_pickle=False) as m:
                report=dict(id=r['id'],scenario=scene,rho_max=float(abs(rho-truth).max()),
                    fields_max=abs(g-obs).max((1,2)).tolist(),unit_mismatch=int((unit!=m['unit_id']).sum()),
                    blocks=int((block!=m['fault_block']).sum()),palette_max=float(abs(p-m['reference_kg_m3']).max()),
                    recipe_constraints_match=recipe['constraints']==json.loads(m['model_recipe'].item())['constraints'])
            records.append(report)
            print(report,flush=True)
    ok=len(records)==36 and all(r['rho_max']==0 and max(r['fields_max'])<=2e-5 and not r['unit_mismatch']
          and not r['blocks'] and r['palette_max']==0 and r['recipe_constraints_match'] for r in records)
    out=Path(os.environ['RUN_ROOT'])/'audit'/'native_replay.json'
    out.write_text(json.dumps(dict(passed=ok,elapsed_s=time.monotonic()-start,
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,rows=records),indent=2))
    if not ok: raise RuntimeError('Native replay mismatch')

if __name__=='__main__': main()
