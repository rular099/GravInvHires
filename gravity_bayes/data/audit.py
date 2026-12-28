"""Read-only GemPy audit and offline extraction. Training never receives a recipe."""
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import importlib.metadata as md
import importlib.util
import os
import resource
import time
import numpy as np

SOURCE = ('generate.py','geology.py','stations.py','pick_nodes.py','native.py','evaluate.py',
          'kernel.cpp','gravity.py','fast_forward.py','raw_traces.npz','choices.npz')
INDEX = ('index.csv','summary.json','station_split.json')
FORBIDDEN = ('unit_id','reference_kg_m3','model_recipe','fault_block','background_kg_m3',
             'depth_priors','anchor','station_id','seed','scenario','density','signature')
PROFILES = {'C0':['observation'], 'C1':['observation','external_seafloor'],
            'C2':['observation','external_seafloor','soft_grid_logs'],
            'C3-code':['observation','generator_seafloor','exact_grid_logs','selected_nodes','derived_M']}


def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def read_index(root):
    with (Path(root)/'index.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def controls(m, r):
    recipe=json.loads(m['model_recipe'].item())
    sid=int(r['scenario'])
    require(recipe['scenario']==sid and recipe['case']==r['geology'], "scenario")
    angles=np.deg2rad(recipe['angle_deg'])
    groups, slopes, extra={}, {}, []
    for group, j, _, anchor in recipe['depth_priors']:
        heights=groups.setdefault(group,[])
        require(j==len(heights) and (not heights or heights[-1]<anchor), "anchor order")
        heights.append(anchor)
        elem=recipe['constraints'][group][group+str(j+1)]
        pts=elem['points']
        if group=='Fold':
            expected=22 if j in (0,len(recipe['constraints'][group])-1) else 6
        else:
            expected=8 if sid in (6,7,10) or (sid==9 and group=='Lower') else 4
            nx,ny,nz=elem['orientations'][0][3:]
            slope=(nx*np.cos(angles)+ny*np.sin(angles))/nz
            require(abs(slopes.setdefault(group,slope)-slope)<1e-7,'slope inconsistent')
        require(len(pts)-expected in (0,1),'control count')
        if len(pts)>expected:
            xx,yy,_=pts[-1]
            require(np.any((m['station_ix']+.5==xx)&(m['station_iy']+.5==yy)), 'extra station')
            extra.append([group,j,xx,yy])
    ids=np.unique(m['unit_id'])
    require(ids[0]==0 and ids[-1]<len(m['unit_names']),'unit index')
    names=m['unit_names'][ids[1:]].tolist()
    pal=m['reference_kg_m3'][ids[1:]].tolist()
    require(all(1890<=p<=3510 for p in pal),'active density')
    states=[]
    for name,p in zip(names,pal):
        if name=='Body':
            require(2500<=p<=2730 or 3000<=p<=3260,'Body family')
            states.append('body_low' if p<=2730 else 'body_high')
        elif name=='Basement' and sid==5:
            require(2940<=p<=3220,'basement')
            states.append('basement')
        else:
            states.append('lower_atom' if p==1890 else 'upper_atom' if p==3510 else 'interior')
    if sid==1:
        n=len(groups['Series'])
        require(4<=n<=7 and names==[f'Series{i+1}' for i in range(n)]+['Basement'], 'scene1 layout')
        require(.012<=slopes['Series']<=.044,'slope')
    alpha=recipe['rock_weight']
    require(.54<=alpha<=.81,'alpha')
    special={k:recipe[k] for k in ('fold','fault','intrusion') if recipe[k] is not None}
    d=2+sum(map(len,groups.values()))+len(slopes)+len(pal)+sum(map(len,special.values()))
    return dict(scenario=sid,groups=groups,slopes=slopes,theta=float(angles),alpha=alpha,
                density=pal,states=states,units=names,eta_audit=extra,special=special,
                compact_dim=d,continuous_dim=d-states.count('lower_atom')-states.count('upper_atom'))


def one(root,row,stations,check_hash):
    for k in ('density','fields','metadata'):
        path=root/row[k]
        require(path.stat().st_size==int(row[k+'_bytes']),k+' size')
        if check_hash:
            require(sha256(path.read_bytes()).hexdigest()==row[k+'_sha256'],k+' hash')
    rho,obs=(np.load(root/row[k],allow_pickle=False) for k in ('density','fields'))
    for key,a,shape in [('density',rho,(30,200,200)),('fields',obs,(4,200,200))]:
        require(a.shape==shape and a.dtype==np.float32 and np.isfinite(a).all(),key+' contract')
    with np.load(root/row['metadata'],allow_pickle=False) as f:
        m=dict(f)
    for k,v in m.items():
        if v.dtype.kind in 'fc':
            require(np.isfinite(v).all(),k+' nonfinite')
    require(m['model'].item()==row['id'] and m['split'].item()==row['split'] and
            int(m['seed'])==int(row['seed']),'identity')
    require(m['field_names'].tolist()==['gz','gxz','gyz','gzz'] and m['observation_z_m']==-100,'survey')
    require(m['water_bottom_km'].shape==(200,200) and m['unit_id'].shape==rho.shape
            and m['fault_block'].shape==rho.shape and m['background_kg_m3'].shape==(30,), 'metadata shape')
    require(np.array_equal(rho.mean((1,2),dtype=np.float64),m['background_kg_m3']),'mean')
    require(set(m['station_id']).issubset(stations[row['split']]) and
            m['station_id'].tolist()==list(map(int,row['station_ids'].split())), 'station split')
    require(np.array_equal(rho[:,m['station_iy'],m['station_ix']].T,m['station_logs'].astype('f4')), 'well')
    require(set(m['selected_station_id'])==set(m['station_id']), 'nodes')
    ctl=controls(m,row)
    types={k:str(v.dtype) if v.dtype.kind!='U' else 'unicode' for k,v in m.items()}
    return ctl,types,np.square(obs,dtype=np.float64).mean((1,2)) if row['split']=='train' else None


def audit(root,generator,out,quick=False,scene1=False):
    root,generator,out=map(Path,(root,generator,out))
    start=time.monotonic()
    missing=[k for k in SOURCE if not (generator/k).is_file()]+[k for k in INDEX if not (root/k).is_file()]
    missing.extend(k for k in ['fields','density','metadata'] if not (root/k).is_dir())
    write(out/'missing.json',missing)
    require(not missing, f"missing required inputs: {missing}")
    hashes={f:sha256(((generator if f in SOURCE else root)/f).read_bytes()).hexdigest() for f in SOURCE+INDEX}
    records=read_index(root)
    summary=json.loads((root/'summary.json').read_text())
    stations={s:set(v) for s,v in json.loads((root/'station_split.json').read_text()).items()}
    require(sum(map(len,stations.values()))==len(set.union(*stations.values()))==236,'station overlap')
    require(len(set(r['id'] for r in records))==len(records)==summary['count']==10000,'IDs')
    require(Counter(r['split'] for r in records)==summary['per_split'],'split count')
    if scene1:
        records=[r for r in records if r["scenario"]=="1"]
        require(len(records)==833,"scenario 1 census")
    counts, signatures, atoms, extra=Counter(),{},Counter(),Counter()
    failures, labels, train, types=[],{},[],None
    for i,r in enumerate(records):
        try:
            c,fields,energy=one(root,r,stations,not quick)
            if types is None: types=fields
            require(fields==types,'metadata types differ')
            if energy is not None: train.append(energy)
            s=c['scenario']
            counts[s]+=1
            atoms.update(c['states'])
            extra[s]+=len(c['eta_audit'])
            sig=signatures.setdefault(s,Counter())
            sig[str((c['compact_dim'],c['continuous_dim'],tuple(c['units'])))]+=1
            labels[r['id']]=c
        except Exception as exc:
            failures.append([r['id'],type(exc).__name__,str(exc)])
        if (i+1)%250==0: print(i+1,len(failures),flush=True)
    cache_file=out/'cache.json'
    if quick:
        require(cache_file.exists() and (cache:=json.loads(cache_file.read_text()))['complete']
                and cache['index_sha256']==hashes['index.csv'],'need completed checksum staging')
    report=dict(hashes=hashes,counts=counts,scope="s1" if scene1 else "all",
                splits=Counter(r['split'] for r in records),failures=failures,
                training_rms=np.sqrt(np.mean(train,0)).tolist() if train else None,atoms=atoms,
                additional_controls=extra,metadata_dtypes=types,signatures=signatures,
                permissions=PROFILES,forbidden=FORBIDDEN, parent_id='original sample ID',
                original_commit=None,original_version='content hashes (source snapshot)',
                original_dependencies=summary['versions'], master_seed=summary['seed'],
                environment={k:md.version(k) for k in ('numpy','scipy','torch','PyYAML') if __import__('importlib').util.find_spec('yaml' if k=='PyYAML' else k)},
                python=platform.python_version(),checked_hashes='cache_check.py' if quick else 'direct',
                rules=dict(density='float32 kg/m3 ZYX hard rock IDs, fractional water, station_logs forced',
                           observation='float32 C,Y,X gz mGal, gxz gyz gzz E, -100m, 1km voxels',
                           boundary='layer demeaning then 800-period finite cell FFT, crop, channel demeaning',
                           wells='5 nearest aligned nodes, d2^-1.3, alpha in [.54,.81], d2 in km2 / 50',
                           prior='balanced scenarios, 5..20 stations, 10..50 nodes, p jitter +/-140 clipped 1890/3510',
                           rejection='80 tries: water mask, exposure, fault contact, topology and density range',
                           rejected=sum(int(r['attempt'])-1 for r in records)),
                elapsed_s=round(time.monotonic()-start,3),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out/'generator_contract.json',report)
    write(out/'missing.json',failures)
    require(not failures,'blocked: see generator_contract.json')
    write(out/'parameter_schema.json',schema())
    write(out/'labels.json',labels)
    print('P0 passed',len(labels),report['elapsed_s'])


def schema():
    spec=[
        ('n','count','depth_priors','all','discrete',None,'group counts'),
        ('theta','rad','angle_deg','all','interval',[-np.pi,np.pi],'seam'),
        ('anchor','km','depth_priors[][3]','each horizon','first, log gaps',None,'none'),
        ('slope','1','constraints.orientations','planar','bounded',None,'per style'),
        ('fault','km,1,km','fault','6,7,9,10','signed bounded',None,'signed slip'),
        ('fold','km,km,rad','fold','2,11','bounded',None,'half phase'),
        ('intrusion','km','intrusion','8,11,12','bounded',None,'six coordinates'),
        ('alpha','1','rock_weight','all','logit',[.54,.81],'none'),
        ('density','kg/m3','reference_kg_m3','active rock','logit',[1890,3510],'endpoint atoms, Body families and special basement'),
        ('eta','km','constraints.points','additional controls','audit only',None,'not a model input')]
    return [dict(name=k,unit=u,source_path=s,active_when=a,transform=t,bounds=b,atom_policy=p,
                 geometry_group='from recipe offline',canonical_order=i) for i,(k,u,s,a,t,b,p) in enumerate(spec)]


if __name__=='__main__':
    audit(os.environ['DATA_ROOT'],os.environ['GENERATOR_ROOT'],Path(os.environ['RUN_ROOT'])/('audit_s1' if os.getenv('SCOPE')=='s1' else 'audit'),
          os.getenv('VERIFIED_CACHE')=='1', os.getenv('SCOPE')=='s1')
