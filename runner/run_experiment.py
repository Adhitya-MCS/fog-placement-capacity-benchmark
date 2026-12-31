"""Corrected experiment harness using the UNCHANGED vendored YAFS engine."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path

_project_root=Path(__file__).resolve().parents[1]
if str(_project_root) not in sys.path:sys.path.insert(0,str(_project_root))
from config.protocol import CONFIRMATION_ALGORITHMS,DRAIN_MS,EMISSION_MS
from config.topology_params import C_ATTACH,CLOUD_PR_MS,RHO_MAX
from config import load_profiles
from config.load_profiles import per_camera_load
from config.users_params import DEADLINE_MS
from config.users_params import DESIGNS,level_label
from generator.generate_scenario import generate_applications,generate_users
from generator.hierarchical_topology import generate_hierarchical_topology,load_cameras,scale_ipt
from runner.run_simulation import run_simulation
from runner.search import optimize,STRATEGIES,BASELINES,ORDERED
from runner.integrity import verify_yafs
from analysis.constraint_analysis import compute_metrics_for_trace


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'big')


def camera_seed(seed,topology_seed,run):
    # Karakteristik kamera (fps dasar, fase) sama antarlevel dalam satu run; hanya level yang berubah.
    return stable_seed(seed,topology_seed,run,'apps')


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def placement_report(topology,applications,allocation):
    """Node tujuan tiap DET, tier, reservasi CPU/RAM, dan pemeriksaan admission (fog <= 100% IPT dan RAM; cloud tidak dibatasi)."""
    nodes={e['id']:e for e in topology['entity']}
    modules={m['name']:(a,m) for a in applications for m in a['module'] if m['type']=='MODULE'}
    rows,load=[],{}
    for item in allocation:
        if item['module_name'] not in modules:continue   # aktuator tidak dioptimasi
        app,module=modules[item['module_name']]
        node=nodes[item['id_resource']]
        rows.append(dict(app=app['name'],camera=app['camera'],hotspot=app.get('hotspot'),fps=app['fps'],cpu_rate=module['cpu_rate'],
            ram_mb=module['RAM'],node=item['id_resource'],tier=node['type']))
        entry=load.setdefault(str(item['id_resource']),dict(tier=node['type'],cpu_reserved=0.0,ipt=node['IPT'],ram_reserved=0.0,ram_mb=node['RAM']))
        entry['cpu_reserved']+=module['cpu_rate']
        entry['ram_reserved']+=module['RAM']
    ok=all(v['tier']=='CLOUD' or (v['cpu_reserved']<=v['ipt']*(1+1e-9) and v['ram_reserved']<=v['ram_mb']) for v in load.values())
    tiers={}
    for r in rows:
        t=tiers.setdefault(r['tier'],dict(services=0,requests_per_second=0.0,cpu_reserved=0.0))
        t['services']+=1;t['requests_per_second']+=r['fps'];t['cpu_reserved']+=r['cpu_rate']
    return dict(admission_ok=ok,services=rows,node_load=load,tier_summary=tiers)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='New result/scenario directory; never overwrite')
    p.add_argument('--design',choices=sorted(DESIGNS),default='normal',help='Load level design (only normal: one level at nominal fps)')
    p.add_argument('--manifest',type=Path,required=True,help='Camera manifest CSV (cam_id,intersection_id,zone_id,lat,lon)')
    p.add_argument('--topology-seed',type=int,default=42)
    p.add_argument('--cloud-pr',type=float,default=CLOUD_PR_MS,help='One-way L3-cloud propagation, ms')
    p.add_argument('--sizing',choices=['rule','manifest'],default='rule',help='Topology sizing: rule (L1 per intersection group, L2 from residual load) or manifest (legacy l1_group, one L2 per zone)')
    p.add_argument('--rho-max',type=float,default=RHO_MAX,help='Planning utilisation target used by rule sizing (placement admission stays at 100%% of IPT)')
    p.add_argument('--c-attach',type=int,default=C_ATTACH,help='Max cameras attached to one L1 (rule sizing)')
    p.add_argument('--deadline',type=float,default=DEADLINE_MS,help='Fixed application deadline, ms (fixed-deadline designs only)')
    p.add_argument('--load-condition',choices=load_profiles.all_conditions(),default=load_profiles.UNIFORM,help='Per-camera load condition on the baseline infrastructure: uniform (baseline) or hotspot location H1-H3 x concentration factor k (stress profile outside the baseline; total request rate unchanged)')
    p.add_argument('--ipt-scale',type=float,default=1.0,help='Joint factor on IPT of L2, L3 and cloud (capacity sensitivity of MIPS-derived IPT; L1 and node counts unchanged)')
    p.add_argument('--seed',type=int,default=20260909)
    p.add_argument('--runs',type=int,default=30)
    p.add_argument('--algorithms',default=','.join(CONFIRMATION_ALGORITHMS),help='Algorithms: Greedy, Nearest, MinLatency, GA, PSO, Random (config/protocol.CONFIRMATION_ALGORITHMS) and order variants GreedyDesc, GreedyRand, MinLatencyDesc, MinLatencyRand')
    p.add_argument('--budget',type=int,default=3000)
    p.add_argument('--duration',type=float,default=EMISSION_MS,help='Emission window, ms')
    p.add_argument('--drain-time',type=float,default=DRAIN_MS)
    args=p.parse_args()
    levels=DESIGNS[args.design]
    algorithms=args.algorithms.split(',')
    if len(set(algorithms))!=len(algorithms):p.error('Duplicate algorithm')
    if not set(algorithms)<=set([*BASELINES,*ORDERED,*STRATEGIES]):p.error('Unknown algorithm')
    if args.runs<1 or args.budget<1 or args.cloud_pr<0 or args.deadline<=0 or not args.rho_max>0 or args.c_attach<1:p.error('Invalid size, runs, budget, cloud propagation, deadline, rho-max, or c-attach')
    if args.deadline!=DEADLINE_MS and not any(level[2] for level in levels):p.error('--deadline applies to fixed-deadline designs only')
    if any(not math.isfinite(x) for x in [args.duration,args.drain_time]) or args.duration<=0 or args.drain_time<0:p.error('Invalid observation windows')
    # Topologi dibangun dari beban NOMINAL (aturan sizing tidak membaca FPS aplikasi) dan dipakai ulang di semua kondisi beban;
    # profil beban memvalidasi manifest (tepat 12 kamera hotspot) sebelum folder hasil dibuat.
    cameras=load_cameras(args.manifest)
    topology,camera_to_l1=generate_hierarchical_topology(cameras,args.cloud_pr,sizing=args.sizing,rho_max=args.rho_max,c_attach=args.c_attach)
    if not args.ipt_scale>0:p.error('--ipt-scale must be positive')
    if args.ipt_scale!=1.0:topology=scale_ipt(topology,args.ipt_scale)   # node dihitung dari IPT nominal; hanya kapasitas yang diskalakan
    # Profil per run. Kondisi heterogen memakai seed pola tersendiri (bergantung pada seed master, run, dan lokasi; tidak pada s,
    # algoritma, fase, atau seed pencarian).
    location=(load_profiles.parse_condition(args.load_condition) or (None,))[0]
    profiles={run:per_camera_load(args.load_condition,cameras,args.deadline,
        pattern_seed=stable_seed(args.seed,args.topology_seed,run,location,'pattern') if load_profiles.parse_spread(args.load_condition) is not None else None)
        for run in range(1,args.runs+1)}
    profile=profiles[1]
    yafs_hashes=verify_yafs()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest_sha=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    # Run mengikuti skenario baseline hanya bila tidak ada opsi yang keluar dari nilai kunci (config/baseline.py).
    from config import baseline
    locked=json.loads(baseline.LOCK.read_text())
    off_baseline=[name for name,ok in [('design',args.design=='normal'),('manifest',manifest_sha==locked['scenario']['manifest']['sha256']),
        ('cloud-pr',args.cloud_pr==CLOUD_PR_MS),('sizing',args.sizing=='rule'),('rho-max',args.rho_max==RHO_MAX),('c-attach',args.c_attach==C_ATTACH),
        ('deadline',args.deadline==DEADLINE_MS),
        ('duration',args.duration==EMISSION_MS),('drain-time',args.drain_time==DRAIN_MS),
        ('topology-seed',args.topology_seed==42),('load-condition',args.load_condition==load_profiles.UNIFORM),('ipt-scale',args.ipt_scale==1.0)] if not ok]
    if off_baseline:print(f'PERINGATAN: di luar skenario baseline ({baseline.VERSION}): '+', '.join(off_baseline),flush=True)
    write_json(args.output/'manifest.json',{**vars(args),'output':str(args.output),'manifest':str(args.manifest),'manifest_sha256':manifest_sha,
        'baseline_version':baseline.VERSION,'baseline_conformant':not off_baseline,'off_baseline_options':off_baseline,
        'load_profile_version':load_profiles.PROFILE_VERSION,'topology_sha256':hashlib.sha256(json.dumps(topology,sort_keys=True).encode()).hexdigest(),
        'load_profile_sha256':hashlib.sha256(json.dumps([profiles[r] for r in sorted(profiles)],sort_keys=True).encode()).hexdigest(),
        'engine':'unchanged local YAFS source','yafs_sha256':yafs_hashes,
        'python':platform.python_version(),'packages':{k:importlib.metadata.version(k) for k in ['simpy','networkx','numpy','pandas','scipy']},
        'experiment_sha256':{str(f.relative_to(_project_root)):hashlib.sha256(f.read_bytes()).hexdigest() for d in ['config','generator','placements','runner','analysis'] for f in (_project_root/d).rglob('*.py')},
        'units':'canonical bytes/ms, engine BW divided by 1e6, simulation clock ms',
        'cpu':'static admission with cpu_rate = instructions x arrival rate (= instructions/deadline only when deadline is the frame interval); native per-module execution',
        'network':'native YAFS link queuing including propagation; not altered',
        'traffic':'one periodic camera stream (random phase) per BOT task, integer-ms replay',
        'statistics':'paired by scenario and run'})
    for level in levels:
        layers,fps_multiplier,fixed_deadline=level
        workload=level_label(args.design,level)
        for run in range(1,args.runs+1):
            instance=args.output/f'apps_{workload}'/f'run_{run}'
            scenario=instance/'scenario'
            scenario.mkdir(parents=True)
            app_seed=camera_seed(args.seed,args.topology_seed,run)
            traffic_seed=stable_seed(args.seed,args.topology_seed,workload,run,'traffic')
            profile=profiles[run]
            applications=generate_applications(cameras,layers,fps_multiplier,app_seed,fixed_deadline,0.0,args.deadline,
                per_camera=None if args.load_condition==load_profiles.UNIFORM else profile)
            users=generate_users(applications,camera_to_l1,app_seed)
            for filename,value in [('networkDefinition.json',topology),('appDefinition.json',applications),('usersDefinition.json',users),
                    ('loadProfile.json',dict(profile,cameras=[c['cam_id'] for c in cameras],intersections=[c['intersection_id'] for c in cameras]))]:
                write_json(scenario/filename,value)
            for algorithm in algorithms:
                allocation,search=optimize(algorithm,topology,applications,users,
                    stable_seed(app_seed,workload,algorithm),args.budget)
                write_json(scenario/f'allocDefinition{algorithm}.json',{'initialAllocation':allocation})
                result=instance/algorithm
                run_simulation(algorithm+'Placement',args.duration,results_dir=result,
                    scenarios_dir=scenario,drain_time=args.drain_time,run_seed=traffic_seed)
                write_json(result/'time_log.json',search)
                write_json(result/'placement.json',placement_report(topology,applications,allocation))
                identity=dict(algorithm=algorithm,workload=workload,design=args.design,layers=layers,fps_multiplier=fps_multiplier,fixed_deadline=fixed_deadline,run=run,
                    instance_id=f'{args.seed}:{args.topology_seed}:{workload}:{run}',
                    application_seed=app_seed,traffic_seed=traffic_seed,load_condition=args.load_condition,load_location=profile['location'],load_factor=profile['factor'],load_spread=profile['spread'],pattern_seed=profile['pattern_seed'],ipt_scale=args.ipt_scale)
                write_json(result/'instance.json',identity)
                metrics=compute_metrics_for_trace(result/'sim_trace.csv')
                write_json(result/'metrics.json',{**metrics,**identity})
                print(f'{algorithm} W={workload} run={run} emitted={metrics["emitted"]} complete={metrics["completed"]} evaluations={search["fitness_evaluations"]}',flush=True)
    verify_yafs()
    print(f'Finished: {args.output.resolve()} (YAFS hashes unchanged)')


if __name__=='__main__':main()
