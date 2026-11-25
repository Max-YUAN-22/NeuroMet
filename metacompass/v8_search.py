"""Materialize exhaustive search cohorts and execute measured v8 trials on Slurm."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ARMS=("direct","jepa","tahoe")
ARCH={
    "width":[128,192,256,384,512,768],"latents":[64,128,256,512,1024],"blocks":[2,4,6,8,12],
    "heads":[4,6,8,12,16],"ffn_ratio":[2,4,8],"projection":[96,192,384,768],"dropout":[0,.05,.1,.2],
    "rank":[4,8,16,32,64],"gain":[1,2,4],"layers":[2,4,6,8,12],
    "lora_targets":["qv","attention","attention-ffn"],
}
TRAIN={
    "lr":[1e-5,3e-5,1e-4,3.5e-4,7e-4,1e-3],"lora_lr":[1e-5,3e-5,1.05e-4,3e-4,1e-3],
    "batch":[8,16,24,32,48,64],"accumulation":[1,2,4,8],"weight_decay":[0,.001,.01,.05,.1],
    "warmup_ratio":[0,.03,.05,.1],"targets":[128,192,256,384,512,1024],
    "scheduler":["cosine","linear","constant"],"gradient_clip":[.5,1,2,5],
    "teacher_updates":[400,800,1600,3200],
    "teacher_policy":[["frozen",.99],["online-ema",.95],["online-ema",.99],["online-ema",.999]],
    "jepa_weight":[0,.01,.05,.1,.25,.5,1,2],
    "weighting":["fixed","gradnorm","uncertainty"],
    "sampling":["natural","task-balanced","dataset-balanced"],
    "task_weights":[{},{"abundance":2},{"protein":2},{"dependency":2},{"drug":2}],
    "target_weights":[{},{"abundance":2},{"protein":2},{"dependency":2},{"drug":2}],
    "panel_weights":[{},{"ProCan":2,"CCLE_TMT":2},{"PRISM":2},{"CCLE__abundance":2}],
}
DEFAULT={
    "width":192,"latents":128,"blocks":4,"heads":6,"ffn_ratio":4,"projection":96,"dropout":0,
    "rank":8,"gain":2,"layers":2,"lora_targets":"qv","lr":.00035,"lora_lr":.000105,
    "batch":8,"accumulation":1,"weight_decay":.01,"warmup_ratio":.03,"targets":192,
    "scheduler":"cosine","gradient_clip":2,"teacher_updates":800,"teacher_policy":["frozen",.99],
    "jepa_weight":.35,"weighting":"fixed","sampling":"task-balanced","task_weights":{},
    "target_weights":{},"panel_weights":{},
}
OPTIONS=("accumulation","weight_decay","lora_lr","warmup_ratio","scheduler","gradient_clip",
         "jepa_weight","weighting","task_weights","sampling","panel_weights","target_weights")
ARCH_TRANSFER=("width","latents","heads","blocks","ffn_ratio","dropout")


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()[:20]


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def grid(dimensions):
    return (dict(zip(dimensions,choice,strict=True)) for choice in product(*dimensions.values()))


def compatible(c):
    return (c["width"]%c["heads"]==0 and c["projection"]<=768 and
            1<=c["layers"]<=12 and c["rank"]>0 and min(c["batch"],c["targets"],c["blocks"])>0)


def config_for(arm,overrides):
    c=DEFAULT|overrides
    if "width" in overrides and "heads" not in overrides:
        c["heads"]={128:4,192:6,256:8,384:12,512:16,768:16}[c["width"]]
    if arm=="direct":
        c.update({"latents":64,"teacher_updates":0,"teacher_policy":["frozen",.99],"jepa_weight":0})
    elif c["jepa_weight"]==0:
        c.update({"teacher_updates":0,"teacher_policy":["frozen",.99]})
    return c


def make_plan(updates=5600):
    trials,incompatible={},{}
    for arm in ARMS:
        capacity={"width":[192,384,512],"blocks":[4,6]}
        capacity.update({"ffn_ratio":[2,4,8]} if arm=="direct" else {"latents":[128,256,512]})
        phases={
            "core-capacity":grid(capacity),
            "core-optimizer":grid({"lr":[.0001,.00035,.0007],"lora_lr":[.00003,.000105],
                                  "weight_decay":[.01,.05],"scheduler":["cosine","linear"]}),
            "core-adapters":grid({"width":[192,384],"layers":[2,6],"rank":[8,32],
                                  "lora_targets":ARCH["lora_targets"]}),
            "extended-capacity":grid({"width":ARCH["width"],"latents":[64] if arm=="direct" else ARCH["latents"],
                                      "blocks":ARCH["blocks"]}),
            "extended-attention":grid({"width":ARCH["width"],"heads":ARCH["heads"],
                                       "projection":ARCH["projection"]}),
        }
        phase=ARCH|TRAIN
        phases["axis-sensitivity"]=({key:v} for key,values in phase.items() for v in values)
        for tier,variations in phases.items():
            for overrides in variations:
                conf=config_for(arm,overrides)
                record={"arm":arm,"configuration":conf,"seed":3019,"updates":updates,"split":"inner"}
                key=identity(record)
                dest=trials if compatible(conf) else incompatible
                if key not in dest:
                    dest[key]=dict(record,id=key,grids=[])
                if tier not in dest[key]["grids"]:
                    dest[key]["grids"].append(tier)
    pairs=sum(w%h==0 for w,h in product(ARCH["width"],ARCH["heads"]))
    arch_factor=pairs*math.prod(len(v) for k,v in ARCH.items() if k not in {"width","heads","latents"})
    optimizer_factor=math.prod(len(v) for k,v in TRAIN.items() if k not in {"teacher_updates","teacher_policy","jepa_weight"})
    teacher_factor=1+(len(TRAIN["jepa_weight"])-1)*len(TRAIN["teacher_updates"])*len(TRAIN["teacher_policy"])
    lattice={"architecture":{"direct":arch_factor,"jepa":arch_factor*len(ARCH["latents"]),
                              "tahoe":arch_factor*len(ARCH["latents"])},
             "optimizer":{"direct":optimizer_factor,"jepa":optimizer_factor*teacher_factor,
                          "tahoe":optimizer_factor*teacher_factor}}
    expanded={a:lattice["architecture"][a]*lattice["optimizer"][a] for a in ARMS}
    counts={a:sum(t["arm"]==a and any(k.startswith("core-") for k in t["grids"]) for t in trials.values()) for a in ARMS}
    return {"version":"v8-search-v1","gpu_reference_profiles_s":13.7,"fixed_eval_seed":3019,
            "inner_split":"v8-hpo-inner-v1","axes":{"architecture":ARCH,"training":TRAIN},
            "full_joint_compatible_counts":expanded,"factored_counts":lattice,
            "core_counts":counts,"core_reference_gpu_hours":sum(counts.values())*updates*8/(13.7*3600),
            "gpu_hours_note":"Reference student compute only at batch 8 and d=192; excludes validation, teacher and Tahoe pretraining. Larger models must be measured.",
            "full_joint_materialization":"Core and extended batches are enumerated below. Other compatible counterparts remain unenumerated in the factored joint space.",
            "trials":list(trials.values()),"rejected_by_compatibility":list(incompatible.values())}


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def argv(c,keys):
    flags={"projection":"context-projection","rank":"lora-rank","gain":"lora-gain",
           "layers":"adapt-layers","lora_targets":"lora-targets"}
    return [str(item) for k in keys for item in ("--"+flags.get(k,k.replace("_","-")),c[k])]


def call(module,args,log,timeout=None):
    with log.open("a") as out:
        res=subprocess.run([sys.executable,"-u","-m",module,*map(str,args)],stdout=out,
                           stderr=subprocess.STDOUT,timeout=timeout,check=False)
    return res.returncode


def training_step(path):
    obj=read(path/"learning.json",{})
    return (obj.get("student") or [{}])[-1].get("step",0)


def interactions(complete):
    pairs=(("width","latents"),("width","blocks"),("width","ffn_ratio"),
           ("lr","weight_decay"),("lr","lora_lr"),("layers","rank"),("width","rank"))
    result=[]
    for arm in ARMS:
        for a,b in pairs:
            grouped={}
            for row in complete:
                if row["arm"]!=arm:
                    continue
                c=row["configuration"]
                if "width" in {a,b} and c["heads"]!=config_for(arm,{"width":c["width"]})["heads"]:
                    continue
                ignored={a,b,"heads"} if "width" in {a,b} else {a,b}
                fixed=identity([row["seed"],{k:v for k,v in c.items() if k not in ignored}])
                grouped.setdefault(fixed,{})[c[a],c[b]]=row
            for fixed,cells in grouped.items():
                ev1=sorted({v[0] for v in cells})
                ev2=sorted({v[1] for v in cells})
                for low_a,high_a in combinations(ev1,2):
                    for low_b,high_b in combinations(ev2,2):
                        corner=[cells.get(k) for k in product((low_a,high_a),(low_b,high_b))]
                        if any(row is None for row in corner):
                            continue
                        scores=[r["terminal_scores"] for r in corner]
                        tasks=set.intersection(*(set(row) for row in scores))
                        result.append({"arm":arm,"fixed_id":fixed,"axis_a":a,"axis_b":b,
                                       "a":[low_a,high_a],"b":[low_b,high_b],
                                       "trials":[r["id"] for r in corner],
                                       "interaction":{k:scores[3][k]-scores[2][k]-scores[1][k]+scores[0][k]
                                                      for k in sorted(tasks)}})
    return result


def profile_anchors(stage,root):
    path=root/"profiles"
    profiles=[(192,128,6,96,8,2,"qv",8),
              (384,256,12,384,16,6,"attention",8),
              (384,256,12,384,16,6,"attention",16),
              (384,256,12,384,32,8,"attention-ffn",8),
              (512,512,16,384,16,6,"attention-ffn",8),
              (768,1024,16,768,32,12,"attention-ffn",8)]
    for values in profiles:
        width,latents,heads,projection,rank,layers,scope,batch=values
        name=f"d{width}-t{latents}-p{projection}-r{rank}-l{layers}-{scope}-b{batch}"
        with lock(path/f"{name}.lock") as acquired:
            out=path/f"{name}.json"
            failure=path/f"{name}-failed.json"
            if not acquired or out.is_file() or failure.is_file():
                continue
            log=path/f"{name}.log"
            code=call("metacompass.v8_profile",["--prepared",stage/"prepared","--gem",stage/"gem",
                "--weights",stage/"weights","--added",stage/"expanded-inputs"/"assays","--out",out,
                "--width",width,"--latents",latents,"--heads",heads,"--projection",projection,
                "--rank",rank,"--layers",layers,"--lora-targets",scope,"--batches",batch,"--repeats",2],log)
            if code:
                reason=log.read_text(errors="replace")[-2500:]
                write(failure,{"name":name,"state":"oom" if "out of memory" in reason.lower() else "failed",
                               "reason":reason})


def run_trial(stage,root,trial,deadline):
    if (root/"PAUSED").exists():
        return False
    key=trial["id"]
    directory=root/"trials"/key
    with lock(directory/"lock") as acquired:
        if not acquired or (root/"PAUSED").exists():
            return False
        status=directory/"status.json"
        previous=read(status,{})
        if previous.get("state") in {"complete","oom","incompatible","failed"}:
            return False
        c=trial["configuration"]
        weights=stage/"weights"
        data=stage/"expanded-inputs"/"assays"
        out=directory/"student"
        used=time.monotonic()
        entry=dict(trial,job_id=os.environ.get("SLURM_JOB_ID"),state="running",
                   attempts=previous.get("attempts",0)+1)
        write(status,entry)
        kwargs={}
        reason=None
        try:
            if trial["arm"]=="tahoe":
                source=stage/"search-inputs"/"tahoe"
                transfer={k:c[k] for k in ARCH_TRANSFER}
                prekey=identity([transfer,trial["seed"],(source/"SHA256SUMS").read_text()])
                pre=root/"pretrained"/prekey
                with lock(pre/"lock") as available:
                    if not available:
                        write(status,dict(entry,state="waiting-for-shared-pretraining"))
                        return False
                    history=read(pre/"learning.json",{}).get("history",[{}])
                    if history[-1].get("step")!=3200:
                        remaining=max(1,deadline-time.monotonic())
                        code=call("metacompass.v8_tahoe_matched",["train","--input",source/"conditions.npz",
                                  "--out",pre,"--device","cuda","--updates",3200,"--seed",trial["seed"],
                                  "--batch",8,*argv(transfer,ARCH_TRANSFER)],pre/"train.log",remaining)
                        if code:
                            reason=(pre/"train.log").read_text(errors="replace")[-4000:]
                            raise RuntimeError(reason)
                    receipt=read(pre/"learning.json")
                    entry["perturbation_pretraining"]={"id":prekey,
                        "gpu_hours":receipt["history"][-1]["elapsed_seconds"]/3600,
                        "metrics":receipt["history"][-1]["held_cell_line_response"]}
                kwargs={"--initialize":pre/"perturbation.pt"}
            options={k:c[k] for k in OPTIONS}
            options.update({"teacher_strategy":c["teacher_policy"][0],"ema_decay":c["teacher_policy"][1],
                            "timing_updates":8,"task_checkpoints":True})
            file=directory/"options.json"
            write(file,options)
            schedule=trial["updates"]
            remaining=max(1,deadline-time.monotonic())
            code=call("metacompass.v8_train",[
                "--prepared",stage/"prepared","--gem",stage/"gem","--added",data,"--inline-weights",weights,
                "--out",out,"--mode","direct" if trial["arm"]=="direct" else "jepa","--resume","--matched-sampling",
                "--split",trial["split"],"--device","cuda","--eval-seed",3019,"--seed",trial["seed"],
                "--optimization",file,"--updates",schedule,"--schedule-updates",schedule,
                "--eval-every",schedule if trial["split"]=="outer" else 400,
                "--eval-targets",128,*(["--reserved-transfer"] if trial["split"]=="outer" else []),
                *argv(c,(*ARCH,"lr","batch","targets","teacher_updates")),
                *[v for pair in kwargs.items() for v in pair]],directory/"train.log",remaining)
            current=training_step(out)
            if code or current!=schedule:
                reason=(directory/"train.log").read_text(errors="replace")[-4000:]
                raise RuntimeError(reason)
            phase="complete"
        except subprocess.TimeoutExpired:
            phase="paused"
            reason="Worker walltime allocation ended; resume from the last saved optimizer checkpoint."
        except (RuntimeError,OSError) as exc:
            reason=reason or str(exc)
            low=reason.lower()
            if any(p in low for p in ("cuda out of memory","outofmemoryerror","cuda error: out of memory")):
                phase="oom"
            elif any(p in low for p in ("does not expose all requested","invalid attention configuration","no available kernel")):
                phase="incompatible"
            else:
                phase="failed"
        write(status,dict(entry,state=phase,reason=reason,
                          saved_updates=training_step(out),allocation_hours=(time.monotonic()-used)/3600+
                          previous.get("allocation_hours",0.)))
        return True


def leaderboard(root):
    plan=read(root/"plan.json")
    rows=[]
    for t in plan["trials"]+plan["rejected_by_compatibility"]:
        directory=root/"trials"/t["id"]
        log=read(directory/"student"/"learning.json",{})
        record=read(directory/"status.json",{"state":"pending" if compatible(t["configuration"]) else "incompatible"})
        row=t|{"status":record,"completed_updates":training_step(directory/"student"),
               "model_parameters":log.get("parameters",{}),"best_by_task":log.get("best_tasks",{}),
               "best_checkpoint":str(directory/"student"/"best-student.pt") if log else None,
               "reserved_transfer":read(directory/"student"/"transfer.json")}
        curve=log.get("student",[])
        if curve:
            last=curve[-1]
            row.update({"terminal_scores":last["validation_macro"],"gpu_hours":last.get("gpu_hours"),
                        "peak_mib":max(e.get("model_cuda_peak_mib") or 0 for e in curve),
                        "samples_per_second":last.get("batch_pipeline_profiles_per_second"),
                        "sample_exposure":{k:last.get(k) for k in ("rna_profiles","observed_target_labels","unique_donors")},
                        "learning_curve":str(directory/"student"/"learning.json"),
                        "budget_points":[{"updates":e["step"],"gpu_hours":e.get("gpu_hours"),
                                          "rna_profiles":e.get("rna_profiles"),"scores":e["validation_macro"]}
                                         for e in curve]})
            pretraining=record.get("perturbation_pretraining",{}).get("gpu_hours",0.)
            if last.get("gpu_hours") is not None:
                row["standalone_gpu_hours"]=last["gpu_hours"]+pretraining
        rows.append(row)
    complete=[r for r in rows if r["status"]["state"]=="complete" and r["completed_updates"]==r["updates"]]
    tasks=sorted({s for r in complete for s in r["terminal_scores"]})
    best={t:sorted(({"id":r["id"],"arm":r["arm"],**r["best_by_task"][t]} for r in complete
                    if t in r["best_by_task"]),key=lambda item:-item["score"]) for t in tasks}
    comparable=[r for r in complete if r.get("standalone_gpu_hours") is not None and set(r["terminal_scores"])==set(tasks)]
    def dominates(a,b):
        av=[a["terminal_scores"][t] for t in tasks]+[-a["standalone_gpu_hours"]]
        bv=[b["terminal_scores"][t] for t in tasks]+[-b["standalone_gpu_hours"]]
        return all(x>=y for x,y in zip(av,bv,strict=True)) and any(x>y for x,y in zip(av,bv,strict=True))
    pareto=[a["id"] for a in comparable if not any(dominates(b,a) for b in comparable if a is not b)]
    compute={}
    for budget in (.5,1.,2.,4.,8.):
        candidates=[(r,p) for r in complete for p in r["budget_points"]
                    if p["gpu_hours"] is not None and p["gpu_hours"]<=budget]
        compute[str(budget)]={task:{arm:sorted(({"id":r["id"],"score":p["scores"][task],
                        "gpu_hours":p["gpu_hours"],"updates":p["updates"],"rna_profiles":p["rna_profiles"]}
                       for r,p in candidates if r["arm"]==arm and task in p["scores"]),
                       key=lambda item:-item["score"])[:5] for arm in ARMS} for task in tasks}
    scaling=[{"id":r["id"],"arm":r["arm"],"width":r["configuration"]["width"],
              "latents":r["configuration"]["latents"],"blocks":r["configuration"]["blocks"],
              "active_parameters":r["model_parameters"].get("student_trainable"),
              "gpu_hours":r["gpu_hours"],"metrics":r["terminal_scores"]} for r in complete]
    matched_capacity=[]
    for anchor in (r for r in scaling if r["arm"]=="direct" and r["active_parameters"]):
        matches={"direct":anchor["id"]}
        for arm in ("jepa","tahoe"):
            candidates=[r for r in scaling if r["arm"]==arm and r["active_parameters"] and
                       abs(r["active_parameters"]/anchor["active_parameters"]-1)<=.10]
            if candidates:
                matches[arm]=min(candidates,key=lambda r:abs(r["active_parameters"]-anchor["active_parameters"]))["id"]
        if len(matches)==3:
            matched_capacity.append(matches)
    sensitivity={}
    for arm in ARMS:
        arm_trials=[r for r in complete if r["arm"]==arm and "axis-sensitivity" in r["grids"]]
        anchor=config_for(arm,{})
        sensitivity[arm]={}
        for key in ARCH|TRAIN:
            varied={key,"heads"} if key=="width" else {key}
            neighbors=[r for r in arm_trials if all(r["configuration"][other]==anchor[other]
                       for other in anchor if other not in varied)]
            if neighbors:
                sensitivity[arm][key]=[{"id":r["id"],"value":r["configuration"][key],
                                        "metrics":r["terminal_scores"]} for r in neighbors]
    write(root/"leaderboard.json",{"counts":{s:sum(r["status"]["state"]==s for r in rows)
          for s in sorted({r["status"]["state"] for r in rows})},
          "task_rankings":best,"pareto_full_budget":pareto,"student_compute_matched":compute,
          "active_parameter_matched":matched_capacity,"scaling":scaling,"axis_sensitivity":sensitivity,
          "factorial_interactions":interactions(complete),"trials":rows})
    return rows


def repeat_plan(source,root,n,budget):
    leaderboard(source)
    report=read(source/"leaderboard.json")
    records={row["id"]:row for row in report["trials"]}
    if any(any(t.startswith("core-") for t in r["grids"]) and
           r["status"]["state"] not in {"complete","oom","incompatible","failed"} for r in records.values()):
        raise ValueError("Finish the core grid before locking finalists")
    selected=set()
    for ranks in report["task_rankings"].values():
        for arm in ARMS:
            item=next((x for x in ranks if x["arm"]==arm),None)
            if item:
                selected.add(item["id"])
    if not selected or any(not any(records[k]["arm"]==a for k in selected) for a in ARMS):
        raise ValueError("Repeat selection requires completed full-budget results for every arm")
    trials=[]
    for selected_id in sorted(selected):
        final=records[selected_id]
        for seed in (5773,6317,9013,17417,23333)[:n]:
            trial={"arm":final["arm"],"configuration":final["configuration"],"seed":seed,
                   "updates":budget,"split":"outer","parent":selected_id}
            trials.append(dict(trial,id=identity(trial),grids=["core-repeat"]))
    plan={"version":"v8-repetition-v1","trials":trials,"rejected_by_compatibility":[],
          "fixed_eval_seed":3019,"selection":"Per-task leaders in completed inner-fold trials"}
    existing=read(root/"plan.json")
    if existing and existing!=plan:
        raise ValueError("A different finalist plan is already locked")
    write(root/"plan.json",plan)
    print(len(trials),"locked repetitions on the outer development split")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["plan","worker","report","pending","finalists"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",type=Path)
    p.add_argument("--minutes",type=int,default=660)
    p.add_argument("--scope",choices=["core","all"],default="core")
    p.add_argument("--budget",type=int,default=5600)
    p.add_argument("--source",type=Path)
    p.add_argument("--repeat-count",choices=(3,4,5),type=int,default=3)
    args=p.parse_args()
    if args.action=="plan":
        if args.budget<1:
            p.error("Training budget must be a positive number of updates")
        plan=make_plan(args.budget)
        existing=read(args.root/"plan.json")
        if existing and existing!=plan:
            raise SystemExit("Refusing to overwrite a different search plan")
        write(args.root/"plan.json",plan)
        print(json.dumps({k:v for k,v in plan.items() if k not in {"trials","rejected_by_compatibility","axes"}},indent=2))
    elif args.action=="report":
        rows=leaderboard(args.root)
        print(len(rows),"planned trials recorded")
    elif args.action=="finalists":
        if args.source is None:
            p.error("Finalist planning requires a completed inner-search root")
        repeat_plan(args.source,args.root,args.repeat_count,args.budget)
    elif args.action=="pending":
        plan=read(args.root/"plan.json")
        done={"complete","oom","failed","incompatible"}
        active=[t for t in plan["trials"] if any(x.startswith("core-") for x in t["grids"])]
        print(sum(read(args.root/"trials"/t["id"]/"status.json",{}).get("state") not in done for t in active))
    else:
        if args.stage is None:
            p.error("Worker requires its private stage")
        paused=args.root/"PAUSED"
        if paused.exists():
            print("HPO paused before acquiring a trial")
            return
        deadline=time.monotonic()+args.minutes*60
        plan=read(args.root/"plan.json")
        profile_anchors(args.stage,args.root)
        arms=os.environ.get("V8_SEARCH_ARM_ORDER",",".join(ARMS)).split(",")
        # Round-robin priorities give each family early access to the same budget.
        candidates=[iter([t for t in plan["trials"] if t["arm"]==arm and
                      (args.scope=="all" or any(x.startswith("core-") for x in t["grids"]))]) for arm in arms]
        from itertools import zip_longest
        for group in zip_longest(*candidates):
            for trial in group:
                if paused.exists() or time.monotonic()>deadline-900:
                    break
                if trial is not None:
                    run_trial(args.stage,args.root,trial,deadline)
            if paused.exists() or time.monotonic()>deadline-900:
                break
        with lock(args.root/"report.lock") as acquired:
            if acquired:
                leaderboard(args.root)


if __name__=="__main__":
    main()
