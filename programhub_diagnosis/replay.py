"""Replay the registered fit-monitor checkpoints and audit OOF checkpoint lineage."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits

from course_benchmark.inputs import HEADS, NEURAL, check_axes, read_npz
from course_benchmark.run import write_table
from data_pipeline.download import file_digest
from metacompass.metabolic_program_data import ProgramData
from metacompass.metabolic_program_train import (
    Settings, anchor_outputs, build_model, donor_digest, masked_objective, predict_batch, predict_panel,
)
from programhub_diagnosis.archived import MODELS, describe, parser

RUNS = {
    "ProgramHub Direct": ("programhub", "met"),
    "ProgramHub Multi-task": ("programhub", "multi"),
    "OmniPLE": ("omniple", "met"),
}
GROUPS = dict(zip(MODELS, ("residual","diagnostics","published-omniple"),strict=True))
CPU = torch.device("cpu")
V100_DATA_SHA = "ce63e71291d01891efbfc0fda5c3afbdcbd147145ca4a57ee36b9e20360b0ba5"


def directory(root, model):
    arch, regime = RUNS[model]
    return root/"sicc/runs"/f"{arch}-metabolic-program-full-3019-full"/regime/"posttrain"


def snapshot(path):
    return torch.load(path,map_location=CPU,weights_only=True)


def check_data(data, contract):
    legacy = contract["sources"]["file_sha256"]["metacompass/metabolic_program_data.py"] == V100_DATA_SHA
    if ("probe_ids" not in contract["data"] or legacy) and not getattr(data,"legacy_v100_layout",False):
        raise ValueError("Checkpoint needs the archived V100 target-offset layout")
    if any(data.input_sha.get(k)!=v for k,v in contract["data"].items()) or donor_digest(data) != contract["fit_donor_sha256"]:
        raise ValueError("Checkpoint uses a different corpus or support-donor partition")


def checkpoint_graph(checkpoint):
    state=checkpoint["model"]
    row=state["program_pool.program"].numpy()
    gene=state["program_pool.gene"].numpy()
    weight=state["program_pool.log_weights"].exp().numpy()
    shape=(len(state["program_pool.identity"]),len(state["fit_mean"]))
    return sparse.csr_matrix((weight,(row,gene)),shape=shape)


def restore_v100_offsets(raw, parent_train, current_offsets, seed):
    """Recover the target IDs used before nested CV sorted eligible target IDs."""
    supported=np.flatnonzero(np.isfinite(raw[parent_train]).sum(0)>=8)
    np.random.default_rng(seed).shuffle(supported)
    slots=np.sort(current_offsets[current_offsets>=0])
    chosen=supported[current_offsets[supported]>=0]
    if len(chosen)!=len(slots) or len(np.unique(slots))!=len(slots):
        raise ValueError("Cannot recover the V100 checkpoint's seen-target axis")
    restored=np.full_like(current_offsets,-1)
    restored[chosen]=slots
    return restored


def fit_data(release,scope,gem,root):
    saved=snapshot(directory(root,"ProgramHub Direct")/"best.pt")
    data=ProgramData(release,scope,gem,"full",program_graph=checkpoint_graph(saved))
    revision=saved["contract"]["sources"]["file_sha256"]["metacompass/metabolic_program_data.py"]
    if revision != V100_DATA_SHA:
        raise ValueError("Unrecognized V100 checkpoint target-layout revision")
    if data.calibration.any() or data.encoder_dev.any():
        raise ValueError("The V100 full-arm checkpoints use neither an encoder holdout nor calibration split")
    parent=data.support|data.monitor
    for panel in data.assays.values():
        if not (panel.anonymous_ids>=0).any():
            continue
        panel.anonymous_ids=restore_v100_offsets(panel.raw,parent[panel.rows],panel.anonymous_ids,
                                  data.contract["evaluation_seed"]+sum(map(ord,panel.label)))
    data.legacy_v100_layout=True
    return data


def build(data, checkpoint):
    c = checkpoint["contract"]
    check_data(data,c)
    model = build_model(data,Settings(**c["settings"]),c["arch"],c["regime"],CPU)
    recorded=checkpoint_graph(checkpoint)
    if not np.array_equal(data.edges.indices,recorded.indices) or not np.array_equal(data.edges.indptr,recorded.indptr):
        raise ValueError("Target descriptor program memberships differ from the checkpoint")
    model.load_state_dict(checkpoint["model"],strict=True)
    if not (np.array_equal(model.fit_mean.numpy(),data.mean) and np.array_equal(model.fit_std.numpy(),data.std)):
        raise ValueError("Checkpoint RNA normalization moments differ")
    return model.eval()


def lineage(pre, post, pre_path):
    a,b=pre["contract"],post["contract"]
    if a["stage"] != "pretrain" or b["stage"] != "posttrain" or b["init"]!=file_digest(pre_path):
        raise ValueError("Post-train initializer does not match the pretraining checkpoint byte hash")
    for key in ("data","fit_donor_sha256","arm","nested","arch"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Stage succession differs at {key}")
    return {"pretrain_step":pre["step"],"posttrain_step":post["step"],"initializer_matches":True,
            "posttrain_file_sha256":None}


def drift(net, pre, post):
    groups = defaultdict(lambda: [0,0,0.,0.])
    for name,p in net.named_parameters():
        module = name.split(".")[0]
        before, after = pre["model"][name].double(), post["model"][name].double()
        delta = after-before
        entry=groups[module]
        entry[0]+=p.numel()
        entry[1]+=int(torch.count_nonzero(delta))
        entry[2]+=float(delta.square().sum())
        entry[3]+=float(before.square().sum())
    return [{"module":k,"parameters":v[0],"changed_values":v[1],
             "delta_rms":np.sqrt(v[2]/v[0]),"relative_l2_change":np.sqrt(v[2]/v[3]) if v[3] else None}
            for k,v in sorted(groups.items())]


@torch.inference_mode()
def representation(data, model, prior, train_rows):
    x,mask=data.rna(train_rows,CPU)
    a,b=prior.encode(x,mask,group="met"),model.encode(x,mask,group="met")
    out={}
    for name, before, after in (("program_and_register_tokens",a.hub,b.hub),
                                ("continuous_skip",a.global_rank,b.global_rank),("gene_tokens",a.genes,b.genes)):
        first,second=before.flatten(1).double(),after.flatten(1).double()
        out[name]={"paired_cosine":float(torch.nn.functional.cosine_similarity(first,second,dim=-1).mean()),
                   "relative_l2_change":float(torch.linalg.norm(second-first)/torch.linalg.norm(first))}
    return out


def sanity(data, checkpoint, out):
    if (out/"tiny_batch.json").is_file():
        return
    # Use the real model and real finite fit labels with the existing 8-profile, 16-target setup.
    model=build(data,checkpoint)
    panel=max(data.by_task["abundance"],key=lambda p:len(p.fit))
    rows=panel.fit[:8]
    cols=panel.eligible[np.isfinite(panel.y[np.ix_(rows,panel.eligible)]).sum(0)>=4][:16]
    y=panel.y[np.ix_(rows,cols)]
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    history=[]
    for step in range(100):
        opt.zero_grad(set_to_none=True)
        output=predict_batch(model,data,panel,rows,cols,CPU)["absolute"]
        loss,point,_=masked_objective(output,torch.as_tensor(y),torch.ones(len(rows)),0.)
        loss.backward()
        opt.step()
        history.append(float(point))
    tests={"start_huber":history[0],"last_huber":history[-1],"steps":100,"panel":panel.label,
           "donors":len(set(data.donor[panel.rows[rows]])),"targets":len(cols),"finite_labels":int(np.isfinite(y).sum()),
           "pass":history[-1]<.8*history[0]}
    (out/"tiny_batch.json").write_text(json.dumps(tests,indent=2)+"\n")
    write_table(out/"tiny_batch_curve.tsv",[{"step":i+1,"huber":v} for i,v in enumerate(history)])
    if not tests["pass"]:
        raise RuntimeError("The real tiny-batch fit failed to learn the available labels")


def sampled_batches(data, path, steps):
    """Validate logged row and target coordinates against the frozen support."""
    index={p.label:{int(row):i for i,row in enumerate(p.rows)} for p in data.assays.values()}
    offset=0
    with path.open() as stream:
        for line in stream:
            if offset==steps:
                break
            item=json.loads(line)
            if int(item["step"])!=offset:
                raise ValueError(f"Missing or repeated optimizer update in {path}")
            offset+=1
            label=item["panel"]
            panel=data.assays[label]
            rows=np.array([index[label][k] for k in item["profile_rows"]])
            cols=np.array(item["targets"])
            if (not data.support[panel.rows[rows]].all() or len(set(rows))!=len(rows)
                    or len(set(data.donor[panel.rows[rows]]))!=len(rows)
                    or len(set(cols))!=len(cols) or (cols<0).any() or (cols>=panel.raw.shape[1]).any()):
                raise ValueError("Invalid training profile, target or donor coordinate")
            valid=np.isfinite(panel.y[np.ix_(rows,cols)])
            if valid.sum()!=item["observed_labels"]:
                raise ValueError("Logged finite label counts differ")
            yield panel,rows,cols,valid
    if offset!=steps:
        raise ValueError(f"Sampling archive ends before checkpoint step {steps}")


def exposure(data, path, fields, steps):
    # Recorded tapes can predate the current sampler. Audit the source coordinates.
    selected=set(data.contract["metabolism_development_panels"])
    records=defaultdict(lambda:defaultdict(lambda:[set(),0,0,0]))
    for p,rows,cols,valid in sampled_batches(data,path,steps):
        if p.label not in selected:
            continue
        for i,col in enumerate(cols):
            r=records[p.label][int(col)]
            use=valid[:,i]
            r[0].update(data.donor[p.rows[rows[use]]])
            r[1]+=int(use.sum())
            r[2]+=1
            r[3]+=len(rows)
    result=[]
    for label in sorted(selected):
        p=data.assays[label]
        for col in np.union1d(np.union1d(p.eligible,p.probes),np.array(list(records[label]),dtype=int)):
            eligible = np.isfinite(p.raw[p.fit,col])
            seen, count, visits, slots=records[label][int(col)]
            result.append({**fields,"panel":label,"target":int(col),"through_step":steps,
                           "evaluation_probe":bool(col in p.probes),
                           "fit_labeled_donors":len(set(data.donor[p.rows[p.fit[eligible]]])),
                           "fit_finite_labels":int(eligible.sum()),"exposed_donors":len(seen),
                           "exposed_finite_labels":count,"target_sampled_updates":visits,
                           "profile_slots_when_target_sampled":slots})
    return result


def curves(directory, model, columns):
    out=[]
    log=json.loads((directory/"learning.json").read_text())["history"]
    for saved in log:
        losses=defaultdict(list)
        for name in columns:
            path=directory/"predictions/monitor"/f"{saved['step']:06d}-{name}.npz"
            if not path.is_file():
                continue
            score=read_npz(path)
            mask=np.isfinite(score["truth"]) & np.isfinite(score["predicted"])
            delta=np.where(mask,np.abs(score["truth"]-score["predicted"]),0.)
            val=np.where(delta<1,.5*delta**2,delta-.5)
            use=mask.sum(0)>=8
            if use.any():
                losses[columns[name]].append(float(np.mean(val[:,use].sum(0)/mask[:,use].sum(0))))
        monitor=saved["monitor"]["selection"]
        out.append({"model":model,"step":saved["step"],"train_huber":saved["train_huber"],
                    "monitor_metabolite":monitor["metabolite"],"monitor_lipid":monitor["lipid"],
                    "monitor_huber_metabolite":np.mean(losses["abundance"]) if losses["abundance"] else None,
                    "monitor_huber_lipid":np.mean(losses["lipid"]) if losses["lipid"] else None})
    return out


def fit_monitor(data, root, private, out):
    panels={name:data.assays[name] for name in data.contract["metabolism_development_panels"]}
    results, training_curves, exposed, weights, receipts = [], [], [], [], []
    reproduced=[]
    outcomes={}
    for label,p in panels.items():
        combined=np.r_[p.fit,p.monitor]
        z,center,sd,setting=anchor_outputs(data,p,p.fit,combined,p.probes)
        np.testing.assert_allclose(center,p.centers[p.probes],rtol=2e-6,atol=1e-6)
        np.testing.assert_allclose(sd,p.spreads[p.probes],rtol=2e-6,atol=1e-6)
        outcomes[label]={"Ridge":z}
    for model_name in MODELS:
        path=directory(root,model_name)
        p0=path.parents[1]/"pretrain/best.pt"
        pre,post=snapshot(p0),snapshot(path/"best.pt")
        source=lineage(pre,post,p0)
        model=build(data,post)
        initial=build(data,pre)
        c=post["contract"]
        settings=Settings(**c["settings"])
        source.update(model=model_name, parameters=sum(p.numel() for p in model.parameters()),
                      posttrain_file_sha256=file_digest(path/"best.pt"),
                      source_code_hashes=c["sources"]["file_sha256"],
                      representation_drift=representation(data,model,initial,data.rows[:16]))
        receipts.append(source)
        if model_name=="ProgramHub Direct":
            sanity(data,pre,out)
        weights.extend({"model":model_name,**r} for r in drift(model,pre,post))
        exposed.extend(exposure(data,path/"sampling.jsonl",{"model":model_name,"scope":"fit_monitor"},post["step"]))
        training_curves.extend(curves(path,model_name,{k:v.task for k,v in panels.items()}))
        for label,p in panels.items():
            combined=np.r_[p.fit,p.monitor]
            with torch.inference_mode():
                z=predict_panel(model,data,p,combined,p.probes,settings,CPU,"absolute")
            outcomes[label][model_name]=z
            recorded=read_npz(path/"predictions/monitor"/f"{post['step']:06d}-{label}.npz")
            check_axes(recorded,profile_row=p.rows[p.monitor],donor=data.donor[p.rows[p.monitor]],target=p.probes)
            np.testing.assert_array_equal(recorded["truth"],p.y[np.ix_(p.monitor,p.probes)])
            delta=z[len(p.fit):]-recorded["predicted"]
            if label=="FUSCC__abundance":
                original=p.anonymous_ids.copy()
                chosen=original>=0
                sorted_layout=original.copy()
                sorted_layout[chosen]=np.sort(original[chosen])
                try:
                    p.anonymous_ids[:]=sorted_layout
                    with torch.inference_mode():
                        wrong=predict_panel(model,data,p,p.monitor,p.probes,settings,CPU,"absolute")
                finally:
                    p.anonymous_ids[:]=original
                reproduced.append({"model":model_name,"panel":label,"target_offsets_changed":int((original!=sorted_layout).sum()),
                                   "sorted_layout_rmse":float(np.sqrt(np.mean((wrong-recorded["predicted"])**2))),
                                   "restored_layout_rmse":float(np.sqrt(np.mean(delta**2)))})
            results.append({"model":model_name,"panel":label,"same_truth_and_axes":True,
                            "std_scale_replay_rmse":float(np.sqrt(np.mean(delta**2))),
                            "max_abs_replay_difference":float(np.max(np.abs(delta)))})
        print("Replayed",model_name,flush=True)
    for label,pred in outcomes.items():
        p=panels[label]
        np.savez_compressed(private/f"fit-monitor-{label}.npz",rows=p.rows[np.r_[p.fit,p.monitor]],
                            targets=p.probes,**pred)
    (out/"fit_monitor_checkpoints.json").write_text(json.dumps(receipts,indent=2)+"\n")
    write_table(out/"fit_monitor_replay.tsv",results)
    write_table(out/"offset_order_reproducer.tsv",reproduced)
    write_table(out/"archived_learning_curves.tsv",training_curves)
    write_table(out/"weight_changes.tsv",weights)
    write_table(out/"fit_monitor_sampling.tsv.gz",exposed)


def nested_audit(release,scope,gem,root,private,out):
    checks, exposures, spot_checks = [], [], []
    for fold in range(3):
        for arm in range(2):
            template=snapshot(private/"residual"/f"{fold}:2:3019:3019:met:metabolic-program-full/{arm}/posttrain/best.pt")
            options=template["contract"]
            data=ProgramData(release,scope,gem,str(arm),nested=(fold,2,arm,3019),
                             encoder_validation=options.get("encoder_validation",False),
                             program_graph=checkpoint_graph(template))
            for model,remote in GROUPS.items():
                folder,regime,_,_=NEURAL[model]
                trial=f"{fold}:2:3019:3019:{regime}:metabolic-program-full/{arm}"
                files=private/remote/trial
                p0=files/"pretrain/best.pt"
                postfile=files/"posttrain/best.pt"
                pre,post=snapshot(p0),snapshot(postfile)
                receipt=json.loads((root/folder/trial/"residual/residual.json").read_text())
                item=lineage(pre,post,p0)
                if file_digest(postfile)!=receipt["encoder_sha256"]:
                    raise ValueError(f"Export did not use the recovered post-training checkpoint: {model} {trial}")
                check_data(data,post["contract"])
                item.update(model=model,fold=fold,arm=arm,export_checkpoint_matches=True,
                            posttrain_file_sha256=receipt["encoder_sha256"])
                checks.append(item)
                if fold==0 and arm==0:
                    net=build(data,post)
                    settings=Settings(**post["contract"]["settings"])
                    for label in data.contract["metabolism_development_panels"]:
                        p=data.assays[label]
                        saved=read_npz(root/folder/trial/"residual"/f"{label}.npz")
                        check_axes(saved,rows=p.rows[p.monitor],donor=data.donor[p.rows[p.monitor]],targets=p.probes)
                        with torch.inference_mode():
                            z=predict_panel(net,data,p,p.monitor,p.probes,settings,CPU,"absolute")
                        center,spread=p.centers[p.probes],p.spreads[p.probes]
                        error = z-(saved["absolute"]-center)/spread
                        spot_checks.append({"model":model,"panel":label,"fold":fold,"arm":arm,
                                            "output_scale_replay_rmse":float(np.sqrt(np.mean(error**2)))})
                    with torch.inference_mode():
                        state=net.encode(*data.rna(p.rows[p.monitor[:4]],CPU),group="met")
                        target=data.targets(p,p.probes[:4],CPU)
                        direct=net.decode(state,**target)
                        ridge=torch.ones_like(direct["absolute"])
                        response=net.decode(state,**target,ridge=ridge)
                        torch.testing.assert_close(direct["prediction"],direct["absolute"])
                        torch.testing.assert_close(response["prediction"],ridge+response["residual"])
                exposures.extend(exposure(data,files/"posttrain/sampling.jsonl",
                                 {"model":model,"scope":"nested_oof","fold":fold,"arm":arm},post["step"]))
            print("Verified OOF lineage and tape",fold,arm,flush=True)
    write_table(out/"oof_checkpoints.tsv",checks)
    write_table(out/"oof_sampling.tsv.gz",exposures)
    write_table(out/"oof_output_replay.tsv",spot_checks)


if __name__=="__main__":
    p=parser(__doc__)
    p.add_argument("--gem",type=Path,required=True)
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--nested-audit",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(5)
    a.private.mkdir(exist_ok=True,parents=True,mode=0o700)
    with threadpool_limits(4):
        if a.nested_audit:
            nested_audit(a.release,a.scope,a.gem,a.archive,a.private,a.out)
        else:
            data=fit_data(a.release,a.scope,a.gem,a.archive)
            fit_monitor(data,a.archive,a.private,a.out)
