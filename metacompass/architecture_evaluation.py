"""Locked study-relative proteomics, with matched frozen raw and projected probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.utils.extmath import randomized_svd
from torch import nn
from torch.nn import functional as F

from data_pipeline.download import file_digest
from metacompass.architecture_search import (FAMILIES, gradient_trace, network,
                                               prepare_development_targets, setup, validation)
from metacompass.cancer_generalization import pathway_rank_inputs, vector_spearman
from metacompass.protein import seed_everything, write_json
from metacompass.reference_benchmark import prepare, require_same_panel, score
from sklearn.linear_model import Ridge
from metacompass.structured_training import module_values
from models.compass_adapter import resolve_device
from models.proteomic_transfer import masked_huber
from models.structured_interaction import normalized_membership

CORE_ROUTES = ("raw", "projected", "distilled", "fusion")
PRED_ROUTES = ("abundance", "residual", "program")


def specifications(reference, search, cfg, legacy=False):
    old = json.loads((reference/"model_runs.json").read_text())
    specs = []
    for family in FAMILIES:
        for seed in (cfg["seed"],cfg["additional_seed"]):
            for mode in (("paired",) if family=="historical" else ("paired","rna")):
                label=f"{family}_{mode}_{seed}"
                settings={**cfg["default"],"family":family,"id":"pr12","foundation":"frozen"}
                specs.append({"settings":settings,"source":"pr12","supervision":mode,"seed":seed,"id":label,
                              "path":reference/f"{label}.pt","sha256":old[label]["sha256"]})
    if not legacy:
        for source, filename in (("optimized", "selected.json"), ("foundation_control", "foundation_promotion.json")):
            for record in json.loads((search/filename).read_text()):
                s=record["settings"]
                folder=search/s["family"]/f"{s['id']}-{record['supervision']}-{record['seed']}"
                prefix = s["family"] if source == "optimized" else s["foundation"]
                label=f"{prefix}_{record['supervision']}_{record['seed']}"
                specs.append({**record,"source":source,"id":label,"path":folder/record["checkpoint"]})
    return specs


def load_spec(spec, graph, tower, studies, masks, device):
    path=spec["path"]
    if file_digest(path)!=spec["sha256"]:
        raise ValueError("Candidate checkpoint cannot be verified")
    net=network(graph,tower,studies,spec["settings"],masks,device)
    weights=torch.load(path,weights_only=True,map_location="cpu")
    (net.core if spec["source"] in {"pr10","pr12"} else net).load_state_dict(weights)
    return net.eval().requires_grad_(False)


def gene_basis(membership, channels, seed):
    if channels==1:
        return normalized_membership(membership)[...,None]
    r=torch.Generator().manual_seed(seed)
    weight=torch.randn(membership.shape[-1],channels-1,generator=r)
    # Preserve the mean plus fixed contrasts internal to annotated pathways.
    base=normalized_membership(membership)
    v=membership[...,None]*weight
    v=v-v.sum(1,keepdim=True)*base[...,None]
    return torch.cat((base[...,None],F.normalize(v,dim=1)),dim=-1)


@torch.no_grad()
def collect(net, data, device, paired, basis, batch=64, study=None):
    output={}
    for i in range(0,len(data["x"]),batch):
        d={k:v[i:i+batch] for k,v in data.items()}
        raw=net.encode(d,device)
        projected,distilled=net.features(raw)
        results={"raw":raw,"projected":projected,"distilled":distilled,"fusion":torch.cat((raw,projected),dim=-1)}
        if paired:
            a,r,p,_=net.decoder.predict_projected(projected,study)
            results["native_abundance"],results["native_residual"],results["native_program"] = a,r,p
            results["abundance"]=torch.einsum("bg,pgc->bpc",a,basis)
            results["residual"]=torch.einsum("bg,pgc->bpc",r,basis)
            results["program"]=F.pad(p[...,None], (0,0,raw.shape[1]-p.shape[1],0))
        for route,value in results.items():
            output.setdefault(route,[]).append(value.cpu())
    return {key:torch.cat(shards) for key,shards in output.items()}


def fit_projection(tokens, width, seed):
    """Only rows drawn from the declared fitting population can define the projection."""
    x=tokens.flatten(0,1).numpy()
    if x.shape[-1]<=width:
        return None
    ix=np.random.default_rng(seed).choice(len(x),min(len(x),3000),replace=False)
    chosen=x[ix]
    center=chosen.mean(0)
    _,_,right=randomized_svd(chosen-center,n_components=width,n_iter=3,random_state=seed)
    return torch.from_numpy(center),torch.from_numpy(np.ascontiguousarray(right.T))


def apply_projection(tokens, spec, width):
    if spec is not None:
        center,projection=spec
        return (tokens-center) @ projection
    return F.pad(tokens, (0,width-tokens.shape[-1]))


class ProgramProbe(nn.Module):
    def __init__(self, width, paths):
        super().__init__()
        self.map = nn.Linear(width,32)
        self.path = nn.Parameter(torch.randn(paths,32)*.1)
        self.bias = nn.Parameter(torch.zeros(paths))

    def forward(self,x):
        return (F.gelu(self.map(x))*self.path).sum(-1)+self.bias


def nonlinear_probe(train, y, test, device, cfg):
    seed_everything(cfg["seed"],cfg["threads"])
    center,scale=train.mean(0),train.std(0,unbiased=False).clamp_min(.05)
    train,test=((v-center)/scale for v in (train,test))
    train,y,test=(v.to(device) for v in (train,y,test))
    model=ProgramProbe(train.shape[-1],train.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    rng=np.random.default_rng(cfg["seed"])
    for _ in range(cfg["probe_epochs"]):
        for ix in np.array_split(rng.permutation(len(train)),int(np.ceil(len(train)/64))):
            opt.zero_grad(set_to_none=True)
            loss=masked_huber(model(train[ix]),y[ix])
            loss.backward()
            opt.step()
    with torch.no_grad():
        return model(test).cpu()


def representation_capacity(tokens):
    pooled = tokens.mean(dim=1)
    centered = pooled - pooled.mean(dim=0)
    gram = centered @ centered.T
    rank = gram.diag().sum().square() / gram.square().sum().clamp_min(1e-12)
    return {"channels":tokens.shape[-1], "patient_effective_rank":float(rank),
            "mean_token_sd":float(tokens.std(dim=0,unbiased=False).mean())}


def linear_predict(fit, target, query):
    predict = []
    y = target.numpy()
    for path in range(fit.shape[1]):
        valid = np.isfinite(y[:,path])
        if valid.sum() < 10:
            predict.append(np.zeros(len(query),dtype=np.float32))
            continue
        x = fit[valid,path].numpy()
        scale = x.std(0).clip(.05)
        estimator = Ridge(alpha=10.).fit(x/scale, y[valid,path])
        predict.append(estimator.predict(query[:,path].numpy()/scale))
    return torch.tensor(np.stack(predict,axis=1))


def run_protein(root, fold, foundation, reference, search, output, config, device, legacy=False,
                *, spec_provider=specifications, expected_trials=len(FAMILIES)*4, report_capacity=False):
    cfg=json.loads(config.read_text())
    device=resolve_device(device)
    seed_everything(cfg["seed"],cfg["threads"])
    output.mkdir(parents=True,exist_ok=False)
    storage=torch.load(reference/"preprocessing.pt",map_location="cpu",weights_only=True)
    if legacy:
        groups, paths, masks, graph, tower, provenance = setup(root,output,fold,reference,foundation,device)
    else:
        manifest=json.loads((search/"provenance.json").read_text())
        if manifest["config_sha256"]!=file_digest(config):
            raise ValueError("Selection configuration mismatches external evaluation")
        choices=json.loads((search/"selected.json").read_text())
        if len(choices)!=expected_trials:
            raise ValueError("Search has not been locked for all families and seeds")
        groups, paths, masks, graph, provenance=prepare(root,output,storage["cfg"],fold,foundation,device,
                                                       storage,with_prefix=True)
        _,_,_,_,tower,_=setup(root,output,fold,reference,foundation,device,data=groups)
        require_same_panel(manifest,provenance)
        prepare_development_targets(groups,masks[-1],storage["cfg"],training_residual=False)
    membership=masks[-1]
    basis=gene_basis(membership,cfg["readout_width"],cfg["seed"]).to(device)
    y_fit=module_values(torch.cat([d["protein"] for d in groups["train"].values()]),membership)
    members=membership.numpy().astype(int)
    codes={n:i for i,n in enumerate(groups["train"])}
    aggregate, details, targets, diagnostics, frozen_summary = [], [], [], [], []
    hashes={}
    latent_capacity=[]
    for spec in spec_provider(reference,search,cfg,legacy):
        family=spec["settings"]["family"]
        label={k:spec[k] for k in ("id","source","supervision","seed")} | {"family":family}
        hashes[spec["source"]+"/"+spec["id"]]=spec["sha256"]
        net=load_spec(spec,graph,tower,len(codes),masks,device)
        paired=spec["supervision"]=="paired"
        if paired and legacy:
            first=next(iter(groups["train"].values()))
            batch={k:v[:16] for k,v in first.items()}
            diagnostics.extend({**label,**v} for v in gradient_trace(net.requires_grad_(True),batch,device))
            net.eval().requires_grad_(False)
        if paired and spec["source"] in {"pr12", "pr14", "capacity"}:
            targets.append({**label,**validation(net,groups["validation"],codes,device,"paired")})
        fit={k:[] for k in (*CORE_ROUTES,*(PRED_ROUTES if paired else ()))}
        # Average the fit study offsets when transferring a representation to a new study.
        for d in groups["train"].values():
            values=collect(net,d,device,paired,basis)
            for route in fit:
                fit[route].append(values[route])
        projections={}
        for route,vals in fit.items():
            vals=torch.cat(vals)
            projections[route]=fit_projection(vals,cfg["readout_width"],cfg["seed"])
            fit[route]=apply_projection(vals,projections[route],cfg["readout_width"])
        part="validation" if legacy else "test"
        evaluation = {n:collect(net,d,device,paired,basis) for n,d in groups[part].items()}
        sizes = [len(d["x"]) for d in groups[part].values()]
        probe_predictions = {}
        for route in fit:
            z=apply_projection(torch.cat([v[route] for v in evaluation.values()]),
                               projections[route],cfg["readout_width"])
            linear=linear_predict(fit[route],y_fit,z)
            nonlinear=nonlinear_probe(fit[route],y_fit,z,device,cfg)
            probe_predictions[route] = dict(zip(evaluation,zip(linear.split(sizes),nonlinear.split(sizes),strict=True),strict=True))
        for study,d in groups[part].items():
            yy=d["protein"].numpy()
            raw=evaluation[study]
            if report_capacity:
                latent_capacity.extend({**label,"study":study,"route":route,**representation_capacity(raw[route])}
                                       for route in CORE_ROUTES)
            if legacy:
                target=module_values(d["protein"],membership)
            else:
                ranked,_=pathway_rank_inputs(yy,[],members,.5)
                target=torch.from_numpy(ranked[0]).float()
            if paired and not legacy:
                out,extra=[],[]
                score(study,spec["id"],d,raw["native_abundance"],raw["native_residual"],raw["native_program"],
                      membership,paths,out,extra)
                aggregate.extend({**row,**label} for row in out)
                details.extend({**row,**label} for row in extra)
                program_targets = {"native_program": module_values(d["protein"],membership[-7:])}
                if report_capacity:
                    program_targets["native_program_rank"] = target[:, -7:]
                for endpoint, expected in program_targets.items():
                    rho,n=vector_spearman(expected.numpy(),[raw["native_program"].numpy()],10)
                    details.extend({**label,"study":study,"output":endpoint,"pathway":p["id"],
                                    "rho":x,"patients":count} for p,x,count in zip(paths[-7:],rho[0],n,strict=True))
            for route in fit:
                common={"study":study,"route":route,**label}
                predictions=[p.numpy() for p in probe_predictions[route][study]]
                rho,n=vector_spearman(target.numpy(),predictions,10)
                for probe, values in zip(("linear","nonlinear"),rho,strict=True):
                    for path,value,count in zip(paths,values,n,strict=True):
                        frozen_summary.append({**common,"probe":probe,"pathway":path["id"],
                                               "spearman":value,"observed_patients":count})
        print(fold,spec["source"],spec["id"],flush=True)
        for k,v in (("native",aggregate),("native_pathways",details),("frozen_pathways",frozen_summary),
                    ("historical_development",targets),("gradient_route",diagnostics)):
            if v:
                pd.DataFrame(v).to_csv(output/f"{k}.csv",index=False)
    if latent_capacity:
        pd.DataFrame(latent_capacity).to_csv(output/"latent_capacity.csv",index=False)
    write_json(output/"run.json",{**provenance,"weight_sha256":hashes,"scope":part,
                                 "config_sha256":file_digest(config),"device":device})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("foundation","reference","search","output","config"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--cancer",choices=("PDAC","GBM"),required=True)
    p.add_argument("--device",default="auto")
    p.add_argument("--legacy-development",action="store_true")
    a=p.parse_args()
    run_protein(Path(__file__).resolve().parents[1],a.cancer,a.foundation,a.reference,a.search,a.output,a.config,a.device,
                a.legacy_development)
