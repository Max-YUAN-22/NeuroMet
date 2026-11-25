"""Compare residual readouts without altering the masked Ridge anchor."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from data_pipeline.download import file_digest
from metacompass.metabolic_program_data import ProgramData
from metacompass.metabolic_program_train import Settings, build_model, donor_digest, source_receipt
from metacompass.metabolic_residual_cv import assemble, evaluate_head
from metacompass.v6_baselines import features
from metacompass.v71_data import json_write
from metacompass.v71_train import atomic_save

STEPS = (100, 200, 400, 800)
MODES = ("family", "descriptor", "target_shrinkage", "raw_descriptor")


def descriptor_basis(x):
    # Prespecified low-dimensional chemistry and neighborhood covariates.
    return np.column_stack((np.ones(len(x)), x[:,0], x[:,4], x[:,5], x[:,8], x[:,48])).astype(np.float32)


class ConditionedHead(nn.Module):
    def __init__(self, plates, rank, device, kind, descriptors, train):
        super().__init__()
        self.kind, self.rank = kind, rank
        self.weight = nn.Parameter(torch.zeros((2,rank),device=device))
        self.descriptor_weight = None
        self.local = nn.ParameterDict()
        self.admission = {}
        if kind in ("descriptor", "raw_descriptor"):
            self.descriptor_weight = nn.Parameter(torch.zeros((2,5,rank),device=device))
        if kind == "target_shrinkage":
            for p in plates:
                valid=torch.isfinite(p.y[train[p.label]])
                donors=p.donor[train[p.label]]
                fixed=torch.zeros((len(set(donors)),len(p.targets)),device=device,dtype=torch.bool)
                for i,d in enumerate(np.unique(donors)):
                    fixed[i]=valid[donors==d].any(0)
                # Very sparse targets retain the family coefficient, without an offset.
                self.admission[p.label]=(fixed.sum(0)>=12).to(torch.float32)
                self.local[p.label]=nn.Parameter(torch.zeros(len(p.targets),device=device))
        self.descriptors=descriptors

    def forward(self, p, x):
        f=int(p.task=="lipid")
        w=self.weight[f]
        if self.descriptor_weight is not None:
            w=w + self.descriptors[p.label][:,1:] @ self.descriptor_weight[f]
        z=(x*w).sum(-1)/self.rank**.5
        if self.kind=="target_shrinkage":
            z=z + x.mean(-1)*self.admission[p.label]*self.local[p.label]
        return z

    def penalty(self,p):
        if self.kind=="target_shrinkage":
            return .5*self.local[p.label].square().sum()/self.admission[p.label].sum().clamp_min(1)
        if self.descriptor_weight is not None:
            return .02*self.descriptor_weight.square().mean()
        return self.weight.sum()*0.


def raw_feature_view(data, plate, rank, device):
    panel=data.assays[plate.label]
    support=data.x[panel.rows[panel.fit]]
    cal=data.x[panel.rows[panel.calibration]]
    query=data.x[plate.query_rows]
    fit, held, _=features(support,np.concatenate((cal,query)), "log")
    count=min(rank,len(fit)-1,fit.shape[1])
    if count<1:
        response=np.zeros((len(held),rank),np.float32)
    else:
        model=PCA(n_components=count,svd_solver="randomized",random_state=3019)
        model.fit(fit)
        z=model.transform(held)/model.singular_values_.clip(1e-6)*max(1,len(fit)-1)**.5
        response=np.pad(z.clip(-6,6),((0,0),(0,rank-count))).astype(np.float32)
    latent=torch.as_tensor(response,device=device)[:,None,:].expand(-1,len(plate.targets),-1)
    return replace(plate,x=latent[:len(cal)],q=latent[len(cal):])


def fit(checkpoint, out, release, scope, gem, device):
    snapshot=torch.load(checkpoint,map_location=device,weights_only=False)
    saved=snapshot["contract"]
    if saved["stage"]!="posttrain" or saved.get("nested") is None:
        raise ValueError("A support-only nested checkpoint is required")
    outer,arms,arm,seed_partition=saved["nested"]
    settings=Settings(**saved["settings"])
    buffers=snapshot["model"]
    log_weights, programs, genes=(buffers[f"program_pool.{field}"].cpu().numpy()
                                  for field in ("log_weights","program","gene"))
    graph=sparse.csr_matrix((np.exp(log_weights),(programs,genes)),
                            shape=(saved["programs"],len(buffers["fit_mean"])))
    if graph.nnz!=saved["program_edges"]:
        raise ValueError("Saved program graph does not match its checkpoint")
    data=ProgramData(release,scope,gem,str(arm),settings.nmf_components,nested=(outer,arms,arm,seed_partition),
                     encoder_validation=saved.get("encoder_validation",False),program_graph=graph)
    roles=[set(data.donor[m]) for m in (data.support,data.calibration,data.monitor)]
    if (any(a&b for i,a in enumerate(roles) for b in roles[i+1:]) or
            saved["data"]!=data.input_sha or saved["fit_donor_sha256"]!=donor_digest(data)):
        raise ValueError("Checkpoint support or donor roles differ from the frozen contract")
    model=build_model(data,settings,saved["arch"],saved["regime"],device).eval()
    model.load_state_dict(snapshot["model"])
    with threadpool_limits(4):
        plates, representations=assemble(model,data,settings,device)
        raw=[raw_feature_view(data,p,settings.rank,device) for p in plates]
    base={p.label:{"ridge":p.query_base,"truth":p.query_y,"rows":p.query_rows,
                       "donor":p.query_donor,"targets":p.targets,"identity":p.identity,
                       "absolute":representations[p.label]["direct"]} for p in plates}
    descriptors={p.label:torch.as_tensor(descriptor_basis(data.assays[p.label].descriptors[p.targets]),device=device)
                 for p in plates}
    fits={}
    out.mkdir(parents=True,exist_ok=True)
    for kind in MODES:
        view=raw if kind=="raw_descriptor" else plates
        factory=(None if kind=="family" else
                 lambda train:ConditionedHead(view,settings.rank,device,kind,descriptors,train))
        full={p.label:np.ones(len(p.donor),bool) for p in view}
        if factory is not None:
            zero=factory(full)
            if any(torch.count_nonzero(zero(p,p.x)) for p in view):
                raise ValueError("Head no longer has an exact zero correction initialization")
        estimates, receipt, models=evaluate_head(view,settings,device,saved["seed"],STEPS,"pairwise",factory,
                                                report_grid=True)
        for panel, paths in estimates.items():
            base[panel].update({f"{kind}_{name}":array for name,array in paths.items()})
        state={str(step):model if isinstance(model,torch.Tensor) else model.state_dict()
               for step,model in models.items()}
        atomic_save(state,out/f"{kind}.pt")
        count=(models[800].numel() if kind=="family" else sum(p.numel() for p in models[800].parameters()))
        receipt["parameters"]=count
        fits[kind]=receipt
        print(kind,count,receipt["learning"][-1]["fit_labels"],flush=True)
    if len({(v["learning"][-1]["metabolic_tape_sha256"],v["learning"][-1]["fit_labels"])
            for v in fits.values()})!=1:
        raise ValueError("Head comparisons must use the same calibration labels")
    if fits["descriptor"]["parameters"]!=fits["raw_descriptor"]["parameters"]:
        raise ValueError("Descriptor and raw RNA heads must have equal trainable parameters")
    for key, arrays in base.items():
        np.savez_compressed(out/f"{key}.npz",**arrays)
    json_write(out/"residual.json",{"encoder":saved,"encoder_sha256":file_digest(checkpoint),
              "sources":source_receipt(),"head_source_sha256":file_digest(Path(__file__)),
              "device":str(device),"peak_gpu_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else 0,
              "role":"zero-initialized target-conditioned residual comparison",
              "calibration_stats":fits})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("release","scope","gem","checkpoint","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    a=parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(4)
    fit(a.checkpoint,a.out,a.release,a.scope,a.gem,torch.device(a.device))


if __name__=="__main__":
    main()
