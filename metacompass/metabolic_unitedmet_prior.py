"""Build the renal harmonized GPR prior from fixed annotations and Human-GEM."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from data_pipeline.download import file_digest
from metacompass.metabolic_external_audit import rows
from metacompass.metabolic_gpr_mapping import DEGREE_LIMIT, NEIGHBOR_GENE_LIMIT, genes_for, name_key
from metacompass.v71_data import json_write
from metacompass.v7_network import load_network


def run(packets, camp, gem, out):
    with np.load(packets/"CPTAC.rna-only.npz",allow_pickle=False) as f:
        genes, targets=f["genes"].tolist(),f["target_axis"].tolist()
    pos={gene:i for i,gene in enumerate(genes)}
    mapping=defaultdict(set)
    for r in rows(gem/"processed/gene_registry.csv"):
        if r["gene"] in pos and r["gem_ensembl"]:
            mapping[r["gem_ensembl"]].add(pos[r["gene"]])
    gene_lookup={k:next(iter(v)) for k,v in mapping.items() if len(v)==1}
    catalog=defaultdict(lambda:defaultdict(set))
    source_hashes={}
    for cohort in ("ccRCC2","ccRCC3","ccRCC4"):
        path=camp/cohort/"metabolite_registry.json"
        source_hashes[cohort]=file_digest(path)
        for record in json.loads(path.read_text()):
            prop=record.get("identifiers",{})
            if (record["status"]=="matched_identifier" and record.get("gem_parent")
                    and any(prop.get(k) for k in ("metKEGGID","metHMDBID","metChEBIID","InChIKey"))):
                catalog[name_key(record["feature"])][cohort].add(record["gem_parent"])
    registry=gem/"processed/network_registry.json"
    ann=json.loads(registry.read_text())["metabolites"]
    net=load_network(gem)
    stoich,by_reaction=net.stoichiometry.tocsr(),net.stoichiometry.tocsc()
    parent_of=[ann[k].get("metsNoComp") or k for k in net.species]
    members=defaultdict(list)
    for i,key in enumerate(parent_of):
        members[key].append(i)
    direct={k:set(stoich[v].indices) for k,v in members.items()}
    degree={gene_lookup[g]:int(v) for g,v in zip(net.genes,net.gene_reaction.getnnz(axis=1)) if g in gene_lookup}
    modules=net.module_reaction.tocsc()
    records=[]
    for target in targets:
        evidence=catalog[name_key(target)]
        candidates=set.union(set(),*evidence.values())
        # Require RC18 and RC20 annotations to corroborate the identical author target.
        valid=len(candidates)==1 and "ccRCC4" in evidence and bool({"ccRCC2","ccRCC3"} & evidence.keys())
        parent=next(iter(candidates)) if valid else None
        d=direct.get(parent,set())
        near={parent_of[i] for i in by_reaction[:,sorted(d)].nonzero()[0]}-{parent}
        reac=d | set.union(set(),*(direct[p] for p in near if len(direct[p])<=DEGREE_LIMIT))
        paths=sorted(set(modules[:,sorted(d)].nonzero()[0]))
        path_reac=d | set(net.module_reaction[paths].indices)
        records.append({"target":target,"parent":parent,"provenance":{k:sorted(v) for k,v in evidence.items()},
            "direct":sorted(genes_for(net,d,gene_lookup)),"reaction":sorted(genes_for(net,reac,gene_lookup)[:NEIGHBOR_GENE_LIMIT]),
            "pathway":sorted(genes_for(net,path_reac,gene_lookup)[:NEIGHBOR_GENE_LIMIT])})
    # The registered renal methods are linear kernels; they do not evaluate GPR trees.
    prior={"gene_axis":genes,"target_axis":targets,"targets":records,"degree":degree,"gpr_trees":[[] for _ in targets],
           "registry_sha256":file_digest(registry),"source_annotation_sha256":source_hashes}
    json_write(out,prior)
    cover={}
    for query in ("CPTAC","CPTAC_val","RC18","RC20"):
        with np.load(packets/f"{query}.rna-only.npz",allow_pickle=False) as f:
            axis=f["assay_header_member"]
        cover[query]={"annotation_supported":sum(bool(r["parent"]) and bool(keep) for r,keep in zip(records,axis)),
                      "two_or_more_direct_genes":sum(len(r["direct"])>=2 and bool(keep) for r,keep in zip(records,axis))}
    json_write(out.with_name("chemistry-coverage.json"),{"cohorts":cover,"prior_sha256":file_digest(out),
        "source_sha256":file_digest(Path(__file__)),"registry_sha256":prior["registry_sha256"],
        "source_annotation_sha256":source_hashes,"cptac_identity":"source harmonized name with corroborating RC xrefs; CPTAC assay identity has not been independently confirmed",
        "protected_outcome_reads":0})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("packets","camp","gem","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))
