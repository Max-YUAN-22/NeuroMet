"""Compile Human-GEM into immutable sparse routes and matched control topologies."""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from data_pipeline.download import file_digest
from data_pipeline.metabolic_v3 import json_file


def leaves(node):
    if node is None:
        return set()
    if "gene" in node:
        return {node["gene"]}
    return set().union(*(leaves(t) for t in next(iter(node.values()))))


def select_reactions(genome, compounds, cap):
    if cap is None:
        return sorted(genome["reactions"])
    anchors = {p for item in compounds for p in item.get("gem_species", [])}
    options = defaultdict(list)
    for name, row in genome["reactions"].items():
        members = {s for role in ("substrates", "products") for s, _ in row[role]}
        order = (row["gpr"] is None, len(members), name)
        for species in anchors & members:
            options[species].append(order)
    return sorted({k[-1] for possibilities in options.values() for k in sorted(possibilities)[:cap]})


def typed_rewire(edges, compartments, reaction_class, seed):
    """Double-edge swaps preserve port and species degrees inside declared strata."""
    rng = random.Random(seed)
    results = [list(edge) for edge in edges]
    bins = defaultdict(list)
    for i, (r, s, role, _) in enumerate(results):
        bins[role, compartments[s], reaction_class[r]].append(i)
    occupied = {(r,s,role) for r,s,role,_ in results}
    swaps = 0
    for ix in bins.values():
        if len(ix) < 2:
            continue
        for _ in range(5 * len(ix)):
            a,b = rng.sample(ix,2)
            r,s,role,_ = results[a]
            p,t,_,_ = results[b]
            if r==p or s==t or (r,t,role) in occupied or (p,s,role) in occupied:
                continue
            occupied.remove((r,s,role))
            occupied.remove((p,t,role))
            occupied.add((r,t,role))
            occupied.add((p,s,role))
            results[a][1],results[b][1]=t,s
            swaps+=1
    return results,swaps


def gpr_plan(forms, genes, kind, seed):
    gidx = {g:i for i,g in enumerate(genes)}
    translated = {g:g for g in genes}
    if kind=="randomized":
        degree=Counter()
        def count(node):
            if node is None:
                return
            if "gene" in node:
                degree[node["gene"]]+=1
            else:
                for child in next(iter(node.values())):
                    count(child)
        for f in forms:
            count(f)
        by_degree=defaultdict(list)
        for g,d in degree.items():
            if g in gidx:
                by_degree[d].append(g)
        rng=random.Random(seed)
        for group in by_degree.values():
            shuffled=sorted(group)
            rng.shuffle(shuffled)
            translated.update(zip(sorted(group),shuffled,strict=True))
    # Leaves and intermediate Boolean nodes use a single immutable numerical axis.
    nodes={}
    def intern(node):
        if node is None:
            return len(genes),0
        if "gene" in node:
            return gidx.get(translated.get(node["gene"],node["gene"]),len(genes)),0
        operator,children=next(iter(node.items()))
        children=tuple(intern(x) for x in children)
        key=(operator,tuple(j for j,_ in children))
        if key not in nodes:
            nodes[key]=(len(genes)+1+len(nodes),1+max(d for _,d in children))
        return nodes[key]
    terminals=[intern(t)[0] for t in forms]
    groups=defaultdict(list)
    for (operator,kids),(index,depth) in nodes.items():
        groups[depth].append((index,operator,kids))
    sequence=[i for i in range(len(genes)+1)]
    levels=[]
    for _,values in sorted(groups.items()):
        convert={k:i for i,k in enumerate(sequence)}
        levels.append({"children":[[convert[j] for j in k] for _,_,k in values],
                       "all_required":[op=="and" for _,op,_ in values]})
        sequence.extend(i for i,_,_ in values)
    remap={k:i for i,k in enumerate(sequence)}
    return levels,[remap[t] for t in terminals],translated


def compile_graph(genome, compounds, axis, kind, seed, cap=4):
    if kind not in {"real","randomized","generic"}:
        raise ValueError(f"Unknown graph comparator {kind}")
    names=select_reactions(genome,compounds,cap)
    rows=[genome["reactions"][r] for r in names]
    members=sorted({s for row in rows for role in ("substrates","products") for s,_ in row[role]})
    positions={s:i for i,s in enumerate(members)}
    compartments=sorted(genome["compartments"])
    types=[compartments.index(genome["metabolites"][s]["compartment"]) for s in members]
    classes=[(row["reversible"],row["lower_bound"]<0,row["upper_bound"]>0) for row in rows]
    edges=[[i,positions[s],role,float(c)] for i,row in enumerate(rows)
           for role,side in enumerate(("substrates","products")) for s,c in row[side]]
    swaps=0
    original=list(edges)
    if kind=="randomized":
        edges,swaps=typed_rewire(edges,types,classes,seed)
        if not swaps and len(edges)>12:
            raise ValueError("Randomized graph did not change reaction membership")
    ensembl=[axis["ensembl"][g] for g in axis["genes"]]
    forms=[r["gpr"] for r in rows]
    levels,roots,permutation=gpr_plan(forms,ensembl,kind,seed+1)
    gidx={g:i for i,g in enumerate(ensembl)}
    gene_links=[[gidx[permutation.get(g,g)],r] for r,f in enumerate(forms)
                for g in sorted(leaves(f)) if permutation.get(g,g) in gidx]
    assay_links=[[a,positions[s]] for a,item in enumerate(compounds)
                 for s in item.get("gem_species",[]) if s in positions]
    # The generic comparator has the same slot capacity and head dimensions. Its slot routes
    # depend on RNA order and the seed, so they use no chemical identity or biological connectivity.
    rng=random.Random(seed)
    generic_input=[rng.randrange(len(ensembl)) for _ in rows]
    if kind=="generic":
        gene_links=[[g,rng.randrange(len(rows))] for g in range(len(ensembl))]
        assay_links=[[a,rng.randrange(len(members))] for a in sorted({idx for idx,_ in assay_links})]
        types=[i%len(compartments) for i in range(len(members))]
    return {"kind":kind,"axis":axis,"reactions":names,"species":members,"metabolites":[x["id"] for x in compounds],
            "compartment_count":len(compartments),"species_compartment":types,"reaction_class":classes,
            "edges":edges,"gpr_levels":levels,"gpr_terminal":roots,"gene_links":gene_links,
            "assay_links":assay_links,"generic_input":generic_input,"swaps":swaps,
            "changed_edges":sum(tuple(a)!=tuple(b) for a,b in zip(original,edges,strict=True)),
            "changed_gpr_genes":sum(a!=b for a,b in permutation.items()),"ports_per_anchor":cap}


def write_graphs(processed, corpus, output, seed=3019, cap=4):
    genome=json.loads((processed/"network_registry.json").read_text())
    compounds=json.loads((processed/"metabolite_registry.json").read_text())
    axis=json.loads((corpus/"rna_axis.json").read_text())
    output.mkdir(parents=True,exist_ok=True)
    proofs={}
    for kind in ("real","randomized","generic"):
        graph=compile_graph(genome,compounds,axis,kind,seed,cap)
        path=output/f"{kind}.json"
        json_file(path,graph)
        proofs[kind]={"reactions":len(graph["reactions"]),"species":len(graph["species"]),
                      "edges":len(graph["edges"]),"mapped_assays":len(set(a for a,_ in graph["assay_links"])),
                      "graph_sha256":file_digest(path),**{f:graph[f] for f in ("swaps","changed_edges","changed_gpr_genes")}}
    json_file(output/"graphs.json",proofs)
    print(proofs,flush=True)
