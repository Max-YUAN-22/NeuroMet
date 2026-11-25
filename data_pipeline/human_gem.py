"""Validated SBML-FBC export for the v3 metabolic knowledge base."""
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz

SBML = "{http://www.sbml.org/sbml/level3/version1/core}"
FBC = "{http://www.sbml.org/sbml/level3/version1/fbc/version2}"


def gpr(node, genes):
    """Decode the exact FBC Boolean expression into a typed tree."""
    kind = node.tag.removeprefix(FBC)
    if kind == "geneProductRef":
        key = node.attrib[FBC + "geneProduct"]
        if key not in genes or len(node):
            raise ValueError(f"Invalid GPR leaf {key}")
        return {"gene": genes[key]}
    if kind not in {"and", "or"} or len(node) < 2:
        raise ValueError(f"Unsupported GPR expression {kind}")
    return {kind: [gpr(child, genes) for child in node]}


def stable_gene(name):
    name = name.strip()
    return re.sub(r"^(ENSG\d+)\.\d+$", r"\1", name).upper()


def load_network(source: Path):
    model = ET.parse(source / "Human-GEM.xml").getroot().find(SBML + "model")
    compartments = {x.attrib["id"]: x.attrib["name"]
                    for x in model.find(SBML + "listOfCompartments")}
    metabolites = {}
    for x in model.find(SBML + "listOfSpecies"):
        data = x.attrib
        ident = data["id"].removeprefix("M_")
        if data["compartment"] not in compartments or ident in metabolites:
            raise ValueError(f"Invalid species {ident}")
        metabolites[ident] = {"name": data["name"], "compartment": data["compartment"],
                             "formula": data.get(FBC + "chemicalFormula"), "charge": data.get(FBC + "charge")}
    parameters = {x.attrib["id"]: float(x.attrib["value"])
                  for x in model.find(SBML + "listOfParameters")}
    genes = {x.attrib[FBC + "id"]: x.attrib[FBC + "label"].removeprefix("G_")
             for x in model.find(FBC + "listOfGeneProducts")}
    reactions = {}
    for x in model.find(SBML + "listOfReactions"):
        data = x.attrib
        ident = data["id"].removeprefix("R_")
        relation = x.find(FBC + "geneProductAssociation")
        lower = parameters[data[FBC + "lowerFluxBound"]]
        upper = parameters[data[FBC + "upperFluxBound"]]
        if ident in reactions or lower > upper:
            raise ValueError(f"Invalid reaction {ident}")
        row = {"name": data["name"], "reversible": data["reversible"] == "true",
               "lower_bound": lower, "upper_bound": upper,
               "gpr": gpr(relation[0], genes) if relation is not None else None}
        for direction, tag in (("substrates", "listOfReactants"), ("products", "listOfProducts")):
            terms = x.find(SBML + tag)
            row[direction] = []
            for term in terms if terms is not None else ():
                key = term.attrib["species"].removeprefix("M_")
                coeff = float(term.attrib["stoichiometry"])
                if key not in metabolites or not np.isfinite(coeff) or coeff <= 0:
                    raise ValueError(f"Invalid stoichiometry in {ident}")
                row[direction].append((key, coeff))
        reactions[ident] = row
    ann = pd.read_csv(source / "metabolites.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("mets")
    symbols = pd.read_csv(source / "genes.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("genes")
    rxn_ann = pd.read_csv(source / "reactions.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("rxns")
    for index, rows in ((ann, metabolites), (rxn_ann, reactions)):
        if not index.index.is_unique or set(index.index) != set(rows):
            raise ValueError("SBML and release annotation tables disagree")
        for key, values in index.to_dict("index").items():
            rows[key].update(values)
    if not symbols.index.is_unique or not set(genes.values()) <= set(symbols.index):
        raise ValueError("GPR symbol annotation is incomplete")
    return {"compartments": compartments, "metabolites": metabolites, "reactions": reactions,
            "genes": symbols.to_dict("index")}


def export_matrix(network, output):
    metabolites = sorted(network["metabolites"])
    reactions = sorted(network["reactions"])
    indexes = {k: i for i, k in enumerate(metabolites)}
    rows, cols, values = [], [], []
    for j, ident in enumerate(reactions):
        reaction = network["reactions"][ident]
        for sign, side in ((-1, "substrates"), (1, "products")):
            for metabolite, coefficient in reaction[side]:
                rows.append(indexes[metabolite])
                cols.append(j)
                values.append(sign * coefficient)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(metabolites), len(reactions))).tocsr()
    matrix.eliminate_zeros()
    save_npz(output / "stoichiometry.npz", matrix)
    return {"species": metabolites, "reactions": reactions, "matrix_nnz": matrix.nnz}
