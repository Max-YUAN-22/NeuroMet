"""Integrate Quick inventory with evidence in both Gemini reports, retaining provenance."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from metacompass.expanded_registry import csv_write
from metacompass.v71_data import json_write

# These relationships were reconciled at study / assay level. Parent records remain visible.
SPLIT = {
    "M01": "M01a M01b M01c M01d M01e M01f M01g M01h M01i M01j M01k M01l M01m",
    "M01m": "CAMP-ccRCC2 CAMP-ccRCC3 CAMP-ccRCC4",
    "M02": "PDC000534 PDC000535",
    "M03": "PDC000544",
    "M04": "PDC000546 PDC000547",
    "M05": "PDC000552 PDC000553",
    "M30": "PDC000561 PDC000562",
    "M31": "PDC000621",
    "M32": "PDC000739 PDC000740 PDC000741 PDC000733 PDC000742",
    "G04": "GDSC1-8.5 GDSC2-8.5",
    "G15": "THOMPSON-SL PARRISH-SL DEDE-SL ITO-SL",
    "G17": "ROSSITER-HPLM BIRSOY-NUTRIENT ZHU-NUTRIENT",
    "G18": "BEATAML1 BEATAML2",
    "G25": "DIETRICH-CLL LU-CLL",
    "GP07": "XAIRA-HCT116 XAIRA-HEK293T",
    "GP09": "REPL-K562-ESS REPL-K562-GW REPL-RPE1",
    "GP10": "NADIG-HEPG2 NADIG-JURKAT",
    "GP19": "TIAN-2019 TIAN-2021 DRAGER-2022",
    "GP03": "L1000-PHASE1 L1000-PHASE2 L1000-CMAP2020",
    "CP04": "L1000-PHASE1 L1000-PHASE2 L1000-CMAP2020",
    "NEW-UM-CPTAC": "UM-CPTAC-DISC UM-CPTAC-VAL",
}
G1 = {
    "MET-01":"M01 M01a M01b M01c M01d M01e M01f M01g M01h M01i M01j M01k M01l M01m",
    "MET-02":"FUSCC-TNBC", "MET-03":"M02 M03 UM-CPTAC-DISC UM-CPTAC-VAL CPTAC-CCRCC-CLARK CPTAC-CCRCC-LI",
    "MET-04":"M04 M05 M01e", "MET-05":"M06", "MET-06":"NEW-ISO-CHEN", "MET-07":"M13 M01l",
    "MET-08":"M07", "MET-09":"M08", "MET-10":"M17", "MET-11":"M25", "MET-12":"M01c",
    "MET-13":"M01a M01b", "MET-14":"HENSLEY-NSCLC COURTNEY-CCRCC FAUBERT-NSCLC",
    "MET-15":"M27 P22", "MET-16":"STARNET", "MET-17":"M29 FUSCC-LUMINAL NODE-ESCC-MET NODE-GBM-MET",
    "MET-18":"M11 ROSSITER-HPLM",
    "PRO-01":"P01 P02 P03", "PRO-02":"P02 P03", "PRO-03":"CPTAC-HARMONIZED",
    "PRO-04":"P16", "PRO-05":"P05", "PRO-06":"P06", "PRO-07":"P08", "PRO-08":"DONG-ICCA",
    "PRO-09":"JAYAVELU-AML", "PRO-10":"LIU-SCLC", "PRO-11":"P10 P11", "PRO-12":"P14",
    "PRO-13":"P13", "PRO-14":"P07 FREJNO-NCI60 GHOLAMI-NCI60", "PRO-15":"P20",
    "PER-01":"CP01", "PER-02":"GP09 GP10", "PER-03":"GP07", "PER-04":"GP02",
    "PER-05":"NEW-PERT-01 GPSADB1", "PER-06":"GP03 CP04", "PER-07":"JOUNG-TF-ATLAS",
    "PER-08":"CP03 GP21", "PER-09":"GP14 GP15 GP16 GP17 GP19 GP20 GP21 GP22 GP23 GP24 GP25",
    "PER-10":"CP08", "PER-11":"CP11", "PER-12":"CP06 YE-DRUG-SEQ LI-DRUG-SEQ",
    "PER-13":"BK01 BK02 GP06", "PER-14":"TG-GATES-HUMAN",
    "DEP-01":"G01", "DEP-02":"G03", "DEP-03":"G04 G05", "DEP-04":"G05",
    "DEP-05":"G18", "DEP-06":"G19", "DEP-07":"G13 G09 G11 G14", "DEP-08":"G07",
    "DEP-09":"G25", "DEP-10":"G20 SACHS-PDO YAO-PDO", "DEP-11":"G15 DE-KEGEL-SL",
    "RNA-01":"BK01", "RNA-02":"BK02", "XSP-01":"NEW-MET-03",
    "XSP-02":"HACKETT-YEAST IMMUNE-DICT-MOUSE", "REC-01":"R01", "REC-02":"R02 R03",
}
G2_TABLE = {
    "FUN-01":"BEZWADA", "FUN-02":"SCOTT", "FUN-03":"COURTNEY-CCRCC", "FUN-04":"FAUBERT-NSCLC",
    "FUN-05":"M30 PDC000554", "FUN-06":"M32 PDC000750",
    "FUN-07":"SXO-HPLM", "FUN-08":"CHERKAOUI", "FUN-09":"NAFLD-LIPIDOMER", "FUN-10":"WILLEMSEN",
}
G2_JSON = {
    "FUN-01":"BEZWADA", "FUN-02":"SCOTT", "FUN-03":"NEW-ISO-CHEN", "FUN-04":"M30 PDC000554",
    "FUN-05":"M32 PDC000750", "FUN-06":"M14 M15 NEW-UM-CPTAC",
    "FUN-07":"M01 M01a M01b M01c M01d M01e M01f M01g M01h M01i M01j M01k M01l M01m",
    "FUN-08":"R11 M06 M08 M07 P07 FREJNO-NCI60 GHOLAMI-NCI60",
    "FUN-09":"M11 ROSSITER-HPLM", "FUN-10":"SXO-HPLM", "FUN-11":"COURTNEY-CCRCC FAUBERT-NSCLC",
}
# Body-only leads and sections are linked separately from the JSON IDs.
PROSE = {
    1:{
        "CCLE Metabolomics (Li 2019)":"CCLE-MET", "小鼠 Th17 细胞代谢组":"WAGNER-TH17",
        "Zhu/Dann":"GP08", "Cellosaurus":"R04", "Klijn et al. 2015":"R06",
        "NCI-60 CellMiner RNA-seq":"R11", "Cherkaoui 2022":"CHERKAOUI",
        "Priolo PRAD":"M18", "FUSCC 其余癌种":"FUSCC-LUMINAL NODE-ESCC-MET NODE-GBM-MET",
        "KnockTF":"GP05", "BulkFormer (154.55M":"BK10",
    },
    2:{
        "Chen et al. 2019":"NEW-ISO-CHEN", "Xiao et al. 2022":"FUSCC-TNBC", "Tahoe-100M":"CP01",
        "GPSAdb 2.0":"NEW-PERT-01", "Benedetti et al. 2023":"M01",
        "Reinhold et al.":"R11", "Jain et al.":"M06", "Su et al.":"M08", "Ortmayr et al.":"M07",
        "Frejno et al.":"FREJNO-NCI60 P07 GHOLAMI-NCI60", "Barekatain et al.":"BAREKATAIN-MTA",
        "Cantor et al.":"M11", "Rossiter et al.":"ROSSITER-HPLM",
        "Leney-Greene et al.":"LENEY-HPLM", "Bussi et al.":"BUSSI-HPLM",
        "Glioma Explants in HPLM":"SXO-HPLM", "CPTAC-3 GBM":"M04 M05",
        "Li et al., *Cancer Cell* 2023":"CPTAC-CCRCC-LI",
        "CPTAC_val":"UM-CPTAC-VAL", "RC18":"M14", "RC20":"M15",
        "NAFLD 通量":"EXCLUDED-NAFLD-FLUX", "LLM-GEM":"EXCLUDED-LLM-GEM",
        "TCGA-KIRC (606":"EXCLUDED-UNITEDMET-IMPUTED",
    }
}
DETAILS = {
    "PDC000554":("CPTAC AML Study - Proteome","","PDC000554"),
    "BEZWADA":("Bezwada kidney-cancer isotope enrichment and separate mitochondrial OCR","10.1038/s41586-024-07812-3","GSE251905"),
    "SCOTT":("Scott cortical glucose and brain cancer isotope labeling and constrained MFA","10.1038/s41586-025-09460-7","GSE299102"),
    "WILLEMSEN":("Willemsen human intestinal organoid nuclear-receptor RNA response","10.1073/pnas.2411189121","GSE273646"),
    "SXO-HPLM":("Glioma SXO in HPLM; 15N tracing and separately sourced RNA","10.1093/neuonc/noaf248","ST004507;GSE312748"),
    "COURTNEY-CCRCC":("Courtney intraoperative ccRCC enrichment","10.1016/j.cmet.2018.07.020",""),
    "FAUBERT-NSCLC":("Faubert human NSCLC lactate/glucose enrichment","10.1016/j.cell.2017.09.019",""),
    "HENSLEY-NSCLC":("Hensley human NSCLC intraoperative glucose enrichment","10.1016/j.cell.2015.12.034",""),
    "ROSSITER-HPLM":("Rossiter physiological-media gene dependency","10.1016/j.cmet.2021.02.005","GSE164693"),
    "LENEY-HPLM":("Leney-Greene physiological media in primary human T cells","10.1016/j.isci.2019.100759",""),
    "BUSSI-HPLM":("Bussi human macrophages under physiological media","10.1128/mbio.00353-24",""),
    "CHERKAOUI":("Cherkaoui multicell-line intracellular FIA-TOF","10.15252/msb.202211026",""),
    "FUSCC-TNBC":("Xiao FUSCC TNBC tumor metabolomics and lipidomics","10.1038/s41422-022-00614-0","SRP157974"),
    "REPL-RPE1":("Replogle RPE1 essential raw aggregate","10.1016/j.cell.2022.05.013","figshare:20029387"),
    "M01":("CAMP","10.1038/s42255-023-00817-8","Zenodo:7874228"),
    "NEW-ISO-CHEN":("Chen NSCLC metabolic diversity","10.1016/j.molcel.2019.08.028",""),
    "M06":("Jain NCI-60 extracellular CORE exchange rates","10.1126/science.1218595",""),
    "M07":("Ortmayr NCI-60 intracellular metabolic profiling","10.1038/s41467-019-09695-9",""),
    "M08":("Su NCI-60 Metabolon integrated metabolome","10.1186/1471-2105-12-S1-S36",""),
    "R11":("Reinhold NCI-60 RNA-seq","10.1158/0008-5472.CAN-18-2047","PRJNA433861"),
}
SUPPLEMENTAL = {
    "PROCAN-DEPMAP-24Q2": ("ProCan protein with recovered DepMap 24Q2 RNA", "ProCan recovery audit"),
    "PRISM-24Q2-RECOVERY": ("PRISM release with recovered DepMap 24Q2 RNA", "PRISM recovery audit"),
    "CCLE-TMT": ("CCLE TMT proteomic profiling", "Original deposited Gygi laboratory matrices"),
}

DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+",re.I)
ACC = re.compile(r"\b(?:GSE\d+|PDC\d+|PXD\d+|ST\d{6}|MTBLS\d+|PRJNA\d+|SRP\d+|E-MTAB-\d+)\b",re.I)
TAG = re.compile(r"(?:MET|PRO|PER|DEP|RNA|XSP|FUN|REC)-\d+")


def sources(path):
    whole=path.read_text()
    block=re.search(r"```json\s*\n(.*?)\n```",whole,re.S)
    payload=json.loads(block[1])["datasets"]
    return whole,payload,block


def merge(quick,gemini,out,evidence=None):
    out.mkdir(parents=True,exist_ok=True)
    old=list(csv.DictReader(quick.open(encoding="utf8")))
    if len(old)!=193 or len({r["id"] for r in old})!=193:
        raise ValueError("Expected the 193-entry Quick round-three manifest")
    records={}
    def register(k,name="",quick_row=None):
        if k not in records:
            records[k]={"id":k,"name":name or k,"record_type":"original-study-or-release","claims":[]}
        if quick_row is not None:
            records[k]["quick_v3"]=quick_row
            records[k]["name"]=quick_row["name"]
        return records[k]
    def claim(k,origin,form,locator,text,name=""):
        rec=register(k,name)
        value={"source":origin,"form":form,"location":locator,"detail":text}
        if value not in rec["claims"]:
            rec["claims"].append(value)
    for i,row in enumerate(old,2):
        k=row["id"]
        rec=register(k,row["name"],row)
        claim(k,"Quick","CSV",i,row["name"])
        if k in SPLIT:
            rec.update(record_type="collection",children=SPLIT[k].split())
            for child in rec["children"]:
                claim(child,"Quick","child-of",k,row["name"],child)
    for id_, (title, evidence_name) in SUPPLEMENTAL.items():
        claim(id_, "MetaCOMPASS Audit", "source_recovery", evidence_name, title, title)
    ledger=[]
    def attach(keys,origin,form,loc,raw,label=""):
        for k in keys.split():
            claim(k,origin,form,loc,raw,label)
            for child in SPLIT.get(k,"").split():
                claim(child,origin,form,loc,raw,label)
    for n,path in enumerate(sorted(gemini.glob("Gemini_Round*.md")),1):
        whole,payload,block=sources(path)
        start=whole[:block.start()].count("\n")+1
        end=whole[:block.end()].count("\n")+1
        origin=f"Gemini Round {n}"
        index=G1 if n==1 else G2_JSON
        for item in payload:
            label=item["id"]
            if label not in index:
                raise ValueError(f"Missing JSON mapping for {n}:{label}")
            attach(index[label],origin,"JSON",f"{start}-{end}:{label}",item,item["dataset_name"])
        ntable=0
        nprose=0
        for i,line in enumerate(whole.splitlines(),1):
            if start<=i<=end:
                continue
            if line.startswith("|"):
                first=line.split("|")[1].strip()
                tag=TAG.search(first)
                if tag is not None:
                    lookup=G1 if n==1 else G2_TABLE
                    label=tag[0]
                    if label not in lookup:
                        raise ValueError(f"Missing table mapping for {n}:{label}")
                    attach(lookup[label],origin,"table",i,line)
                    ntable+=1
            indexed=G1 if n==1 else G2_TABLE
            if not line.startswith("|"):
                for label in sorted(set(TAG.findall(line)) & set(indexed)):
                    attach(indexed[label],origin,"body-labelled",i,line)
            for phrase,dest in PROSE[n].items():
                if phrase in line:
                    attach(dest,origin,"body",i,line)
                    nprose+=1
            for token in sorted(set(DOI.findall(line)+ACC.findall(line))):
                ledger.append({"source":origin,"line":i,"identifier":token.rstrip(".,;)"),"text":line})
        print(origin,{"json_records":len(payload),"coded_table_rows":ntable,"mapped_body_matches":nprose})
    updates=json.loads(evidence.read_text()) if evidence else {}
    for k,rec in records.items():
        if k in SPLIT:
            rec.update(record_type="collection", children=SPLIT[k].split())
        base=rec.get("quick_v3",{})
        reported_doi=(DOI.search(base.get("doi","")) if base.get("doi") else None)
        if reported_doi:
            rec["doi_reported"]=reported_doi.group().rstrip(".,;)")
        reported_accession=sorted(set(ACC.findall(base.get("accession","") or "")))
        if reported_accession:
            rec["accessions_reported"]=reported_accession
        if re.fullmatch(r"PDC[0-9]+",k):
            rec["accession_canonical"]=k
        if k in DETAILS:
            name,doi,acc=DETAILS[k]
            rec.update(name=name,doi_canonical=doi,accession_canonical=acc)
        base=rec.get("quick_v3",{})
        lic=base.get("license_class","UNKNOWN")
        access=base.get("access_class","unknown")
        task=base.get("measured_labels","")
        state="awaiting_source_or_matrix_audit"
        if k.startswith("EXCLUDED-") or rec.get("quick_v3",{}).get("maturity_level")=="excluded_not_a_label":
            state="excluded_not_measured"
        elif rec["record_type"]=="collection":
            state="collection_audit_children"
        elif access in {"not_public","controlled","registration"}:
            state="access_review_required"
        elif lic in {"UNKNOWN","CUSTOM-TERMS","CONFLICT","CC-BY-NC-ND"}:
            state="license_not_cleared"
        rec.update(state=state,maturity_verified="unverified",admitted=False,
                   research_sources=sorted({c["source"] for c in rec["claims"]}),
                   reported_license=lic,reported_access=access,reported_measured=task)
        reported_reason=base.get("r2_unverified_items") or base.get("unverified_items")
        if reported_reason and reported_reason.strip() != "--":
            rec["reported_blockers"]=reported_reason
        if state in {"license_not_cleared","awaiting_source_or_matrix_audit","access_review_required"}:
            rec["audit_reason"] = "Source-level requirements still unverified for this release."
        rec.update(updates.get(k,{}))
    if set(updates)-set(records):
        raise ValueError(f"Unmapped live evidence: {sorted(set(updates)-set(records))}")
    for id_, other in {
        "M02": "NEW-UM-CPTAC",
        "UM-CPTAC-DISC": "PDC000534",
        "UM-CPTAC-VAL": "PDC000535",
        "CAMP-ccRCC2": "M14",
        "CAMP-ccRCC3": "M14",
        "CAMP-ccRCC4": "M15",
        "M16": "BEZWADA",
    }.items():
        if id_ in records and other in records:
            records[id_]["overlap_audit_with"]=other
    values=list(records.values())
    json_write(out/"Dataset_Manifest_v4.json",{"records":values,"prose_identifier_index":ledger})
    flat=[{k:r.get(k,"") for k in ("id","name","record_type","state","maturity_verified","admitted",
              "doi_canonical","accession_canonical","reported_license","reported_access","paired_profiles",
              "admission_scope","audit_reason")}
          |{"research_sources":"; ".join(r["research_sources"]),"evidence_claims":len(r["claims"])} for r in values]
    csv_write(out/"Dataset_Manifest_v4.csv",flat[0].keys(),flat)
    csv_write(out/"coverage_ledger.csv",flat[0].keys(),flat)
    public=[]
    for record in values:
        row={k:v for k,v in record.items() if k not in {"claims","quick_v3"}}
        row["claims"]=[{k:v for k,v in item.items() if k!="detail"} for item in record["claims"]]
        public.append(row)
    json_write(out/"Dataset_Manifest_v4.public.json", {"records": public, "prose_identifier_index": [
        {k:v for k,v in claim.items() if k!="text"} for claim in ledger]})
    status={"total":len(values),"quick_source_rows":len(old),"states":dict(Counter(r["state"] for r in values)),
            "origins":dict(Counter(o for r in values for o in r["research_sources"])),"indexed_prose_citations":len(ledger)}
    json_write(out/"coverage_summary.json",status)
    print(status)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("quick","gemini","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--evidence",type=Path)
    merge(**vars(p.parse_args()))


if __name__=="__main__":
    main()
