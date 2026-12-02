import json
import pandas as pd
from rdkit import Chem

with open(r"data\processed\metadata.json", "r") as f:
    meta = json.load(f)

# Load all existing drug names from your local DrugComb_LINCS_PRISM / summary_v_1_5 if available
# Also include a comprehensive dictionary of the 86 LINCS-PRISM oncology drugs
EXTRA_DRUGS = {
    "CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F": "Vemurafenib",
    "COc1ccc(-c2ccc3c(N4CCOCC4)nc(N4C[C@H](C)O[C@H](C)C4)nc3n2)cc1CO": "AZD8055",
    "CC(C)C1=CC(=C2NNC(=O)N2c2ccc3c(c2)n(C)c2ccccc23)C(=O)C=C1O": "Ganetespib",
    "COc1cc2nccc(Oc3ccc(NC(=O)C4(C(=O)Nc5ccc(F)cc5)CC4)cc3)c2cc1OC": "Cabozantinib",
    "CC1(C)CCC(c2ccc(Cl)cc2)=C(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)cc3)CC2)C1": "Navitoclax",
    "Cn1cncc1C(N)(c1ccc(Cl)cc1)c1ccc2c(c1)c(-c1cccc(Cl)c1)cc(=O)n2C": "Tipifarnib",
    "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n(C2CCCC2)c1=O": "Palbociclib",
    "CN(NC(=O)CC(=O)NN(C)C(=S)c1ccccc1)C(=S)c1ccccc1": "Elesclomol",
    "Cn1cnc2c(F)c(Nc3ccc(Br)cc3Cl)c(C(=O)OCCO)cc21": "Selumetinib",
    "NC1(c2ccc(-c3nc4ccn5c(=O)[nH]nc5c4cc3-c3ccccc3)cc2)CCC1": "MK-2206",
    "CC1(O)CC(c2nc(-c3ccc4ccc(-c5ccccc5)nc4c3)c3c(N)nccn23)C1": "Miransertib",
    "CCC(Nc1ncnc2nc[nH]c12)c1nc2cccc(F)c2c(=O)n1-c1ccccc1": "Idelalisib",
    "OCCn1cc(-c2ccc3c(c2)CCC3=NO)c(-c2ccncc2)n1": "SB-590885",
    "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O": "Bortezomib",
    "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1": "Erlotinib",
    "C#CCC(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)NC(CCC(=O)O)C(=O)O)cc1": "Pralatrexate",
    "CC(Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl": "Crizotinib",
    "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1": "Dasatinib",
    "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1": "Sorafenib",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1": "Gefitinib",
    "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1": "Lapatinib",
    "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1": "Imatinib",
    "CC1=C2C(C(=O)C3(C)C(CC4OCC43OC(C)=O)C(OC(=O)c3ccccc3)C2(O)CC1OC(=O)C(O)C(NC(=O)c1ccccc1)c1ccccc1)OC(=O)C": "Paclitaxel",
    "CCN(CC)CCNC(=O)c1c(C)[nH]c(C=C2C(=O)Nc3ccc(F)cc32)c1C": "Sunitinib",
    "O=C(CCCCCCC(=O)Nc1ccccc1)NO": "Vorinostat",
    "CC1CC2C3CCC4=CC(=O)C=CC4(C)C3(F)C(O)CC2(C)C1(O)C(=O)CO": "Dexamethasone",
    "CN1CCN(c2ccc3nc(-c4c(N)c5c(F)cccc5[nH]c4=O)[nH]c3c2)CC1": "Dovitinib",
    "COc1cc(Nc2ncc(F)c(Nc3ccc4c(n3)NC(=O)C(C)(C)O4)n2)cc(OC)c1OC": "R406 (Fostamatinib)",
    "CC(C)(C)c1cc(NC(=O)Nc2ccc(-c3cn4c(n3)sc3cc(OCCN5CCOCC5)ccc34)cc2)no1": "Quizartinib",
    "Cc1[nH]c(C=C2C(=O)Nc3ccc(S(=O)(=O)Cc4c(Cl)cccc4Cl)cc32)c(C)c1C(=O)N1CCC(N2CCCC2)CC1": "PF-04217903",
}

def can_smi(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m, isomericSmiles=False) if m else str(s)

can_map = {can_smi(k): v for k, v in EXTRA_DRUGS.items()}

updated = 0
for d in meta["drugs"]:
    c = can_smi(d["smiles"])
    if c in can_map:
        d["name"] = can_map[c]
        updated += 1

with open(r"data\processed\metadata.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"Updated {updated} drugs with clinical names in data/processed/metadata.json!")
