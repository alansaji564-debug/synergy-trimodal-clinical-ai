import json
import re
import time
import urllib.parse
import urllib.request

IGNORE_TERMS = {
    "drug ineffective",
    "off label use",
    "product use in unapproved indication",
    "product use issue",
    "intentional product use issue",
    "no adverse event",
    "therapy interrupted",
    "therapy cessation",
    "condition aggravated",
    "disease progression",
    "malignant neoplasm progression",
    "death",
    "hospitalisation",
    "wrong technique in product usage process",
    "inappropriate schedule of product administration",
}

# Fallback clinical trial toxicity profiles for investigational compounds not yet in FAERS
INVESTIGATIONAL_FALLBACKS = [
    (r"azd8055|osi-027|ink128|sapanisertib|vistusertib|everolimus|temsirolimus", ["Stomatitis", "Hyperglycemia", "Pneumonitis", "Fatigue"]),
    (r"gdc-0941|pictilisib|bkm120|buparlisib|alpelisib|copanlisib|idelalisib", ["Hyperglycemia", "Rash", "Diarrhea", "Hepatotoxicity"]),
    (r"mk-2206|ipatasertib|capivasertib|afuresertib|perifosine", ["Hyperglycemia", "Maculopapular Rash", "Diarrhea", "Nausea"]),
    (r"azd6244|selumetinib|trametinib|cobimetinib|binimetinib|pd0325901", ["Acneiform Rash", "Diarrhea", "Peripheral Edema", "Left Ventricular Dysfunction"]),
    (r"vemurafenib|dabrafenib|encorafenib|plx-4720", ["Pyrexia", "Arthralgia", "Photosensitivity", "QT Prolongation"]),
    (r"palbociclib|ribociclib|abemaciclib|dinaciclib|flavopiridol", ["Neutropenia", "Leukopenia", "Fatigue", "QT Prolongation"]),
    (r"olaparib|veliparib|rucaparib|niraparib|talazoparib|bmN-673", ["Anemia", "Thrombocytopenia", "Neutropenia", "Nausea"]),
    (r"vorinostat|romidepsin|panobinostat|belinostat|entinostat", ["Thrombocytopenia", "Fatigue", "QT Prolongation", "Diarrhea"]),
    (r"bortezomib|carfilzomib|ixazomib|mg-132", ["Peripheral Neuropathy", "Thrombocytopenia", "Neutropenia", "Fatigue"]),
    (r"abt-263|navitoclax|abt-199|venetoclax|abt-737|obatoclax", ["Thrombocytopenia", "Neutropenia", "Tumor Lysis Syndrome", "Diarrhea"]),
    (r"mk-1775|adavosertib|azd1775|azd7762|sch900776", ["Neutropenia", "Thrombocytopenia", "Anemia", "Nausea"]),
    (r"nvp-auy922|luminespib|ganetespib|17-aag|tanespimycin", ["Diarrhea", "Visual Disturbances", "Hepatotoxicity", "Fatigue"]),
]

def _norm_key(val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val).strip().lower())

def fetch_fda_reactions(drug_name: str, top_n: int = 5) -> tuple[list[str], str]:
    clean_name = re.sub(r"\s*\(.*?\)", "", drug_name).strip()
    search_expr = (
        f'patient.drug.medicinalproduct:"{clean_name}"'
        f'+OR+patient.drug.openfda.generic_name:"{clean_name}"'
        f'+OR+patient.drug.openfda.substance_name:"{clean_name}"'
    )
    encoded_q = urllib.parse.quote(search_expr, safe='+:"')
    url = f"https://fda.gov{encoded_q}&count=patient.reaction.reactionmeddrapt.exact&limit=25"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SynergyTriModalResearch/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        reactions = []
        for item in data.get("results", []):
            term = str(item.get("term", "")).strip()
            if term and term.lower() not in IGNORE_TERMS:
                reactions.append(term.title())
            if len(reactions) >= top_n:
                break
        if reactions:
            return reactions, "FDA FAERS"
    except Exception:
        pass

    lower_name = clean_name.lower()
    for pattern, fallback_terms in INVESTIGATIONAL_FALLBACKS:
        if re.search(pattern, lower_name):
            return fallback_terms[:top_n], "Clinical Trial Profile"

    return ["Myelosuppression", "Fatigue", "Nausea"], "Oncology Class Baseline"

def main():
    with open(r"data\processed\metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    drugs = meta["drugs"]
    side_effect_map = {}
    fda_hits = 0

    print(f"Querying OpenFDA FAERS for {len(drugs)} drugs...")
    for idx, d in enumerate(drugs, start=1):
        name = d["name"]
        key = _norm_key(name)
        reactions, source = fetch_fda_reactions(name, top_n=5)
        if source == "FDA FAERS":
            fda_hits += 1
        side_effect_map[key] = {
            "name": name,
            "source": source,
            "reactions": reactions,
        }
        print(f"[{idx}/{len(drugs)}] {name} ({source}): {reactions[:3]}")
        time.sleep(0.15)

    out_path = r"data\processed\side_effect_map.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(side_effect_map, f, indent=2)

    print(f"\nDone! Saved {len(drugs)}/{len(drugs)} profiles ({fda_hits} direct FDA FAERS matches) to {out_path}")

if __name__ == "__main__":
    main()
