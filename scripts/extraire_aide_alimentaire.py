#!/usr/bin/env python3
"""
Extrait de data·inclusion les services d'aide alimentaire autour de Roubaix.

Usage :
    python extraire_aide_alimentaire.py services.parquet --structures structures.parquet

Sorties (dans le dossier data/ par défaut) :
  - aide_alimentaire.json        : services filtrés (alimentation + aide matérielle + présentiel)
  - aide_alimentaire_large.json  : tous les services « alimentation » dans le rayon, sans filtre de
                                   type ni de mode (pour choisir les bons filtres en connaissance de cause)

Le script écrit aussi dans la console un compte rendu détaillé (sources, types, nombres).
"""
import argparse
import datetime
import json
import math
import sys

import numpy as np
import pandas as pd

ROUBAIX = (50.6927, 3.1746)  # centre de Roubaix (lat, lon)
INSEE_ROUBAIX = "59512"


def lire(chemin):
    c = chemin.lower()
    if c.endswith(".parquet"):
        return pd.read_parquet(chemin)
    if c.endswith(".csv"):
        return pd.read_csv(chemin, dtype=str, low_memory=False)
    if c.endswith(".json"):
        with open(chemin, encoding="utf-8") as f:
            return pd.DataFrame(json.load(f))
    sys.exit(f"Format non géré : {chemin} (attendu : .parquet, .csv ou .json)")


def texte(v):
    """Rend une valeur (liste, tableau numpy, texte, NaN) sous forme de texte."""
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, dict)):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def textes(df, colonne):
    return df[colonne].map(texte)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def comptes(serie, n=12):
    vc = serie.fillna("(vide)").astype(str).value_counts().head(n)
    return "\n".join(f"      {v:>6}  {k}" for k, v in vc.items()) or "      (rien)"


def ecrire(df, chemin, rayon):
    enreg = json.loads(df.to_json(orient="records", force_ascii=False))
    sortie = {
        "genere_le": datetime.date.today().isoformat(),
        "rayon_km": rayon,
        "nombre": len(enreg),
        "services": enreg,
    }
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)
    print(f"  -> {len(enreg)} services écrits dans {chemin}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("services", help="fichier « services » data·inclusion (.parquet, .csv, .json)")
    ap.add_argument("--structures", help="fichier « structures » (facultatif)")
    ap.add_argument("--rayon-km", type=float, default=25.0)
    ap.add_argument("--sortie", default="data/aide_alimentaire.json")
    ap.add_argument("--sortie-large", default="data/aide_alimentaire_large.json")
    ap.add_argument("--tout-mode", action="store_true", help="ne pas limiter à l'accueil en présentiel")
    ap.add_argument("--tout-type", action="store_true", help="ne pas limiter au type « aide matérielle »")
    args = ap.parse_args()

    print("Lecture du fichier services…")
    df = lire(args.services)
    print(f"  {len(df)} services, {len(df.columns)} colonnes")
    print("  colonnes :", ", ".join(map(str, df.columns)))
    if "source" in df.columns:
        print("  Sources dans tout le fichier (France) :\n" + comptes(df["source"], 20))

    # --- diagnostic élargi : où est l'aide alimentaire dans le fichier ? ---
    if "thematiques" in df.columns:
        est_alim = textes(df, "thematiques").str.contains("alimentation", case=False, regex=False)
        print(f"\nServices « alimentation » dans tout le fichier : {int(est_alim.sum())}")
        if "source" in df.columns:
            print("  par source :\n" + comptes(df.loc[est_alim, "source"], 20))
        if "code_postal" in df.columns:
            dep = textes(df, "code_postal").str.strip().str[:2]
            a59 = est_alim & (dep == "59")
            print(f"  dont département 59 : {int(a59.sum())}")
            if "source" in df.columns:
                print("    par source :\n" + comptes(df.loc[a59, "source"]))
            tcol = "type" if "type" in df.columns else ("types" if "types" in df.columns else None)
            if tcol:
                print("    par type :\n" + comptes(textes(df[a59], tcol)))
        if "zone_eligibilite" in df.columns:
            ze = textes(df, "zone_eligibilite")
            couvre = ze.str.contains('"59512"', regex=False) | ze.str.contains('"200093201"', regex=False)
            ac = est_alim & couvre
            print(f"  dont zone d'éligibilité couvrant Roubaix ou la MEL (59512 / 200093201) : {int(ac.sum())}")
            if "source" in df.columns:
                print("    par source :\n" + comptes(df.loc[ac, "source"]))
            for _, r in df[ac].head(15).iterrows():
                print(f"    - {r.get('source')} | {r.get('nom')} | {r.get('commune')} | {r.get('type', r.get('types'))}")

    # --- zone : rayon autour de Roubaix, sinon commune de Roubaix ---
    lat = pd.to_numeric(df.get("latitude"), errors="coerce")
    lon = pd.to_numeric(df.get("longitude"), errors="coerce")
    dist = pd.Series(haversine_km(ROUBAIX[0], ROUBAIX[1], lat, lon), index=df.index)
    est_roubaix = pd.Series(False, index=df.index)
    for col in ("code_insee", "_di_geocodage_code_insee"):
        if col in df.columns:
            est_roubaix |= textes(df, col).str.strip() == INSEE_ROUBAIX
    if "commune" in df.columns:
        est_roubaix |= textes(df, "commune").str.strip().str.lower().str.startswith("roubaix")
    zone = (dist <= args.rayon_km) | (dist.isna() & est_roubaix)
    df["distance_roubaix_km"] = dist.round(2)
    z = df[zone].copy()
    print(f"\nDans {args.rayon_km:g} km de Roubaix (tous services) : {len(z)}")
    if "source" in z.columns:
        print("  par source :\n" + comptes(z["source"]))

    # --- thématique alimentation ---
    col_them = "thematiques" if "thematiques" in z.columns else None
    if col_them is None:
        sys.exit("Colonne « thematiques » introuvable : impossible de filtrer l'alimentation.")
    alim = z[textes(z, col_them).str.contains("alimentation", case=False, regex=False)].copy()
    print(f"\nThématique alimentation dans le rayon : {len(alim)}")
    col_type = "type" if "type" in alim.columns else ("types" if "types" in alim.columns else None)
    if "source" in alim.columns:
        print("  par source :\n" + comptes(alim["source"]))
    if col_type:
        print(f"  par type (colonne « {col_type} ») :\n" + comptes(textes(alim, col_type)))
    if "modes_accueil" in alim.columns:
        print("  par mode d'accueil :\n" + comptes(textes(alim, "modes_accueil")))

    # --- structures (facultatif) ---
    if args.structures:
        st = lire(args.structures).add_prefix("structure_")
        if "structure_id" in st.columns and "structure_id" in alim.columns:
            alim = alim.merge(st, on="structure_id", how="left")
        else:
            print("  ! jointure structures impossible", file=sys.stderr)
    alim = alim.sort_values("distance_roubaix_km")

    print("\nFichier large (alimentation, tout type, tout mode) :")
    ecrire(alim, args.sortie_large, args.rayon_km)

    # --- filtres stricts ---
    strict = alim
    if col_type and not args.tout_type:
        strict = strict[textes(strict, col_type).str.contains("aide-materielle", case=False, regex=False)]
        print(f"\nAprès filtre type « aide-materielle » : {len(strict)}")
    elif not col_type:
        print("  ! colonne type/types absente : filtre de type ignoré", file=sys.stderr)
    if "modes_accueil" in strict.columns and not args.tout_mode:
        m = textes(strict, "modes_accueil")
        strict = strict[m.str.contains("en-presentiel", regex=False) | (m == "")]
        print(f"Après filtre accueil en présentiel (ou mode non renseigné) : {len(strict)}")

    print("\nFichier filtré :")
    ecrire(strict, args.sortie, args.rayon_km)

    if len(strict):
        print("\nAperçu (30 premiers) :")
        for _, r in strict.head(30).iterrows():
            print(f"  {r.get('distance_roubaix_km')} km | {r.get('source')} | {r.get('nom')} | {r.get('structure_nom', '')} | {r.get('commune')}")
    else:
        print("\nAucun service après filtres : voir le fichier large et les comptes ci-dessus.")


if __name__ == "__main__":
    main()
