#!/usr/bin/env python3
"""
Extrait de data·inclusion les services d'aide alimentaire autour de Roubaix.

Usage (après avoir téléchargé le fichier « services » sur data.gouv.fr,
au format csv, parquet ou json) :

    pip install pandas pyarrow
    python extraire_aide_alimentaire.py services.parquet
    python extraire_aide_alimentaire.py services.csv --structures structures.csv --rayon-km 10

Sortie : roubaix_aide_alimentaire.json (objet avec la date de génération et la liste « services »).

Le script ne dépend pas des noms exacts de colonnes du schéma : il cherche
« alimentation » dans les thématiques, « aide-materielle » dans les types et
« en-presentiel » dans les modes d'accueil, et prévient si une colonne manque.
"""
import argparse
import datetime
import json
import math
import sys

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


def contient(df, colonne, motif, libelle):
    """Masque « la colonne contient motif ». Si la colonne manque : tout passe, avec un avertissement."""
    if colonne not in df.columns:
        print(f"  ! colonne '{colonne}' absente : filtre « {libelle} » ignoré", file=sys.stderr)
        return pd.Series(True, index=df.index)
    return df[colonne].map(texte).str.contains(motif, case=False, regex=False)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = lat1 * math.pi / 180, lat2.map(math.radians)
    dphi = p2 - p1
    dlmb = (lon2 - lon1).map(math.radians)
    a = (dphi / 2).map(math.sin) ** 2 + math.cos(p1) * p2.map(math.cos) * (dlmb / 2).map(math.sin) ** 2
    return 2 * r * a.map(math.sqrt).map(math.asin)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("services", help="fichier « services » data·inclusion (.parquet, .csv, .json)")
    ap.add_argument("--structures", help="fichier « structures » (facultatif, ajoute le nom de la structure)")
    ap.add_argument("--rayon-km", type=float, default=10.0, help="rayon autour de Roubaix (défaut : 10 km)")
    ap.add_argument("--sortie", default="roubaix_aide_alimentaire.json")
    ap.add_argument("--tout-mode", action="store_true", help="ne pas limiter à l'accueil en présentiel")
    ap.add_argument("--tout-type", action="store_true", help="ne pas limiter au type « aide matérielle »")
    args = ap.parse_args()

    print("Lecture du fichier services…")
    df = lire(args.services)
    print(f"  {len(df)} services, {len(df.columns)} colonnes")
    print("  colonnes :", ", ".join(map(str, df.columns)))

    masque = contient(df, "thematiques", "alimentation", "thématique alimentation")
    if not args.tout_type:
        masque &= contient(df, "types", "aide-materielle", "type aide matérielle")
    if not args.tout_mode:
        masque &= contient(df, "modes_accueil", "en-presentiel", "accueil en présentiel")
    df = df[masque].copy()
    print(f"Après filtres thématique / type / mode : {len(df)} services")

    # --- zone géographique : rayon autour de Roubaix, sinon commune ---
    if "latitude" in df.columns and "longitude" in df.columns:
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        dist = haversine_km(ROUBAIX[0], ROUBAIX[1], lat, lon)
        df["distance_roubaix_km"] = dist.round(2)
        dans_rayon = dist <= args.rayon_km
        sans_coord = dist.isna()
    else:
        print("  ! pas de latitude/longitude : filtre par commune uniquement", file=sys.stderr)
        dans_rayon = pd.Series(False, index=df.index)
        sans_coord = pd.Series(True, index=df.index)

    est_roubaix = pd.Series(False, index=df.index)
    for col in ("code_insee", "_di_geocodage_code_insee"):
        if col in df.columns:
            est_roubaix |= df[col].map(texte).str.strip() == INSEE_ROUBAIX
    if "commune" in df.columns:
        est_roubaix |= df["commune"].map(texte).str.strip().str.lower().str.startswith("roubaix")
    df = df[dans_rayon | (sans_coord & est_roubaix)].copy()
    print(f"Dans {args.rayon_km:g} km de Roubaix (ou commune de Roubaix sans coordonnées) : {len(df)} services")

    # --- nom de la structure (facultatif) ---
    if args.structures:
        st = lire(args.structures)
        st = st.add_prefix("structure_")
        if "structure_id" in st.columns and "structure_id" in df.columns:
            df = df.merge(st, on="structure_id", how="left")
        else:
            print("  ! jointure impossible (colonne structure_id / id introuvable)", file=sys.stderr)

    if "distance_roubaix_km" in df.columns:
        df = df.sort_values("distance_roubaix_km")

    enregistrements = json.loads(df.to_json(orient="records", force_ascii=False))
    sortie = {
        "genere_le": datetime.date.today().isoformat(),
        "rayon_km": args.rayon_km,
        "nombre": len(enregistrements),
        "services": enregistrements,
    }
    with open(args.sortie, "w", encoding="utf-8") as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)
    print(f"\n{len(enregistrements)} services écrits dans {args.sortie}")
    if not enregistrements:
        print("Aucun résultat : renvoie-moi plutôt la liste des colonnes affichée plus haut.")


if __name__ == "__main__":
    main()
