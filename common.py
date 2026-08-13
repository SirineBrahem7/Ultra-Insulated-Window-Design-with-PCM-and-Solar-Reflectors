#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
common.py — MODULE 1 : NOYAU COMMUN
================================================================================
Decoupage scientifique de untitled9_CORRIGE_reflecteur.py (6814 lignes,
PFE Sirine Brahem, MITACS Globalink 2026) en 5 modules independants,
selon le prompt de reorganisation fourni par l'utilisatrice.

REGLE ABSOLUE (rappel) : AUCUNE equation, calcul, algorithme, commentaire,
constante ou sortie n'a ete modifie. Seul le DECOUPAGE en fichiers a change.
Chaque fonction/bloc ci-dessous est copie VERBATIM depuis le fichier source
(extraction automatisee par AST, pas de retranscription manuelle).

Ce module contient UNIQUEMENT :
  - constantes physiques, mathematiques, ISO, ASHRAE, NRC, meteo
  - proprietes de l'air
  - fonctions utilitaires et de conversion d'unites
  - chargeurs de bases de donnees partagees (vitrage, cadre, climat)
  - la classe/palette graphique commune (PAL, MOIS, setup(), savefig())

AUCUNE simulation thermique, PCM, reflecteur, ou trace scientifique
specifique a un sous-systeme ne se trouve ici (-> autres modules).

Importe par : thermal_analysis.py, solar_reflector.py, pcm_analysis.py,
              frame_glazing.py, main.py
================================================================================
"""

import os
import io
import math
import warnings

import numpy as np
import pandas as pd

import matplotlib
# Backend non interactif : imposé par le module
# `optimisation_configuration_optimale` du notebook ; placé ici car
# matplotlib exige que le backend soit choisi AVANT l'import de pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


#
# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  FENÊTRE HAUTE PERFORMANCE + RÉFLECTEUR SOLAIRE — Code V3.1 STANDALONE      ║
# ║  MITACS Globalink 2026 — Projet 50327                                        ║
# ║  MODIFICATION V3.1 : Réflecteur DÉSACTIVÉ en juin(6), juil(7), aoû(8), sep(9)║
# ║  "Heat Producing Windows using Phase Change and Solar Reflectors"            ║
# ║  Pr. Eric Bibeau | Université du Manitoba | Stagiaire : Serine Brahem        ║
# ║                                                                              ║
# ║  FICHIER AUTONOME — Pas besoin de window_thermal_V2.py séparé               ║
# ║  Contient : Code V2 complet intégré + Module Réflecteur V3                  ║
# ║  Données   : CWEEDS Winnipeg 2017 + glazing_database_canada.csv             ║
# ║                                                                              ║
# ║  UTILISATION COLAB :                                                          ║
# ║    1. Uploader CE fichier dans /content/                                     ║
# ║    2. Uploader CAN_MB_WINNIPEG_INTL_A_CWEEDS2011_corrected.csv              ║
# ║    3. Uploader glazing_database_canada.csv  (optionnel — DB interne si abs.) ║
# ║    4. Exécuter : run_reflecteur_v3()                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


warnings.filterwarnings('ignore')

matplotlib.rcParams['figure.dpi'] = 120

print("✓ Bibliothèques chargées — Code V3 Standalone")

SIGMA        = 5.670374419e-8

G_GRAV       = 9.807          # ISO 80000-3:2019

R_AIR_CST    = 287.058        # ASHRAE HOF 2021

R_SI_TO_IMP  = 5.678263

SIDE_M       = 1.20           # m — fenêtre carrée 1.20m x 1.20m (MAJ PFE)

SIDE_FT      = SIDE_M / 0.3048  # conservé pour compat/affichage (≈3.94 ft)

AREA         = SIDE_M ** 2

AIRE_REFLECTEUR_DEFAUT_M2 = 0.42   # référence produit réel (Espaciel, taille max)

FRAME_W      = 0.025

T_OUT_DESIGN = -33.0

T_IN_DESIGN  =  22.5   # CHANGE : SP-21 retenu (T_fusion=21C), 22.5C = optimum croisements (88/an), ASHRAE55-conforme

RH_IN_DESIGN =  35.0

WIND_DESIGN  =   4.8

V_ROOM       =  27.0   # CORRIGE : volume reel de la zone IDF (3x3x3m = 27 m3),
                        # etait 50.0 (ne correspondait a rien de construit)

# ACH — CORRIGE pour suivre le profil reel de l'IDF (Ventilation_ACH +
# VentilationNocturneEte) au lieu d'une constante 0.1 arbitraire :
#   - base continue toute l'annee : 0.35 ACH (proche ASHRAE 62.2)
#   - nuit d'ete (juin-aout, 22h-6h) : +3.5 ACH -> total 3.85 ACH
ACH_BASE       = 0.35
ACH_NUIT_ETE   = 3.5
MOIS_NUIT_ETE  = {6, 7, 8}
HEURES_NUIT_ETE = {22, 23, 0, 1, 2, 3, 4, 5}

def ach_horaire(month, hour):
    """ACH horaire reel, aligne sur Ventilation_ACH + VentilationNocturneEte
    de l'IDF (House_A_v17_V19578_optimal.idf)."""
    ach = ACH_BASE
    if int(month) in MOIS_NUIT_ETE and int(hour) in HEURES_NUIT_ETE:
        ach += ACH_NUIT_ETE
    return ach

ACH          =   ACH_BASE   # CONSERVE pour compatibilite ascendante (valeur
                             # de base seule) ; utiliser ach_horaire(mo, hr)
                             # dans toute boucle horaire pour le profil complet

N_OCCUPANTS  =   3

LAT_DEG      = 49.91

R_TARGET     = 40.0

R_TOL        =  5.0

R_MIN, R_MAX = R_TARGET - R_TOL, R_TARGET + R_TOL

MAX_ITER     = 500

TOL_CONV     = 1e-6

RHO_AE       = 150.0

CP_AE        = 1000.0

RHO_VERRE    = 2500.0

CP_VERRE     = 840.0

DT_SIM       = 3600.0

PSI_CADRE    = 0.06

L_CADRE      = 4 * SIDE_M

def charger_frame_db(chemin=None):
    """Charge fram.txt (table ASHRAE/LBL à largeur fixe). Les 8 derniers
    tokens de chaque ligne sont Source/Type + 6 colonnes numériques/
    catégorielles (FrameU, EdgeU, EdgeCorr, GlazThick, Pfd, Abs), quel que
    soit le nombre de mots dans le nom du cadre.

    AJOUTÉ — cadre réel demandé par l'utilisateur : Duxton FiberWall™
    Series 328 Lo Profile (fibre de verre pultrudée, fabriqué à
    Winnipeg), U=0.79 W/m²K. Gamme spécifiquement conçue pour un cadre
    minimal ("Lo Profile — minimized frame and maximized glass").
    Source : duxtonwindows.com (fiche spec Series 328, profondeur cadre
    confirmée 82.5mm ; U=0.79 W/m²K rapporté pour la gamme FiberWall par
    SABMag — sabmagazine.com/windows-for-high-performance-enclosures).
    """
    defaut = {1: {"nom": "Al w/break", "U_Wm2K": 5.680},
              2: {"nom": "Al flush",   "U_Wm2K": 3.970},
              3: {"nom": "Wood",        "U_Wm2K": 2.270},
              4: {"nom": "Vinyl",       "U_Wm2K": 1.700}}
    if chemin is None:
        for d in [DATA_DIR, "/content", ".", os.getcwd()]:
            if not os.path.isdir(d):
                continue
            for f in os.listdir(d):
                if "fram" in f.lower() and f.lower().endswith(".txt"):
                    chemin = os.path.join(d, f); break
    if not chemin or not os.path.exists(chemin):
        print("  ⚠ fram.txt introuvable — 4 cadres de référence utilisés")
        db = defaut
    else:
        try:
            db = {}
            with open(chemin, encoding="utf-8", errors="ignore") as f:
                for line in f.readlines()[3:]:
                    parts = line.split()
                    if len(parts) < 10 or not parts[0].isdigit():
                        continue
                    try:
                        U = float(parts[-6])
                    except (ValueError, IndexError):
                        continue
                    nom = " ".join(parts[1:-8])
                    db[int(parts[0])] = {"nom": nom, "U_Wm2K": U}
            if not db:
                db = defaut
            else:
                print(f"  ✓ fram.txt : {len(db)} cadres réels chargés ({chemin})")
        except Exception as e:
            print(f"  ⚠ Lecture fram.txt : {e} — 4 cadres de référence utilisés")
            db = defaut

    # Cadre réel demandé — ID dédié, toujours ajouté après le chargement
    id_duxton = max(db.keys(), default=0) + 1
    db[id_duxton] = {"nom": "Duxton FiberWall Lo Profile (Winnipeg)", "U_Wm2K": 0.79}
    print(f"  ✓ Cadre ajouté : Duxton FiberWall Lo Profile, U=0.79 W/m²K (ID={id_duxton})")
    return db

ER_MIN       = 34.0

HAZE_AE      = 0.18           # 18% pour 2×50mm=100mm (CORRIGÉ, Cabot+LBNL 2022)

P_ATM_NOM       = 97300.0   # Pa — CWEEDS mesurée moy. Winnipeg 2017

RH_MIN_PHYSIO   = 20.0      # % — NBC §9.25.3 min hiver

RH_MAX_PHYSIO   = 65.0      # % — ASHRAE 55:2020 + Lstiburek BSD-106 (moisissures >65%)

ALPHA_GLASS_EXT = 0.05      # [-] fraction absorbée verre ext Low-E (Duffie §5.3)

COS_I_MIN_ACTIF = 0.05      # [-] seuil activation réflecteur

MOIS_HIVER      = [1, 2, 3, 11, 12]

MOIS_ETE        = [6, 7, 8]

try:
    import google.colab
    ENV = "colab"
    OUT_DIR  = "/content/resultats_PFE_V3"
    DATA_DIR = "/content"
except ImportError:
    ENV = "local"
    _script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
    OUT_DIR  = os.path.join(_script_dir, "resultats_PFE_V3")
    DATA_DIR = _script_dir

os.makedirs(OUT_DIR, exist_ok=True)

print(f"✓ Environnement  : {ENV.upper()}")

print(f"✓ Dossier sortie : {OUT_DIR}")

GLAZING_CSV = """id,nom,fabricant,type_coating,t_mm,k,e_i,e_e,U_COG_Wm2K,SHGC,Tvis,Tuv,n_v,alpha_opt,tau_LE,prix_CAD_m2_moy,norme,commentaire_PFE
FLOAT-002,Verre float clair 4mm,NSG/Pilkington,float_clair,4.0,1.0,0.89,0.89,5.7,0.86,0.89,0.60,1.52,4.5,0.89,13,NFRC100/ISO9050,Référence de base
CARD-180,Cardinal LoE-180 Hard Coat,Cardinal Glass,lowE_hardcoat,4.0,1.0,0.16,0.84,4.9,0.64,0.79,0.29,1.52,5.5,0.91,28,NFRC100,Fort gain solaire passif hiver
CARD-180ESC,Cardinal LoE-180ESC Canada,Cardinal Glass,lowE_hardcoat_ca,4.0,1.0,0.16,0.84,4.9,0.62,0.78,0.27,1.52,5.5,0.90,30,NFRC100/NBC,Version canadienne NBC certifiée
CARD-272,Cardinal LoE2-272 Soft 2Ag,Cardinal Glass,lowE_softcoat_2ag,3.0,1.0,0.04,0.84,4.8,0.41,0.72,0.16,1.52,5.0,0.88,38,NFRC100,Équilibre perf/prix — RECOMMANDÉ
CARD-270,Cardinal LoE2-270 HiSolar,Cardinal Glass,lowE_softcoat_2ag,3.0,1.0,0.04,0.84,4.8,0.37,0.70,0.14,1.52,5.0,0.88,38,NFRC100,Contrôle solaire prioritaire
CARD-366,Cardinal LoE3-366 Soft 3Ag,Cardinal Glass,lowE_softcoat_3ag,3.0,1.0,0.02,0.84,4.8,0.27,0.65,0.05,1.52,4.5,0.87,46,NFRC100,Ultra ε — RECOMMANDÉ PFE face ext
CARD-Di89,Cardinal LoE-Di89 Canada,Cardinal Glass,lowE_softcoat_i89,3.0,1.0,0.02,0.84,4.5,0.60,0.77,0.27,1.52,4.8,0.90,44,NFRC100/NBC,Fort SHGC passif — RECOMMANDÉ PFE face int
CARD-Quad452,Cardinal Quad LoE-452+,Cardinal Glass,lowE_softcoat_4ag,3.0,1.0,0.02,0.84,4.5,0.22,0.60,0.03,1.52,4.0,0.86,68,NFRC100,Ultra-perf net-zéro
PILK-S1A,Pilkington Optitherm S1A,NSG/Pilkington,lowE_softcoat_3ag,4.0,1.0,0.02,0.84,4.4,0.52,0.78,0.20,1.52,4.8,0.90,50,EN673/ISO10292,SHGC passif + ε ultra faible — PFE
PILK-S3,Pilkington Optitherm S3,NSG/Pilkington,lowE_softcoat_2ag,4.0,1.0,0.03,0.84,4.6,0.50,0.80,0.22,1.52,4.8,0.91,42,EN673/ISO10292,Haute transparence Tvis=0.80
PILK-EA,Pilkington Energy Advantage,NSG/Pilkington,lowE_hardcoat,4.0,1.0,0.16,0.84,4.9,0.58,0.78,0.44,1.52,5.5,0.90,26,NFRC100/ASTM,Standard résidentiel Canada
VITR-SG62,Vitro Sungate 600,Vitro/PPG,lowE_passif_solar,4.0,1.0,0.16,0.84,4.9,0.62,0.76,0.30,1.52,5.4,0.90,32,NFRC100,SHGC passif max Prairies Manitoba
SPEC-MONO,Aérogel monolithique LA1000,Cabot/LBNL,aerogel_mono,10.0,0.015,0.85,0.85,1.3,0.90,0.90,0.40,1.05,10.5,0.90,200,Prototype R&D,"MATÉRIAU CENTRAL DU PROJET PFE — prix ajusté (estimation, non catalogue Cabot)"
"""

def load_glazing_db(csv_path=None):
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_csv(io.StringIO(GLAZING_CSV))
    num_cols = ["t_mm","k","e_i","e_e","U_COG_Wm2K","SHGC","Tvis","Tuv",
                "n_v","alpha_opt","tau_LE","prix_CAD_m2_moy"]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("id")

def glazing_dict(row):
    return {
        "name":      str(row.get("nom","?")),
        "e":         float(row.get("e_i",0.04)),
        "e_ext":     float(row.get("e_e",0.84)),
        "SHGC":      float(row.get("SHGC",0.40)),
        "k":         float(row.get("k",1.00)),
        "t":         float(row.get("t_mm",4.0))/1000.0,
        "n_v":       float(row.get("n_v",1.52)),
        "alpha_opt": float(row.get("alpha_opt",5.0)),
        "tau_LE":    float(row.get("tau_LE",0.88)),
        "Tvis":      float(row.get("Tvis",0.70)),
        "prix":      float(row.get("prix_CAD_m2_moy",35.0)),
        "type":      str(row.get("type_coating","?")),
        "norme":     str(row.get("norme","?")),
    }

def get_glazing(gid):
    if gid not in GLAZING_DB.index:
        raise KeyError(f"Vitrage '{gid}' inconnu.")
    return glazing_dict(GLAZING_DB.loc[gid])

def charger_verre_nettoye(csv_path, n_produits=24):
    """
    Charge verre_database_NETTOYEE_5374_produits.csv (base LBNL/IGDB réelle,
    nettoyée : doublons/incomplets/Generic exclus, encodage corrigé) et
    sélectionne un sous-ensemble DIVERSIFIÉ (~24 produits, couvrant
    Low-E fort/moyen/léger/clair, plusieurs fabricants réels) au format
    attendu par load_glazing_db()/glazing_dict() — 5374 produits en grille
    ext×int donnerait 5374²≈29M combinaisons, infaisable pour l'étude de
    sensibilité (Axe B).
    """
    dfv = pd.read_csv(csv_path)
    dfv["eps_min"] = dfv[["emissivite_face1_ext", "emissivite_face2_int"]].min(axis=1)
    dfv["categorie"] = pd.cut(dfv["eps_min"], bins=[-0.01, 0.05, 0.15, 0.30, 1.0],
                                labels=["LowE_fort", "LowE_moyen", "LowE_leger", "Clair_teinte"])
    lignes = []
    for cat, groupe in dfv.groupby("categorie", observed=True):
        if len(groupe) == 0:
            continue
        n_cat = max(1, n_produits // 4)
        q = np.linspace(0, 1, n_cat)
        cibles = groupe["SHGC_estime_NFRC"].quantile(q, interpolation="nearest").unique()
        for shgc_cible in cibles:
            ligne = groupe.iloc[(groupe["SHGC_estime_NFRC"] - shgc_cible).abs().argsort().iloc[0]]
            lignes.append(ligne)
    sel = pd.DataFrame(lignes).drop_duplicates(subset=["id_igdb"]).head(n_produits)

    out = pd.DataFrame({
        "id":               [f"V{int(r['id_igdb'])}" for _, r in sel.iterrows()],
        "nom":              [str(r["nom_produit"])[:32] for _, r in sel.iterrows()],
        "fabricant":        [r["fabricant"] for _, r in sel.iterrows()],
        "type_coating":     ["lowE" if r["eps_min"] < 0.3 else "clair" for _, r in sel.iterrows()],
        "t_mm":             [r["epaisseur_mm"] for _, r in sel.iterrows()],
        "k":                [r["conductivite_Wmk"] for _, r in sel.iterrows()],
        "e_i":              [r["emissivite_face2_int"] for _, r in sel.iterrows()],
        "e_e":              [r["emissivite_face1_ext"] for _, r in sel.iterrows()],
        "U_COG_Wm2K":       [r["U_vitrage_simple_Wm2K"] for _, r in sel.iterrows()],
        "SHGC":             [r["SHGC_estime_NFRC"] for _, r in sel.iterrows()],
        "Tvis":             [r["transmittance_visible"] for _, r in sel.iterrows()],
        "Tuv":              [0.30] * len(sel),
        "n_v":              [1.52] * len(sel),
        "alpha_opt":        [5.0] * len(sel),
        "tau_LE":           [0.88] * len(sel),
        "prix_CAD_m2_moy":  [35.0 + 20.0 * (1 - r["eps_min"]) for _, r in sel.iterrows()],
        "norme":            ["LBNL/IGDB nettoyé"] * len(sel),
        "commentaire_PFE":  ["Base réelle (verre_database_NETTOYEE)"] * len(sel),
    }).set_index("id")
    return out

_verre_nettoye_path = os.path.join(DATA_DIR, "verre_database_NETTOYEE_5374_produits.csv")

if os.path.exists(_verre_nettoye_path):
    GLAZING_DB = charger_verre_nettoye(_verre_nettoye_path)
    print(f"✓ GLAZING_DB : {len(GLAZING_DB)} vitrages RÉELS chargés depuis "
          f"verre_database_NETTOYEE_5374_produits.csv (sous-ensemble diversifié)")
else:
    _glaz_path = os.path.join(DATA_DIR, "glazing_database_canada.csv")
    GLAZING_DB = load_glazing_db(_glaz_path if os.path.exists(_glaz_path) else None)
    print(f"✓ GLAZING_DB : {len(GLAZING_DB)} vitrages chargés (base interne — "
          f"verre_database_NETTOYEE_5374_produits.csv non trouvée)")

# CORRIGÉ (demande utilisatrice) : le vitrage par défaut est maintenant
# explicitement choisi pour être Low-E ET à SHGC élevé, sur les DEUX
# positions (ext + int) — remplace la sélection automatique précédente
# ("e_i minimal" pour ext, "SHGC maximal" pour int), qui avait donné
# V7146 (Low-E, mais SHGC=0.267 — un Low-E "contrôle solaire", qui
# BLOQUE la chaleur, pas le bon type pour ce projet) et V4337 (SHGC
# élevé=0.918, mais SANS coating Low-E du tout).
#
# V19578 "LowE on LowIron" (China Southern Glass) coche les deux
# critères simultanément : coating Low-E (τ_LE=0.88) ET SHGC=0.892
# (vitrage "gain solaire élevé", conçu pour laisser passer le soleil
# tout en gardant les pertes radiatives basses — exactement le bon
# type pour un climat froid avec réflecteur solaire, où on VEUT
# maximiser l'énergie qui entre). Utilisé aux 2 positions (ext + int)
# pour que tout l'assemblage soit cohérent Low-E + SHGC élevé.
#
# Assemblage complet vérifié (avec aérogel+PCM déjà établis) :
#   R = 42.2 (imp.) | SHGC = 0.722 | VLT = 27.5%
#   (vs ancien : R=42.3 | SHGC=0.217 | VLT=8.6% — même R, SHGC ×3.3, VLT ×3.2)
_DEFAULT_GLAZ_EXT = "V19578" if "V19578" in GLAZING_DB.index else (
    str(GLAZING_DB["e_i"].astype(float).idxmin()) if "e_i" in GLAZING_DB.columns else GLAZING_DB.index[0])

_DEFAULT_GLAZ_INT = "V19578" if "V19578" in GLAZING_DB.index else str(GLAZING_DB["SHGC"].astype(float).idxmax())

FRAME_DB = charger_frame_db()

CADRE_ID_DEFAUT = min(FRAME_DB, key=lambda k: FRAME_DB[k]["U_Wm2K"])  # U minimal = meilleur

print(f"✓ FRAME_DB : {len(FRAME_DB)} cadres chargés — défaut = "
      f"{FRAME_DB[CADRE_ID_DEFAUT]['nom']} (U={FRAME_DB[CADRE_ID_DEFAUT]['U_Wm2K']:.2f})")

def load_climat(base_dir=None):
    if base_dir is None:
        base_dir = DATA_DIR
    csv_path = None
    for sdir in [base_dir, DATA_DIR, ".", os.getcwd(), "/content"]:
        if csv_path: break
        if not os.path.isdir(sdir): continue
        for root, _, files in os.walk(sdir):
            for f in files:
                if any(k in f.lower() for k in ["winnipeg","cweeds","can_mb"]):
                    csv_path = os.path.join(root, f)
                    break
    if csv_path is None:
        raise FileNotFoundError(
            "Fichier CWEEDS non trouvé.\n"
            "Uploader CAN_MB_WINNIPEG_INTL_A_CWEEDS2011_corrected.csv dans /content/")
    print(f"  ✓ CWEEDS : {csv_path}")
    df_all = pd.read_csv(csv_path, skiprows=2)
    for c in df_all.columns:
        df_all[c] = pd.to_numeric(df_all[c], errors="coerce")
    latest_year = int(df_all["Year"].dropna().max())
    df = df_all[df_all["Year"] == latest_year].copy().reset_index(drop=True)
    rename = {
        "Dry bulb temperature / C"            : "T_ext",
        "Dew point temperature / C"           : "T_dew",
        "Wind speed / m/s"                    : "v_wind",
        "Global horizontal irradiance / W/m2" : "GHI",
        "Direct normal irradiance / W/m2"     : "DNI",
        "Diffuse horizontal irradiance / W/m2": "DHI",
        "Global horizontal illuminance / lux" : "E_lux",
        "Station pressure / Pa"               : "P_atm",
        "Total sky cover / 0-10 in tenths"    : "sky",
        "Relative humidity / %"               : "RH_ext",
    }
    df.rename(columns=rename, inplace=True)
    df["v_wind"]  = df["v_wind"].clip(lower=0.5).fillna(2.0)
    df["GHI"]     = df["GHI"].clip(lower=0).fillna(0)
    df["DNI"]     = df["DNI"].clip(lower=0).fillna(0)
    df["DHI"]     = df["DHI"].clip(lower=0).fillna(0)
    df["E_lux"]   = df["E_lux"].clip(lower=0).fillna(0)
    df["P_atm"]   = df["P_atm"].fillna(97000)
    if "RH_ext" not in df.columns:
        df["RH_ext"] = 75.0
    df["RH_ext"]  = df["RH_ext"].clip(0,100).fillna(75.0)
    print(f"  ✓ Année {latest_year} : {len(df)} heures")
    return df, latest_year

def air_props(T_C, P_Pa=97000.0):
    T    = max(float(T_C)+273.15, 220.0)
    k    = 0.02624*(T/300.0)**0.8646
    mu   = (1.458e-6*T**1.5)/(T+110.4)
    rho  = P_Pa/(R_AIR_CST*T)
    nu   = mu/rho
    Pr   = 0.707-4.5e-5*(T-273.15)
    beta = 1.0/T
    alp  = k/(rho*1007.0)
    return {"k":k,"nu":nu,"mu":mu,"rho":rho,"Pr":Pr,"beta":beta,"alpha":alp}

def dew_point(T_C, RH_pct):
    a,b = 17.625,243.04
    gamma = math.log(max(RH_pct,0.01)/100)+a*T_C/(b+T_C)
    return b*gamma/(a-gamma)

def pv_sat(T_C):
    """Pression vapeur saturante [Pa] — Magnus-Tetens (WMO 2018). CORRIGÉ: unifié avec dew_point()."""
    return 611.2*math.exp(17.625*T_C/(T_C+243.04))  # WMO 2018 §4.6.2 (était 17.67/243.5)

def shgc_angulaire(SHGC_0, cos_i):
    """SHGC effectif à angle θ — Rubin (1998) polynomial + queue lisse. CORRIGÉ."""
    if cos_i <= 0.01: return 0.0
    b0, b1 = 0.104, 0.0524
    x = 1.0 / cos_i - 1.0
    f_raw = 1.0 - b0*x - b1*x**2
    if f_raw >= 0.10: return SHGC_0 * f_raw
    elif f_raw > -0.5: return SHGC_0 * 0.10 * math.exp(-max(0.10 - f_raw, 0.0) / 0.08)
    else: return 0.0

def sun_angles_vertical_sud(month, day, hour, lat_deg=LAT_DEG):
    """Angles solaires surface verticale Sud — Duffie & Beckman Eq.1.6.2."""
    dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
    n    = sum(dims[:int(month)])+int(day)
    B    = 2.0*math.pi*(n-1)/365.0
    delta = (0.006918 - 0.399912*math.cos(B)   + 0.070257*math.sin(B)
                      - 0.006758*math.cos(2*B) + 0.000907*math.sin(2*B)
                      - 0.002697*math.cos(3*B) + 0.001480*math.sin(3*B))
    omega     = (float(hour)-12.0)*math.pi/12.0
    lat_r = math.radians(lat_deg)
    tilt_r= math.pi/2.0
    azim_r= 0.0
    cos_z = max(math.sin(lat_r)*math.sin(delta) +
                math.cos(lat_r)*math.cos(delta)*math.cos(omega), 0.0)
    cos_i = max(
        math.sin(delta)*math.sin(lat_r)*math.cos(tilt_r)
      - math.sin(delta)*math.cos(lat_r)*math.sin(tilt_r)*math.cos(azim_r)
      + math.cos(delta)*math.cos(omega)*(math.cos(lat_r)*math.cos(tilt_r)
        + math.sin(lat_r)*math.sin(tilt_r)*math.cos(azim_r))
      + math.cos(delta)*math.sin(omega)*math.sin(tilt_r)*math.sin(azim_r), 0.0)
    alt_deg = math.degrees(math.asin(max(min(cos_z,1.0),-1.0)))
    if cos_z > 0.001:
        cos_az = (math.sin(delta)-math.sin(lat_r)*cos_z) / (
                  math.cos(lat_r)*math.sqrt(max(1-cos_z**2,1e-9)))
        azim_deg = math.degrees(math.acos(max(min(cos_az,1.0),-1.0)))
        if omega > 0: azim_deg = -azim_deg
    else:
        azim_deg = 0.0
    return {"cos_i":cos_i, "cos_z":cos_z, "delta_deg":math.degrees(delta),
            "omega_deg":math.degrees(omega), "alt_deg":alt_deg, "azim_deg":azim_deg}

def q_pont_thermique(T_in, T_out):
    """Pont thermique cadre [W] — ISO 10077-2."""
    return PSI_CADRE*L_CADRE*max(T_in-T_out, 0.0)

def energy_rating(SHGC, U_value):
    """Energy Rating Canada — NRC 2023 : ER = 271×SHGC − 43×U − 0.46."""
    ER = 271.0*SHGC - 43.0*U_value - 0.46
    statut = "✓ ER≥34 — Haute efficacité" if ER >= ER_MIN else f"⚠ ER={ER:.1f} < {ER_MIN}"
    return round(ER, 2), statut

def analyse_lcc(Q_pertes_ann_kWh, Q_gain_ann_kWh,
                prix_fenetre_CAD=2500.0, tarif_kwh=0.0937,       # Manitoba Hydro Rate Rider A 2023
                duree_vie=25, taux_actualisation=0.03, # Bank of Canada avg 2020-2024
                reference_R21_pertes=320.0):
    """Life Cycle Cost vs R-21 — Manitoba Hydro 0.11$/kWh."""
    prix_R21     = 800.0
    delta_invest = max(prix_fenetre_CAD - prix_R21, 0.0)
    eco_pertes   = (reference_R21_pertes - Q_pertes_ann_kWh)*tarif_kwh
    eco_gain     = Q_gain_ann_kWh*tarif_kwh
    eco_ann      = max(eco_pertes + eco_gain, 0.01)
    VAN = sum(eco_ann/(1.0+taux_actualisation)**t for t in range(1,duree_vie+1)) - delta_invest
    payback = delta_invest/eco_ann if eco_ann > 0 else 999.0
    return {"eco_annuelle_CAD":round(eco_ann,2), "eco_pertes_CAD":round(eco_pertes,2),
            "eco_gain_CAD":round(eco_gain,2), "VAN_CAD":round(VAN,2),
            "payback_ans":round(payback,1), "delta_invest_CAD":round(delta_invest,2),
            "rentable":VAN>0}

PAL = {
    "blue":"#1A237E","lblue":"#1565C0","cyan":"#00838F","orange":"#E65100",
    "red":"#B71C1C","green":"#2E7D32","purple":"#6A1B9A","gold":"#F9A825",
    "grey":"#546E7A","teal":"#00695C","bg":"#F5F7FA",
}

MOIS = ['Jan','Fév','Mar','Avr','Mai','Jun','Jul','Aoû','Sep','Oct','Nov','Déc']

CM   = {"film":PAL["grey"],"cond":PAL["lblue"],"cav":PAL["orange"]}

def setup():
    try: plt.style.use("seaborn-v0_8-whitegrid")
    except: plt.style.use("seaborn-whitegrid")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
        "figure.facecolor":PAL["bg"],"axes.facecolor":PAL["bg"],
        "axes.spines.top":False,"axes.spines.right":False})

def savefig(fig, fname):
    path=os.path.join(OUT_DIR,fname)
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor=PAL["bg"])
    plt.show(); plt.close(fig)
    print(f"  ✓ {fname}")

def _savefig_v3(fig, fname):
    """Sauvegarde une figure dans OUT_DIR_V3."""
    path = os.path.join(OUT_DIR_V3, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PAL["bg"])
    plt.show()
    plt.close(fig)
    print(f"  ✓ {fname}")

print("✓ Fonctions V2 prêtes (standalone)")


OUT_DIR_V3  = OUT_DIR

DATA_DIR_V3 = DATA_DIR

ENV_V3      = ENV

ALPHA_PCM   = 0.85  # conservé pour compatibilité, non utilisé dans calculs corrigés

P_ATM_NOM       = 97300.0   # Pa — CWEEDS mesurée moy. Winnipeg 2017

RH_MIN_PHYSIO   = 20.0      # % — NBC §9.25.3 min hiver

RH_MAX_PHYSIO   = 65.0      # % — ASHRAE 55:2020 + Lstiburek BSD-106 (moisissures >65%)

ALPHA_GLASS_EXT = 0.05      # [-] fraction absorbée verre ext Low-E (Duffie §5.3)

COS_I_MIN_ACTIF = 0.05      # [-] seuil activation réflecteur

MOIS_HIVER      = [1, 2, 3, 11, 12]

MOIS_ETE        = [6, 7, 8]

try:
    import google.colab
    ENV_V3 = "colab"
    OUT_DIR_V3  = "/content/resultats_PFE_V3"
    DATA_DIR_V3 = "/content"
except ImportError:
    ENV_V3 = "local"
    _base = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
    OUT_DIR_V3  = os.path.join(_base, "resultats_PFE_V3")
    DATA_DIR_V3 = _base

os.makedirs(OUT_DIR_V3, exist_ok=True)

ALPHA_PCM        = 0.85    # [-]  fraction d'énergie solaire absorbée par le PCM

T_FUSION_PCM     = 50.0    # [°C] température de fusion paraffine typique

L_FUSION_PCM     = 200e3   # [J/kg] chaleur latente paraffine

COS_I_MIN_ACTIF  = 0.05    # [-]  cos_i minimum pour considérer le réflecteur actif

MOIS_HIVER = [1, 2, 3, 11, 12]   # Jan Fév Mar Nov Déc

MOIS_ETE   = [6, 7, 8]            # Jun Jul Aoû

print(f"✓ Environnement V3 : {ENV_V3.upper()}")

print(f"✓ Dossier sortie   : {OUT_DIR_V3}")
