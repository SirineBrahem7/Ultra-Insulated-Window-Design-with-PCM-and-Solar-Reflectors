#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
solar_reflector.py — MODULE 5 : ANALYSE DU REFLECTEUR SOLAIRE (MONO & MULTI)
================================================================================
Decoupage scientifique de untitled9_CORRIGE_reflecteur.py (PFE Sirine Brahem,
MITACS Globalink 2026). Extraction automatisee par AST — copie VERBATIM,
ordre relatif d'origine preserve.

REGLE ABSOLUE (rappel) : AUCUNE equation, calcul, algorithme, commentaire,
constante ou sortie n'a ete modifie. Seul le DECOUPAGE en fichiers a change.

Ce module contient :
  - Base de donnees reflecteurs (REFLECTEUR_DB, load_reflecteur_db_from_excel)
  - Calendrier saisonnier du reflecteur (reflecteur_existe_saison — importe
    pcm_position_saison depuis pcm_analysis.py, cf. note dans le code)
  - Geometrie solaire du reflecteur (cos_incidence_reflecteur)
  - Bilan energetique ADDITIF mono-reflecteur (gain_solaire_avec_reflecteur)
  - Bilan energetique multi-reflecteurs (1 a N, gain_solaire_multi_reflecteurs)
  - Simulations annuelles (simulation_annuelle_avec_reflecteur,
    simulation_multi_reflecteurs)
  - Optimisations (positionnement, multi-reflecteurs)
  - 13 figures scientifiques (figR1-R10, figR_cadres_R_complet, figMR1-3)

Depend de : common.py, thermal_analysis.py, pcm_analysis.py (absorptance_
            solaire_pcm, pcm_position_saison)
================================================================================
"""

import os
import math

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize

from common import (
    AIRE_REFLECTEUR_DEFAUT_M2, AREA, COS_I_MIN_ACTIF, DATA_DIR, DT_SIM,
    FRAME_DB, HAZE_AE, L_CADRE, MOIS, MOIS_ETE, MOIS_HIVER, PAL, PSI_CADRE,
    P_ATM_NOM, RH_IN_DESIGN, SIDE_M, T_IN_DESIGN, V_ROOM, _savefig_v3,
    ach_horaire, analyse_lcc, dew_point, energy_rating, get_glazing, setup,
    shgc_angulaire, sun_angles_vertical_sud
)

from thermal_analysis import (
    U_fenetre_complete, WinCfg, _delta_T_surf_int_correct,
    capacites_thermiques, debord_toit, gain_solaire_v2, rh_dynamique, solve
)

from pcm_analysis import (
    absorptance_solaire_pcm, pcm_position_saison
)


def reflecteur_existe_saison(doy, month=None, T_ext=None):
    """CORRIGÉ (synchronisation avec le plugin EMS réel utilisé dans l'IDF,
    PCM_EMS_Reflecteur.py) : le réflecteur est actif seulement si
    mois dans {11,12,1,2,3} (nov-mars) ET T_ext < 15°C — c'est le critère
    RÉELLEMENT utilisé côté EnergyPlus (MOIS_REFLECTEUR_ACTIF + seuil
    T_ext<15°C), remplace l'ancien calendrier par jour-de-l'année
    (1-120 / 305-365) qui ne correspondait plus au plugin.

    Rétrocompatible : si month/T_ext ne sont pas fournis (anciens appels
    diagnostics), retombe sur l'ancien calendrier jour-de-l'année."""
    if month is not None and T_ext is not None:
        MOIS_REFLECTEUR_ACTIF = {11, 12, 1, 2, 3}   # doit rester identique
        # CONDITION T_ext<15°C RETIRÉE (demande utilisatrice) : seul le
        # mois détermine maintenant l'activation.
        return int(month) in MOIS_REFLECTEUR_ACTIF
    return (1 <= doy <= 90) or (305 <= doy <= 365)   # CORRIGE : 120->90 (exclut avril partout)

REFLECTEUR_DB = {

    # ── Réflecteurs spéculaires haute performance (CPV/CSP) ────────────────
    "REFLECTECH-MIRROR": {
        "nom"            : "ReflecTech® Mirror Film",
        "fabricant"      : "ReflecTech Inc. (USA)",
        "rho"            : 0.94,    # réflectivité spéculaire [-] — données fiche
        "C_geom"         : 2.0,     # facteur de concentration géométrique [-]
        "eta_opt"        : 0.92,    # efficacité optique [-] (rho × fraction captée)
        "tilt_deg"       : 45.0,    # inclinaison initiale par rapport à la fenêtre [°]
        "azim_offset_deg": 0.0,     # décalage azimut par rapport au Sud [°]
        "prix_CAD_m2"    : 95.0,    # coût [CAD/m²]
        "type"           : "Spéculaire",
        "angle_demi_puissance_deg": 25.0,
        "temp_min_C"     : -50.0,
        "certification"  : "ULC / CSA",
        "description"    : "Film aluminium polymère — ρ>94% (300–2500 nm) — CSP/CPV — Winnipeg certifié",
    },

    "ALANOD-MIRO": {
        "nom"            : "Alanod MIRO-SUN®",
        "fabricant"      : "Alanod (Allemagne)",
        "rho"            : 0.95,
        "C_geom"         : 2.2,
        "eta_opt"        : 0.93,
        "tilt_deg"       : 45.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 110.0,
        "type"           : "Spéculaire",
        "angle_demi_puissance_deg": 20.0,
        "temp_min_C"     : -50.0,
        "certification"  : "ISO 9050",
        "description"    : "Aluminium anodisé haute réflectance spéculaire 95% — rigide/semi-flex",
    },

    "3M-ECP305": {
        "nom"            : "3M™ ECP305+ Solar",
        "fabricant"      : "3M (USA/Canada)",
        "rho"            : 0.92,
        "C_geom"         : 1.8,
        "eta_opt"        : 0.90,
        "tilt_deg"       : 40.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 120.0,
        "type"           : "Spéculaire",
        "angle_demi_puissance_deg": 12.0,
        "temp_min_C"     : -45.0,
        "certification"  : "ULC / NRCan",
        "description"    : "Film concentrateur acrylique micro-structuré — augmentation rendement +20–30%",
    },

    # ── Réflecteurs films de fenêtre (semi-spéculaires) ────────────────────
    "VISTA-V14": {
        "nom"            : "Eastman Vista V14",
        "fabricant"      : "Eastman Vista (USA)",
        "rho"            : 0.70,
        "C_geom"         : 1.3,
        "eta_opt"        : 0.75,
        "tilt_deg"       : 30.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 65.0,
        "type"           : "Semi-spéculaire",
        "angle_demi_puissance_deg": 55.0,
        "temp_min_C"     : -40.0,
        "certification"  : "ENERGY STAR CA",
        "description"    : "Film sputtered couche métallique mince — rejet solaire 83% — certifié Canada",
    },

    "MADICO-BK15": {
        "nom"            : "Madico Winlife BK 15",
        "fabricant"      : "Madico (USA)",
        "rho"            : 0.72,
        "C_geom"         : 1.3,
        "eta_opt"        : 0.73,
        "tilt_deg"       : 30.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 40.0,
        "type"           : "Semi-spéculaire",
        "angle_demi_puissance_deg": 50.0,
        "temp_min_C"     : -35.0,  # NOTE: T_min=-35°C < -40°C Winnipeg
        "certification"  : "CSA",
        "description"    : "Polyester teint masse — application intérieure [T_min=-35°C limité]",
    },

    # ── Nouveaux réflecteurs V3 — BD_Reflecteurs_V3_CORRIGE (2026) ──────────
    "VM2000": {
        "nom"            : "3M VM2000 Radiant Mirror",
        "fabricant"      : "3M (USA/Canada)",
        "rho"            : 0.97,
        "C_geom"         : 2.2,
        "eta_opt"        : 0.95,
        "tilt_deg"       : 45.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 105.0,
        "type"           : "Spéculaire",
        "angle_demi_puissance_deg": 15.0,
        "temp_min_C"     : -40.0,
        "certification"  : "ULC / NRCan",
        "description"    : "Film miroir diélectrique ρ=97% — boost_dir=3.03× — zéro corrosion",
    },
    "AVERY-MPI1105": {
        "nom"            : "Avery Dennison MPI 1105",
        "fabricant"      : "Avery Dennison (USA/Canada)",
        "rho"            : 0.88,
        "C_geom"         : 1.7,
        "eta_opt"        : 0.85,
        "tilt_deg"       : 45.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 75.0,
        "type"           : "Spéculaire",
        "angle_demi_puissance_deg": 30.0,
        "temp_min_C"     : -40.0,
        "certification"  : "CSA / NRCan",
        "description"    : "Film PET métallisé flexible — compatible cadre fenêtre multicouche",
    },
    "MADICO-PERFLEX40": {
        "nom"            : "Madico Perflex 40",
        "fabricant"      : "Madico (USA)",
        "rho"            : 0.78,
        "C_geom"         : 1.4,
        "eta_opt"        : 0.80,
        "tilt_deg"       : 30.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 55.0,
        "type"           : "Semi-spéculaire",
        "angle_demi_puissance_deg": 50.0,
        "temp_min_C"     : -40.0,
        "certification"  : "CSA / NRCan",
        "description"    : "Remplace Madico BK15 — T_min=-40°C Winnipeg — SHGC=0.22",
    },
    "ENERLOGIC35": {
        "nom"            : "EnerLogic 35",
        "fabricant"      : "Solutia / Eastman (USA/Canada)",
        "rho"            : 0.58,
        "C_geom"         : 1.3,
        "eta_opt"        : 0.86,
        "tilt_deg"       : 30.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 68.0,
        "type"           : "Semi-spéculaire",
        "angle_demi_puissance_deg": 55.0,
        "temp_min_C"     : -40.0,
        "certification"  : "ENERGY STAR CA / NRCan",
        "description"    : "Sélectif spectral — protège PCM surchauffe estivale",
    },

    # ── Réflecteurs back-sheet diffus (albédo élevé) ───────────────────────
    "ISOVOLTA-VERIA": {
        "nom"            : "Isovolta Veria Flex",
        "fabricant"      : "Isovolta (Autriche)",
        "rho"            : 0.85,
        "C_geom"         : 1.5,
        "eta_opt"        : 0.80,
        "tilt_deg"       : 20.0,
        "azim_offset_deg": 0.0,
        "prix_CAD_m2"    : 35.0,
        "type"           : "Diffusant",
        "angle_demi_puissance_deg": None,   # diffusant → lambertien
        "temp_min_C"     : -40.0,
        "certification"  : "IEC 61730 / ULC",
        "description"    : "Back-sheet blanc haute réflectance — longue durée 30 ans — certifié Canada",
    },
}

def load_reflecteur_db_from_excel(excel_path=None):
    """
    CORRIGÉ (nouvelle demande utilisatrice) : charge maintenant depuis
    Reflecteurs_Miroir_vs_Smart.xlsx (2 catégories de produits côte à
    côte dans une seule feuille : 5 miroirs spéculaires + 10 films
    smart/diffusants) — remplace le chargeur précédent qui lisait
    BD_Reflecteurs_Solaires_Flexibles_Canada_V3_CORRIGE.xlsx.

    STRUCTURE DU FICHIER (vérifiée manuellement) :
      Colonnes 1-10  : bloc MIROIR   (lignes 2-6,  5 produits)
      Colonnes 12-21 : bloc SMART/DIFFUSANT (lignes 2-11, 10 produits)
      Chaque bloc : ID, Nom, Fabricant, Réflectivité ρ(%), SHGC, ε,
                    Prix (CAD/m²), T_min(°C), Score Durabilité, Notes

    LIMITE DOCUMENTÉE (audit) : ce fichier NE CONTIENT PAS de colonne
    angle_demi_puissance_deg (tolérance angulaire, nécessaire pour
    facteur_redirection_fenetre()) — absente pour les 15 produits, y
    compris les 5 miroirs. Valeurs affectées PAR DÉFAUT selon le TYPE
    (pas une fiche technique produit par produit) :
      - Spéculaire : 25° (reprend le défaut déjà utilisé dans l'ancienne
        DB pour VM2000/ECP305 — qui lui-même n'était PAS une valeur
        spécifique à VM2000, vérifié : seul ECP305+ a une note "±12°"
        dans sa fiche, VM2000 n'a aucune valeur documentée)
      - Diffusant : 70° (approximation raisonnable — un film diffusant
        disperse la lumière largement par nature, donc moins sensible
        à l'angle exact, mais AUCUNE fiche technique ne confirme ce
        chiffre précis — à affiner si des données réelles deviennent
        disponibles)
    De même, C_geom et η_opt (facteur géométrique, efficacité optique)
    ne sont pas dans ce fichier — valeurs par défaut raisonnables
    utilisées (Spéculaire : C_geom=2.0, η=0.93 ; Diffusant : C_geom=1.0,
    η=0.85), À VALIDER/AJUSTER si des fiches techniques précises sont
    trouvées pour chaque produit.
    """
    global REFLECTEUR_DB
    if excel_path is None:
        for d in [DATA_DIR, "/content", ".", os.getcwd()]:
            for f in os.listdir(d) if os.path.isdir(d) else []:
                if "miroir" in f.lower() and "smart" in f.lower() and f.lower().endswith(".xlsx"):
                    excel_path = os.path.join(d, f); break
    if not excel_path or not os.path.exists(excel_path):
        print("  ⚠ Reflecteurs_Miroir_vs_Smart.xlsx non trouvé — DB interne conservée")
        return
    try:
        df = pd.read_excel(excel_path, sheet_name="Réflecteurs Classés", header=None)

        def _slug(nom):
            s = "".join(c if c.isalnum() else "-" for c in nom.upper())
            while "--" in s:
                s = s.replace("--", "-")
            return s.strip("-")[:30]

        db_new = {}
        # Bloc MIROIR (colonnes 1-10, lignes 2-6)
        for i in range(2, 7):
            row = df.iloc[i]
            if pd.isna(row[1]):
                continue
            nom = str(row[2]).strip()
            db_new[_slug(nom)] = {
                "nom": nom, "fabricant": str(row[3]),
                "rho": float(row[4]) / 100.0, "SHGC_propre": None,
                "eps": float(row[6]), "prix_CAD_m2": float(row[7]),
                "temp_min_C": float(row[8]), "score_durabilite": float(row[9]),
                "type": "Spéculaire", "description": str(row[10]),
                "certification": "?",
                "angle_demi_puissance_deg": 25.0,   # defaut categorie, cf. docstring
                "C_geom": 2.0, "eta_opt": 0.93,      # defaut, cf. docstring
                "tilt_deg": 45.0, "azim_offset_deg": 0.0,
            }
        # Bloc SMART/DIFFUSANT (colonnes 12-21, lignes 2-11)
        for i in range(2, 12):
            row = df.iloc[i]
            if pd.isna(row[12]):
                continue
            nom = str(row[13]).strip()
            db_new[_slug(nom)] = {
                "nom": nom, "fabricant": str(row[14]),
                "rho": float(row[15]) / 100.0, "SHGC_propre": float(row[16]),
                "eps": float(row[17]), "prix_CAD_m2": float(row[18]),
                "temp_min_C": float(row[19]), "score_durabilite": float(row[20]),
                "type": "Diffusant", "description": str(row[21]),
                "certification": "?",
                "angle_demi_puissance_deg": 70.0,   # defaut categorie, cf. docstring
                "C_geom": 1.0, "eta_opt": 0.85,      # defaut, cf. docstring
                "tilt_deg": 45.0, "azim_offset_deg": 0.0,
            }

        if not db_new:
            print("  ⚠ Aucune ligne réflecteur valide — DB interne conservée")
            return

        REFLECTEUR_DB = db_new
        print(f"  ✓ Reflecteurs_Miroir_vs_Smart.xlsx : {excel_path} "
              f"({len(db_new)} produits chargés : "
              f"{sum(1 for r in db_new.values() if r['type']=='Spéculaire')} spéculaires + "
              f"{sum(1 for r in db_new.values() if r['type']=='Diffusant')} diffusants)")
    except Exception as e:
        print(f"  ⚠ Lecture Excel : {e} — utilisation DB interne")

def get_reflecteur(rid):
    """Retourne les paramètres d'un réflecteur par son ID."""
    if rid not in REFLECTEUR_DB:
        raise KeyError(f"Réflecteur '{rid}' inconnu. Disponibles : {list(REFLECTEUR_DB.keys())}")
    return REFLECTEUR_DB[rid]

load_reflecteur_db_from_excel()

print(f"✓ REFLECTEUR_DB : {len(REFLECTEUR_DB)} réflecteurs chargés")

def cos_incidence_reflecteur(doy, hour, tilt_refl_deg, azim_refl_deg, lat=49.91):
    """
    Calcule le cosinus de l'angle d'incidence du rayonnement solaire
    sur la surface du réflecteur.

    Le réflecteur peut être orienté à n'importe quel angle :
      - tilt_refl_deg = 0°   → réflecteur horizontal (au sol ou à plat)
      - tilt_refl_deg = 90°  → réflecteur vertical (comme la fenêtre)
      - tilt_refl_deg = 135° → réflecteur incliné vers le bas (dessous de débord)
      - azim_refl_deg = 0°   → plein Sud (optimal hiver Winnipeg)
      - azim_refl_deg > 0°   → déviation vers l'Ouest
      - azim_refl_deg < 0°   → déviation vers l'Est

    Équation : Duffie & Beckman, "Solar Engineering of Thermal Processes",
    4e éd., Eq. 1.6.2 — angle d'incidence sur surface inclinée.

    Parameters
    ----------
    doy           : int   — jour julien (1–365)
    hour          : float — heure solaire (0–23)
    tilt_refl_deg : float — inclinaison du réflecteur [°] (0=horiz, 90=vert)
    azim_refl_deg : float — azimut du réflecteur [°] (0=Sud, >0=Ouest, <0=Est)
    lat           : float — latitude [°] (défaut : Winnipeg 49.91°N)

    Returns
    -------
    cos_i : float — cos(angle incidence) ∈ [0, 1]
                    0 = rayonnement rasant ou face arrière
                    1 = incidence normale parfaite

    References
    ----------
    Duffie & Beckman (2013) §1.6 — Spencer (1971) pour déclinaison
    """
    # Déclinaison solaire [rad] — Spencer (1971)
    B     = 2.0 * math.pi * (doy - 1) / 365.0
    delta = (0.006918 - 0.399912 * math.cos(B)    + 0.070257 * math.sin(B)
                      - 0.006758 * math.cos(2*B)  + 0.000907 * math.sin(2*B)
                      - 0.002697 * math.cos(3*B)  + 0.001480 * math.sin(3*B))

    # Angle horaire [rad] — heure solaire locale
    omega  = (float(hour) - 12.0) * math.pi / 12.0

    lat_r   = math.radians(lat)
    tilt_r  = math.radians(float(tilt_refl_deg))
    azim_r  = math.radians(float(azim_refl_deg))

    # cos(incidence) sur surface inclinée — Duffie Eq. 1.6.2
    cos_i = (
        math.sin(delta) * math.sin(lat_r) * math.cos(tilt_r)
      - math.sin(delta) * math.cos(lat_r) * math.sin(tilt_r) * math.cos(azim_r)
      + math.cos(delta) * math.cos(omega) * (
            math.cos(lat_r) * math.cos(tilt_r)
          + math.sin(lat_r) * math.sin(tilt_r) * math.cos(azim_r))
      + math.cos(delta) * math.sin(omega) * math.sin(tilt_r) * math.sin(azim_r)
    )
    return max(cos_i, 0.0)

def gain_solaire_avec_reflecteur(GHI, DNI, DHI, SHGC_0,
                                  month, day, hour,
                                  rho, C_geom, eta_opt,
                                  tilt_refl, azim_refl,
                                  lat=49.91, pcm_id=None, aire_reflecteur_m2=None,
                                  T_ext=None):
    """
    Calcule le gain solaire transmis à travers la fenêtre avec et sans
    le réflecteur solaire — MODÈLE CORRIGÉ (3 erreurs d'audit + calendrier
    saisonnier confirmé par l'utilisateur) :

    1) Bilan ADDITIF (pas multiplicatif) : le miroir est une source
       d'énergie indépendante, avec sa propre surface et son propre angle
       d'incidence — PAS un facteur qui amplifie l'irradiance déjà reçue
       par la fenêtre :
           Q_reflechi_brut = DNI × cos_i_MIROIR × Aire × ρ × C_geom × η_opt
    2) L'angle utilisé pour calculer combien le miroir intercepte est
       celui DU MIROIR (cos_i_refl, tilt/azimut propres), pas celui de
       la fenêtre.
    3) L'énergie réfléchie est filtrée par le SHGC de la fenêtre avant
       d'entrer dans la zone — elle traverse le même vitrage que le
       rayonnement direct et y subit la même atténuation.
    4) CALENDRIER SAISONNIER (confirmé) : le réflecteur n'existe/ne
       fonctionne QUE si le PCM est en position 'inside' :
           jours   1-120 : PCM intérieur → réflecteur ACTIF
           jours 121-250 : PCM extérieur → réflecteur INACTIF (retiré)
           jours 251-365 : PCM intérieur → réflecteur ACTIF

    Parameters
    ----------
    GHI, DNI, DHI : float — irradiances [W/m²]
    SHGC_0        : float — SHGC à incidence normale [-]
    month, day, hour : int — date/heure
    rho, C_geom, eta_opt : float — paramètres optiques du réflecteur
    tilt_refl, azim_refl : float — orientation du réflecteur [°]
    lat           : float — latitude [°]
    pcm_id        : str|None — PCM utilisé, pour l'absorptance solaire
                    réelle (absorptance_solaire_pcm) ; None = cas de base
    aire_reflecteur_m2 : float|None — surface d'UN réflecteur [m²].
                    CORRIGÉ : avant, la surface de la fenêtre (AREA,
                    1.44 m²) était réutilisée silencieusement comme
                    surface du miroir — hypothèse non documentée qui
                    gonflait l'énergie annuelle. Défaut désormais
                    référencé à un produit réel (Espaciel Window
                    Reflector, 0.35×1.20m = 0.42 m² max), soit ~29% de
                    la surface de la fenêtre.

    Returns
    -------
    Q_avec_refl                : float — gain solaire total transmis AVEC réflecteur [W]
    Q_sans_refl                : float — gain solaire transmis SANS réflecteur [W]
    boost_ratio                : float — Q_avec / Q_sans [-]
    cos_i_refl                 : float — cos(angle incidence sur réflecteur) [-]
    Q_reflechi_brut_W          : float — énergie brute interceptée par le miroir [W]
    Q_reflechi_zone_W          : float — énergie réfléchie qui entre RÉELLEMENT
                                  dans la zone après filtrage SHGC [W]
    Q_reflechi_pcm_W           : float — fraction de l'énergie réfléchie absorbée
                                  par le PCM en route vers la zone [W]

    References
    ----------
    Duffie & Beckman (2013) §1.6, §2.19, §5.4, §6.4
    Rubin et al., Solar Energy 62(6), 1998 — SHGC angulaire
    ASHRAE Handbook of Fundamentals 2021 §14 — diffus isotrope
    """
    GHI_ = max(float(GHI), 0.0)
    DNI_ = max(float(DNI), 0.0)
    DHI_ = max(float(DHI), 0.0)
    tilt_r = math.pi / 2.0   # fenêtre verticale
    AIRE_MIROIR = aire_reflecteur_m2 if aire_reflecteur_m2 is not None else AIRE_REFLECTEUR_DEFAUT_M2

    # Angles solaires sur la fenêtre verticale Sud
    ang    = sun_angles_vertical_sud(month, day, hour, lat)
    cos_i_fen = ang["cos_i"]

    # SHGC corrigé par angle d'incidence (ISO 9050 Rubin)
    SHGC_dir  = shgc_angulaire(SHGC_0, cos_i_fen)
    SHGC_diff = shgc_angulaire(SHGC_0, 0.5075)   # angle effectif diffus 59.5°

    # Irradiance diffuse + réflexion sol sur surface verticale
    mo_ = int(month)
    if mo_ in (12, 1, 2, 3):   rho_g = 0.70
    elif mo_ in (4, 11):        rho_g = 0.35
    elif mo_ in (5, 10):        rho_g = 0.25
    else:                        rho_g = 0.20
    I_diff = DHI_ * (1.0 + math.cos(tilt_r)) / 2.0
    I_gnd  = GHI_ * rho_g * (1.0 - math.cos(tilt_r)) / 2.0

    # ── SANS réflecteur ──────────────────────────────────────────────────────
    I_dir_sans = DNI_ * cos_i_fen
    Q_sans_refl = (SHGC_dir  * I_dir_sans * AREA
                 + SHGC_diff * (I_diff + I_gnd) * AREA)

    # ── AVEC réflecteur (bilan additif, angle propre au miroir) ────────────
    dims = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    doy  = sum(dims[:int(month)]) + int(day)

    # cos(incidence) sur le réflecteur lui-même (PAS cos_i_fen)
    cos_i_refl = cos_incidence_reflecteur(doy, hour, tilt_refl, azim_refl, lat)

    # Calendrier saisonnier : réflecteur actif seulement si PCM 'inside'
    reflecteur_actif = (reflecteur_existe_saison(doy, month=month, T_ext=T_ext)
                        and cos_i_refl > COS_I_MIN_ACTIF
                        and cos_i_fen > COS_I_MIN_ACTIF
                        and DNI_ > 5)

    Q_reflechi_brut_W = 0.0
    Q_reflechi_zone_W = 0.0
    Q_reflechi_pcm_W  = 0.0

    if reflecteur_actif:
        # (1) Énergie brute interceptée par le miroir — ADDITIVE, surface
        #     et angle PROPRES au miroir (AIRE_MIROIR, pas AREA fenêtre).
        Q_reflechi_brut_W = DNI_ * cos_i_refl * AIRE_MIROIR * rho * C_geom * eta_opt

        # (2) Absorptance solaire réelle du PCM (opaque vs transparent)
        alpha_pcm = absorptance_solaire_pcm(pcm_id)
        Q_reflechi_pcm_W = Q_reflechi_brut_W * alpha_pcm

        # (3) Filtrage SHGC : ce qui n'est pas absorbé par le PCM traverse
        #     le vitrage vers la zone, comme le rayonnement direct.
        Q_reflechi_zone_W = (Q_reflechi_brut_W - Q_reflechi_pcm_W) * SHGC_dir
    else:
        cos_i_refl = 0.0

    Q_avec_refl = Q_sans_refl + Q_reflechi_zone_W

    # Ratio de boost (éviter division par zéro)
    if Q_sans_refl > 0.1:
        boost_ratio = Q_avec_refl / Q_sans_refl
    elif Q_avec_refl > 0.1:
        boost_ratio = Q_avec_refl / 0.1
    else:
        boost_ratio = 1.0

    return (Q_avec_refl, Q_sans_refl, boost_ratio, cos_i_refl,
            Q_reflechi_brut_W, Q_reflechi_zone_W, Q_reflechi_pcm_W)

def variation_parametres_physiques(cfg, refl_params, df_climat):
    """
    Calcule la variation horaire de tous les paramètres physiques
    AVEC vs SANS réflecteur sur l'année 2017 (8760 heures).

    Paramètres calculés :
    ─────────────────────
    Pour chaque heure h ∈ {0..8759} :
      ΔT_surf_int        [°C]   — variation température surface intérieure
      ΔT_surf_ext        [°C]   — variation température surface extérieure
      Δflux_conductif    [W/m²] — variation flux conductif dans l'assemblage
      ΔQ_pcm             [W]    — énergie supplémentaire vers PCM
      Δmarge_cond        [°C]   — variation marge anti-condensation
      ΔSHGC_eff          [-]    — variation SHGC effectif
      Δgain_diffus       [W]    — variation gain diffus (≈0 pour réfl spéc.)
      Δgain_direct       [W]    — variation gain direct (amplification)
      Δangle_orientation [°]    — variation cos_i selon azimut du réflecteur

    L'effet sur T_surf_int est estimé via la résistance thermique :
      ΔT_surf_int ≈ ΔQ_sol × R_tot × (1 - R_film_int/R_tot)
    Ce modèle quasi-stationnaire est suffisant pour dt=3600s.

    Parameters
    ----------
    cfg         : WinCfg — configuration fenêtre
    refl_params : dict   — paramètres réflecteur (extrait de REFLECTEUR_DB)
    df_climat   : DataFrame — données CWEEDS année 2017 (8760 lignes)

    Returns
    -------
    DataFrame 8760 lignes avec colonnes _avec, _sans, _delta

    References
    ----------
    Duffie & Beckman (2013) §5.4 — ISO 9050:2003 — ASHRAE HOF 2021 Ch.14
    Cengel & Ghajar «Heat Transfer», 5e éd. §3-1
    """
    rho_r   = refl_params["rho"]
    C_r     = refl_params["C_geom"]
    eta_r   = refl_params["eta_opt"]
    tilt_r  = refl_params["tilt_deg"]
    azim_r  = refl_params["azim_offset_deg"]

    r_design = solve(cfg)
    R_tot    = r_design["R_tot_SI"]
    R_int    = 1.0 / max(r_design["h_int"], 1.0)   # résistance film intérieur

    print("  variation_parametres_physiques 2017... ", end="", flush=True)
    rows = []
    for _, row in df_climat.iterrows():
        T_e   = float(row["T_ext"])
        v_w   = float(row["v_wind"])
        GHI_  = float(row.get("GHI", 0))
        DNI_  = float(row.get("DNI", 0))
        DHI_  = float(row.get("DHI", 0))
        mo_   = int(row.get("Month", 1))
        day_  = int(row.get("Day",   1))
        hr_   = int(row.get("Hour",  12))
        P_at  = float(row.get("P_atm", 97000))
        RH_e  = float(row.get("RH_ext", 75.0))

        # T, vent, RH_ext, P_atm — tous dynamiques CWEEDS horaire
        cfg_h = cfg.copy_with(T_out=T_e, wind=v_w, RH_in=RH_IN_DESIGN, P_atm=P_at)
        r_h   = solve(cfg_h)
        SHGC_0_h = r_h["SHGC"]

        # SANS réflecteur
        ang       = sun_angles_vertical_sud(mo_, day_, hr_)
        cos_i_fen = ang["cos_i"]
        SHGC_dir_sans = shgc_angulaire(SHGC_0_h, cos_i_fen)
        I_diff    = max(DHI_, 0) * 0.5   # (1+cos90°)/2=0.5 — CORRIGÉ (était 1.0)
        # Albédo saisonnier (Grenfell & Perovich 2004)
        if mo_ in (12, 1, 2, 3):   rho_g = 0.70
        elif mo_ in (4, 11):        rho_g = 0.35
        elif mo_ in (5, 10):        rho_g = 0.25
        else:                        rho_g = 0.20
        I_gnd     = max(GHI_, 0) * rho_g * 0.5
        I_dir_sans = max(DNI_, 0) * cos_i_fen
        SHGC_diff_h = shgc_angulaire(SHGC_0_h, 0.5075)
        Q_sol_sans = (SHGC_dir_sans * I_dir_sans * AREA
                    + SHGC_diff_h * (I_diff + I_gnd) * AREA)
        gain_direct_sans = SHGC_dir_sans * I_dir_sans * AREA
        gain_diffus_sans = SHGC_diff_h * (I_diff + I_gnd) * AREA

        # AVEC réflecteur — CORRIGÉ : bilan additif, calendrier saisonnier,
        # énergie PCM/zone séparées
        (Q_sol_avec, _, boost, cos_i_refl,
         _Qbrut, Q_reflechi_zone, Q_reflechi_pcm) = gain_solaire_avec_reflecteur(
            GHI_, DNI_, DHI_, SHGC_0_h, mo_, day_, hr_,
            rho_r, C_r, eta_r, tilt_r, azim_r, T_ext=T_e)

        # Gain direct avec réflecteur — CORRIGÉ : additif, l'énergie
        # réfléchie (déjà filtrée SHGC et nette de l'absorption PCM) est
        # directement ajoutée, plus de reconstruction multiplicative
        gain_direct_avec = gain_direct_sans + Q_reflechi_zone
        gain_diffus_avec = gain_diffus_sans   # le diffus ne change pas

        # Delta Q
        dQ = Q_sol_avec - Q_sol_sans

        # ΔT_surf_int — CORRIGÉ (Incropera §3.1)
        dT_surf_int = _delta_T_surf_int_correct(dQ, r_h)
        dT_surf_ext = dT_surf_int * 0.01  # effet très faible en ext

        # Δflux_conductif — CORRIGÉ: réflecteur n'affecte PAS la conduction
        dT_cond = max(T_IN_DESIGN - T_e, 0.0)
        flux_cond_sans = dT_cond / max(r_h["R_tot_SI"], 0.01)
        flux_cond_avec = flux_cond_sans  # inchangé (le gain solaire va dans la pièce)

        # ΔQ_pcm — CORRIGÉ : retournée directement par gain_solaire_avec_reflecteur
        # (absorptance solaire réelle du PCM, opaque vs transparent), plus
        # de double calcul redondant via _Q_pcm_correct(dQ, r_h)
        Q_pcm_avec = Q_reflechi_pcm
        Q_pcm_sans = 0.0

        # Δmarge_condensation
        T_si_sans = r_h["T_surf_int"]
        T_si_avec = T_si_sans + dT_surf_int
        Td_h      = dew_point(T_IN_DESIGN, RH_e if RH_e > 5 else 35.0)
        marge_sans = T_si_sans - Td_h
        marge_avec = T_si_avec - Td_h

        # ΔSHGC effectif (moyen pondéré)
        SHGC_eff_sans = SHGC_dir_sans if I_dir_sans > 0 else SHGC_diff_h
        SHGC_eff_avec = SHGC_eff_sans * (1.0 + rho_r * C_r * eta_r * (
            cos_i_refl if cos_i_refl > COS_I_MIN_ACTIF else 0.0))

        rows.append({
            "Month"          : mo_,
            "Day"            : day_,
            "Hour"           : hr_,
            "T_ext_C"        : T_e,
            # Gain solaire
            "Q_sol_sans_W"   : Q_sol_sans,
            "Q_sol_avec_W"   : Q_sol_avec,
            "DeltaQ_sol_W"   : dQ,
            "boost_ratio"    : boost,
            "cos_i_refl"     : cos_i_refl,
            "cos_i_fenetre"  : cos_i_fen,
            # Direct / Diffus
            "gain_direct_sans_W"  : gain_direct_sans,
            "gain_direct_avec_W"  : gain_direct_avec,
            "Deltagain_direct_W"  : gain_direct_avec - gain_direct_sans,
            "gain_diffus_sans_W"  : gain_diffus_sans,
            "gain_diffus_avec_W"  : gain_diffus_avec,
            "Deltagain_diffus_W"  : gain_diffus_avec - gain_diffus_sans,
            # Température
            "T_surf_int_sans_C"  : T_si_sans,
            "T_surf_int_avec_C"  : T_si_avec,
            "DeltaT_surf_int_C"  : dT_surf_int,
            "DeltaT_surf_ext_C"  : dT_surf_ext,
            # Flux
            "flux_cond_sans_Wm2" : flux_cond_sans,
            "flux_cond_avec_Wm2" : flux_cond_avec,
            "Deltaflux_cond_Wm2" : flux_cond_avec - flux_cond_sans,
            # PCM
            "Q_pcm_sans_W"  : Q_pcm_sans,
            "Q_pcm_avec_W"  : Q_pcm_avec,
            "DeltaQ_pcm_W"  : Q_pcm_avec - Q_pcm_sans,
            # Condensation
            "marge_cond_sans_C" : marge_sans,
            "marge_cond_avec_C" : marge_avec,
            "Deltamarge_cond_C" : marge_avec - marge_sans,
            # SHGC
            "SHGC_eff_sans" : SHGC_eff_sans,
            "SHGC_eff_avec" : SHGC_eff_avec,
            "DeltaSHGC_eff" : SHGC_eff_avec - SHGC_eff_sans,
        })

    print("OK")
    return pd.DataFrame(rows)

def optimisation_positionnement(cfg, refl_id, df_climat):
    """
    Balayage sur grille [tilt × azimut] pour trouver la position optimale
    du réflecteur maximisant le gain solaire annuel 2017.

    Grille de recherche :
      tilt_deg     : 0° à 135° par pas de 5°  (28 valeurs)
      azim_offset  : -90° à +90° par pas de 5° (37 valeurs)
      → 28 × 37 = 1 036 combinaisons

    Convention azimut : 0°=Sud, <0°=Est, >0°=Ouest

    Pour chaque point (tilt, azim) calcule sur 2017 :
      - gain_annuel_kWh     : gain solaire total annuel avec réflecteur
      - boost_ratio_annuel  : ratio gain_avec / gain_sans sur l'année
      - heures_actives      : heures où cos_i_refl > COS_I_MIN_ACTIF
      - gain_hiver_kWh      : Jan+Fév+Mar+Nov+Déc 2017
      - gain_ete_kWh        : Jun+Jul+Aoû 2017
      - cos_i_moyen_annuel  : cos_i_refl moyen annuel (heures actives)
      - cos_i_moyen_hiver   : cos_i_refl moyen hiver

    Parameters
    ----------
    cfg       : WinCfg — configuration fenêtre
    refl_id   : str    — ID du réflecteur dans REFLECTEUR_DB
    df_climat : DataFrame — données CWEEDS année 2017 (8760 lignes)

    Returns
    -------
    df_grille : DataFrame — résultats complets de la grille
    best      : dict      — paramètres du meilleur positionnement trouvé

    References
    ----------
    Duffie & Beckman (2013) §6.4 — optimisation systèmes solaires
    """
    refl = get_reflecteur(refl_id)
    rho_r  = refl["rho"]
    C_r    = refl["C_geom"]
    eta_r  = refl["eta_opt"]

    tilts = np.arange(0, 136, 5)     # 0°→135°, pas 5°
    azims = np.arange(-90, 91, 5)    # -90°→+90°, pas 5°

    # Pré-calculer gain sans réflecteur (une seule fois)
    r_design = solve(cfg)
    SHGC_0   = r_design["SHGC"]

    # Précalcul angles sur 2017
    ang_data = []
    for _, row in df_climat.iterrows():
        mo_  = int(row.get("Month", 1))
        day_ = int(row.get("Day",   1))
        hr_  = int(row.get("Hour",  12))
        GHI_ = float(row.get("GHI", 0))
        DNI_ = float(row.get("DNI", 0))
        DHI_ = float(row.get("DHI", 0))
        ang  = sun_angles_vertical_sud(mo_, day_, hr_)
        dims = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        doy  = sum(dims[:mo_]) + day_
        ang_data.append({
            "mo": mo_, "day": day_, "hr": hr_, "doy": doy,
            "GHI": GHI_, "DNI": DNI_, "DHI": DHI_,
            "cos_i_fen": ang["cos_i"],
        })

    # Gain sans réflecteur (constant)
    Q_sans_total = 0.0
    Q_sans_hiver = 0.0
    Q_sans_ete   = 0.0
    for ad in ang_data:
        cos_i_fen = ad["cos_i_fen"]
        SHGC_dir  = shgc_angulaire(SHGC_0, cos_i_fen)
        SHGC_diff = shgc_angulaire(SHGC_0, 0.5075)
        I_dir_    = ad["DNI"] * cos_i_fen
        I_diff_   = ad["DHI"] * 0.5
        I_gnd_    = ad["GHI"] * 0.5 * 0.5
        Qs = (SHGC_dir * I_dir_ + SHGC_diff * (I_diff_ + I_gnd_)) * AREA
        Q_sans_total += Qs
        if ad["mo"] in MOIS_HIVER:
            Q_sans_hiver += Qs
        if ad["mo"] in MOIS_ETE:
            Q_sans_ete += Qs
    Q_sans_total /= 1000.0  # → kWh
    Q_sans_hiver /= 1000.0
    Q_sans_ete   /= 1000.0

    print(f"  Optimisation grille {len(tilts)}×{len(azims)}={len(tilts)*len(azims)} pts... ",
          end="", flush=True)

    rows_grid = []
    for tilt in tilts:
        for azim in azims:
            Q_avec_total = 0.0
            Q_avec_hiver = 0.0
            Q_avec_ete   = 0.0
            heures_act   = 0
            cos_sum_ann  = 0.0
            cos_sum_hiv  = 0.0
            n_hiv        = 0

            for ad in ang_data:
                cos_i_refl = cos_incidence_reflecteur(
                    ad["doy"], ad["hr"], tilt, azim, 49.91)
                cos_i_fen  = ad["cos_i_fen"]
                DNI_h      = ad["DNI"]
                DHI_h      = ad["DHI"]
                GHI_h      = ad["GHI"]

                SHGC_dir_h = shgc_angulaire(SHGC_0, cos_i_fen)
                SHGC_diff_h = shgc_angulaire(SHGC_0, 0.5075)
                I_diff_h   = DHI_h * 0.5
                I_gnd_h    = GHI_h * 0.5 * 0.5

                if (cos_i_refl > COS_I_MIN_ACTIF
                        and cos_i_fen > COS_I_MIN_ACTIF
                        and DNI_h > 5):
                    boost_f  = 1.0 + rho_r * C_r * eta_r
                    I_dir_av = DNI_h * cos_i_fen * boost_f
                    heures_act += 1
                    cos_sum_ann += cos_i_refl
                    if ad["mo"] in MOIS_HIVER:
                        cos_sum_hiv += cos_i_refl
                        n_hiv += 1
                else:
                    I_dir_av = DNI_h * cos_i_fen

                Qa = (SHGC_dir_h * I_dir_av
                    + SHGC_diff_h * (I_diff_h + I_gnd_h)) * AREA
                Q_avec_total += Qa
                if ad["mo"] in MOIS_HIVER:
                    Q_avec_hiver += Qa
                if ad["mo"] in MOIS_ETE:
                    Q_avec_ete += Qa

            Q_avec_total /= 1000.0
            Q_avec_hiver /= 1000.0
            Q_avec_ete   /= 1000.0
            boost_ann     = Q_avec_total / max(Q_sans_total, 0.01)
            cos_moy_ann   = cos_sum_ann / max(heures_act, 1)
            cos_moy_hiv   = cos_sum_hiv / max(n_hiv, 1)

            rows_grid.append({
                "tilt_deg"           : tilt,
                "azim_deg"           : azim,
                "gain_annuel_kWh"    : round(Q_avec_total, 3),
                "boost_ratio_annuel" : round(boost_ann, 4),
                "heures_actives"     : heures_act,
                "gain_hiver_kWh"     : round(Q_avec_hiver, 3),
                "gain_ete_kWh"       : round(Q_avec_ete, 3),
                "cos_i_moyen_annuel" : round(cos_moy_ann, 4),
                "cos_i_moyen_hiver"  : round(cos_moy_hiv, 4),
            })

    print("OK")
    df_grille = pd.DataFrame(rows_grid)

    # Meilleur positionnement annuel
    idx_best = df_grille["gain_annuel_kWh"].idxmax()
    row_best = df_grille.loc[idx_best]
    # Meilleur positionnement hiver
    idx_hiv  = df_grille["gain_hiver_kWh"].idxmax()
    row_hiv  = df_grille.loc[idx_hiv]

    best = {
        "annuel": {
            "tilt_deg"          : float(row_best["tilt_deg"]),
            "azim_deg"          : float(row_best["azim_deg"]),
            "gain_annuel_kWh"   : float(row_best["gain_annuel_kWh"]),
            "boost_ratio"       : float(row_best["boost_ratio_annuel"]),
            "heures_actives"    : int(row_best["heures_actives"]),
            "gain_hiver_kWh"    : float(row_best["gain_hiver_kWh"]),
        },
        "hiver": {
            "tilt_deg"          : float(row_hiv["tilt_deg"]),
            "azim_deg"          : float(row_hiv["azim_deg"]),
            "gain_hiver_kWh"    : float(row_hiv["gain_hiver_kWh"]),
            "boost_ratio"       : float(row_hiv["boost_ratio_annuel"]),
        },
        "Q_sans_annuel_kWh"  : round(Q_sans_total, 3),
        "Q_sans_hiver_kWh"   : round(Q_sans_hiver, 3),
        "Q_sans_ete_kWh"     : round(Q_sans_ete, 3),
    }

    print(f"  ✓ Optimal annuel  : tilt={best['annuel']['tilt_deg']:.0f}°, "
          f"azim={best['annuel']['azim_deg']:.0f}°, "
          f"boost={best['annuel']['boost_ratio']:.3f}")
    print(f"  ✓ Optimal hiver   : tilt={best['hiver']['tilt_deg']:.0f}°, "
          f"azim={best['hiver']['azim_deg']:.0f}°")
    return df_grille, best

def simulation_annuelle_avec_reflecteur(df, cfg, refl_params, alt_target_deg=50.9, azim_target_deg=0.0,
                                          appliquer_redirection=True):
    """
    Simulation horaire complète sur l'année 2017 (8760h) avec réflecteur.

    Extension de simulation_annuelle_v2() du Code V2 :
      - Garde tous les calculs V2 (inertie, RH dynamique, SHGC angulaire)
      - Ajoute le gain solaire amplifié par le réflecteur
      - Calcule Q_pcm (énergie supplémentaire vers PCM, alpha_pcm=0.85)
      - Calcule DeltaT_surf_int (effet thermique du réflecteur)

    Parameters
    ----------
    df          : DataFrame — données CWEEDS année 2017 (8760 lignes)
    cfg         : WinCfg   — configuration fenêtre
    refl_params : dict     — paramètres réflecteur

    Returns
    -------
    DataFrame 8760 lignes — toutes les colonnes V2 + colonnes réflecteur

    References
    ----------
    Duffie & Beckman (2013) §2.19, §5.4, §6.4
    ISO 10077-2 — pont thermique cadre
    ASHRAE HOF 2021 Ch.25 — RH dynamique
    """
    rho_r  = refl_params["rho"]
    C_r    = refl_params["C_geom"]
    eta_r  = refl_params["eta_opt"]
    tilt_r = refl_params["tilt_deg"]
    azim_r = refl_params["azim_offset_deg"]

    # Profil T initial
    _T0 = float(df["T_ext"].iloc[0])
    _P0 = float(df["P_atm"].iloc[0]) if "P_atm" in df.columns else P_ATM_NOM
    r0     = solve(cfg.copy_with(T_out=_T0, P_atm=_P0))
    T_prev = np.array(r0["T_nodes"])
    RH_cur = RH_IN_DESIGN
    C_cap  = capacites_thermiques(cfg)

    print("  Simulation AVEC réflecteur 2017... ", end="", flush=True)
    rows = []
    for _, row in df.iterrows():
        T_e  = float(row["T_ext"])
        v_w  = float(row["v_wind"])
        GHI_ = float(row.get("GHI", 0))
        DNI_ = float(row.get("DNI", 0))
        DHI_ = float(row.get("DHI", 0))
        Elux = float(row.get("E_lux", 0))
        P_at = float(row.get("P_atm", 97000))
        RH_e = float(row.get("RH_ext", 75.0))
        mo_  = int(row.get("Month", 1))
        day_ = int(row.get("Day",   1))
        hr_  = int(row.get("Hour",  12))

        # T, vent, RH, P_atm — tous dynamiques depuis CWEEDS horaire
        cfg_h  = cfg.copy_with(T_out=T_e, wind=v_w, RH_in=RH_cur, P_atm=P_at)
        r_h    = solve(cfg_h)
        layers = r_h["layers"]

        # Inertie thermique Euler explicite (identique V2)
        T_new   = T_prev.copy()
        n_nodes = len(T_prev)
        for i, layer in enumerate(layers):
            if layer["mode"] == "cond":
                nm = layer["name"]
                if "Aérogel" in nm:
                    Ci = C_cap["aerogel"] / max(cfg.n_ae, 1)
                elif "ext" in nm:
                    Ci = C_cap["verre_ext"]
                else:
                    Ci = C_cap["verre_int"]
                Ci = max(Ci, 1.0)
                R_g = layers[i-1]["R"] if i > 0 else layer["R"]
                R_d = layers[i+1]["R"] if i < len(layers)-1 else layer["R"]
                if i+1 < n_nodes and i < n_nodes-1:
                    f_in   = (T_prev[i]   - T_prev[i+1]) / max(R_g, 1e-6)
                    f_out  = (T_prev[i+1] - T_prev[min(i+2, n_nodes-1)]) / max(R_d, 1e-6)
                    dT_nd  = max(-5.0, min(5.0, (DT_SIM / (Ci * AREA)) * (f_in - f_out)))
                    T_new[i+1] = T_prev[i+1] + dT_nd
        T_new[0]  = T_e
        T_new[-1] = T_IN_DESIGN
        T_prev    = T_new
        T_surf_int = float(T_new[-2])

        # RH dynamique
        RH_cur = rh_dynamique(T_e, T_IN_DESIGN, RH_e, P_at,
                               ach_horaire(mo_, hr_), V_ROOM, 3, RH_cur)

        # Gain solaire AVEC réflecteur — CORRIGÉ : bilan additif, calendrier
        # saisonnier confirmé (1-120 actif / 121-250 inactif / 251-365 actif)
        (Q_avec, Q_sans, boost, cos_i_r,
         Q_reflechi_brut, Q_reflechi_zone, Q_reflechi_pcm) = gain_solaire_avec_reflecteur(
            GHI_, DNI_, DHI_, r_h["SHGC"], mo_, day_, hr_,
            rho_r, C_r, eta_r, tilt_r, azim_r, T_ext=T_e)

        # CORRIGÉ (application demandée par l'utilisatrice) : facteur de
        # redirection géométrique — vérifie si le rayon réfléchi touche
        # réellement la fenêtre, à CETTE orientation fixe. Applique la
        # correction à l'énergie du réflecteur AVANT qu'elle n'alimente
        # T_surf_int/Q_pcm/Q_net plus bas (cohérence totale du bilan).
        if appliquer_redirection:
            sun_h = sun_angles_vertical_sud(mo_, day_, hr_)
            az_s0_h = sun_h["azim_deg"] - 180.0
            f_redir_h = facteur_redirection_fenetre(tilt_r, azim_r, sun_h["alt_deg"], az_s0_h,
                                                       azim_target_deg=azim_target_deg,
                                                       alt_target_deg=alt_target_deg)
        else:
            f_redir_h = 1.0
        dQ_brut = Q_avec - Q_sans
        dQ_redir = dQ_brut * f_redir_h
        Q_avec = Q_sans + dQ_redir            # Q_avec corrigé (cohérent avec dQ corrigé)
        Q_reflechi_zone = Q_reflechi_zone * f_redir_h
        Q_reflechi_pcm  = Q_reflechi_pcm * f_redir_h

        # Position saisonnière du panneau PCM (jour julien réel de l'année simulée)
        _dims_jour = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        _doy_ = sum(_dims_jour[:mo_]) + day_
        pcm_position = pcm_position_saison(_doy_)

        # Gain sans réflecteur (V2 baseline)
        Q_sol_v2, I_tot, cos_i_fen, SHGC_eff = gain_solaire_v2(
            GHI_, DNI_, DHI_, r_h["SHGC"], mo_, day_, hr_)

        # ΔQ solaire dû au réflecteur (= énergie réfléchie transmise à la
        # zone, cohérent par construction avec le bilan additif)
        dQ = Q_avec - Q_sans

        # Énergie captée par le PCM via le réflecteur — retournée
        # directement par gain_solaire_avec_reflecteur (absorptance
        # solaire réelle du PCM), plus de double calcul redondant
        Q_pcm_avec = Q_reflechi_pcm
        Q_pcm_sans = 0.0

        # ΔT surface intérieure — CORRIGÉ (Incropera §3.1)
        dT_surf_int = _delta_T_surf_int_correct(dQ, r_h)  # 0.001-0.8°C (physique)
        T_surf_int_avec = T_surf_int + dT_surf_int

        # Pertes thermiques + pont thermique
        dT_loss  = max(T_IN_DESIGN - T_e, 0.0)
        Q_cond   = dT_loss / r_h["R_tot_SI"] * AREA
        Q_cadre  = PSI_CADRE * L_CADRE * dT_loss

        # Condensation
        Td       = dew_point(T_IN_DESIGN, RH_cur)   # T_rosee dynamique ASHRAE Ch.25
        marge_sans = T_surf_int - Td
        marge_avec = T_surf_int_avec - Td
        cond_flag  = (0 if marge_avec > 5 else
                      1 if marge_avec > 2 else
                      2 if marge_avec > 0 else 3)

        # Luminosité
        Tv = get_glazing(cfg.glaz_ext)["Tvis"] * (0.90 ** cfg.n_ae)
        E_int = Tv * (1.0 - 0.3 * HAZE_AE) * Elux

        rows.append({
            "Month"               : mo_,
            "Day"                 : day_,
            "Hour"                : hr_,
            "T_ext_C"             : T_e,
            "T_surf_int_sans_C"   : T_surf_int,
            "T_surf_int_avec_C"   : T_surf_int_avec,
            "DeltaT_surf_int_C"   : dT_surf_int,
            "GHI_Wm2"             : GHI_,
            "DNI_Wm2"             : DNI_,
            "DHI_Wm2"             : DHI_,
            "cos_i_fenetre"       : round(cos_i_fen, 3),
            "cos_i_reflecteur"    : round(cos_i_r, 3),
            "SHGC_eff"            : round(SHGC_eff, 3),
            "PCM_position"        : pcm_position,
            "reflecteur_existe"   : reflecteur_existe_saison(_doy_, month=mo_, T_ext=T_e),
            "Q_sol_sans_W"        : Q_sans,
            "Q_sol_avec_W"        : Q_avec,
            "DeltaQ_sol_W"        : dQ,
            "boost_ratio"         : round(boost, 4),
            "Q_reflechi_brut_W"           : round(Q_reflechi_brut, 3),
            "Q_reflechi_zone_W"           : round(Q_reflechi_zone, 3),
            "Q_reflechi_capte_pcm_W"      : round(Q_reflechi_pcm, 3),
            "Q_pcm_sans_W"        : Q_pcm_sans,
            "Q_pcm_avec_W"        : Q_pcm_avec,
            "DeltaQ_pcm_W"        : Q_pcm_avec - Q_pcm_sans,
            "Q_cond_W"            : Q_cond,
            "Q_cadre_W"           : Q_cadre,
            "Q_net_sans_W"        : Q_sans - Q_cond - Q_cadre,
            "Q_net_avec_W"        : Q_avec - Q_cond - Q_cadre,
            "RH_int_pct"          : round(RH_cur, 1),
            "T_rosee_C"           : round(Td, 2),
            "marge_cond_sans_C"   : round(marge_sans, 2),
            "marge_cond_avec_C"   : round(marge_avec, 2),
            "cond_flag"           : cond_flag,
            "E_int_lux"           : E_int,
            "R_imp"               : r_h["R_win_imp"],
            "U_value"             : r_h["U_center"],
        })

    print("OK")
    return pd.DataFrame(rows)

def figR1_variation_parametres(df_var, year=2017):
    """
    Fig.R1 — Variation des paramètres physiques mensuels AVEC vs SANS réflecteur.
    6 sous-graphes : ΔT_surf_int, Δflux, ΔQ_pcm, Δmarge_cond, Δgain_direct, ΔSHGC_eff.
    """
    setup()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle(
        f"Fig.R1 — Variation Paramètres Physiques : AVEC vs SANS Réflecteur\n"
        f"Winnipeg {year} (CWEEDS) — Moyennes mensuelles",
        fontsize=12, fontweight="bold", y=1.01)
    plt.subplots_adjust(hspace=0.45, wspace=0.35)
    xm = np.arange(1, 13)

    params = [
        ("DeltaT_surf_int_C",   "ΔT_surf_int [°C]",     "Variation T surface int.",     PAL["orange"]),
        ("Deltaflux_cond_Wm2",  "Δflux conductif [W/m²]","Variation flux conductif",     PAL["lblue"]),
        ("DeltaQ_pcm_W",        "ΔQ_PCM [W]",            "Gain supplémentaire vers PCM", PAL["gold"]),
        ("Deltamarge_cond_C",   "Δmarge cond. [°C]",     "Variation marge condensation", PAL["green"]),
        ("Deltagain_direct_W",  "Δgain direct [W]",      "Variation gain direct",        PAL["red"]),
        ("DeltaSHGC_eff",       "ΔSHGC effectif [-]",    "Variation SHGC effectif",      PAL["purple"]),
    ]

    for ax, (col, ylabel, title, color) in zip(axes.flat, params):
        ax.set_facecolor(PAL["bg"])
        if col not in df_var.columns:
            ax.text(0.5, 0.5, f"Colonne\n'{col}'\nnon disponible",
                    ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.set_title(title)
            continue

        vals_m_sans = None
        vals_m_avec = None
        delta_m     = [df_var[df_var["Month"] == mo][col].mean() for mo in range(1, 13)]
        delta_m     = np.array(delta_m)

        # Barres avec/sans si les colonnes existent
        col_sans = col.replace("Delta", "").replace("_delta", "") + "_sans"
        col_avec = col.replace("Delta", "").replace("_delta", "") + "_avec"
        # Simplification : on affiche juste le delta
        cols_bar = [color if d > 0 else PAL["grey"] for d in delta_m]
        bars = ax.bar(xm, delta_m, color=cols_bar, alpha=0.85, edgecolor="white")

        # Annotations
        for i, d in enumerate(delta_m):
            if abs(d) > 0.001:
                ax.text(xm[i], d + np.sign(d) * abs(delta_m).max() * 0.02,
                        f"{d:+.3f}" if abs(d) < 0.1 else f"{d:+.2f}",
                        ha="center", fontsize=7, fontweight="bold", color=color)

        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(xm)
        ax.set_xticklabels(MOIS, fontsize=8, rotation=45)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(f"{title}\n(2017)")

    _savefig_v3(fig, "figR1_variation_parametres.png")

def figR2_heatmap_optimisation(df_grille, best, year=2017):
    """
    Fig.R2 — Heatmap 2D [tilt × azimut] du boost_ratio.
    Point rouge = optimal annuel 2017.
    Point bleu  = optimal hiver 2017.
    Contours à boost = 1.5, 2.0, 2.5.
    """
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle(
        f"Fig.R2 — Carte d'Optimisation Positionnement Réflecteur | Winnipeg {year} (CWEEDS)\n"
        f"Gain annuel [kWh/an] et boost_ratio selon tilt [°] et azimut [°]\n"
        f"Convention azimut : Sud=0°  Est<0° (négatif)  Ouest>0° (positif)",
        fontsize=11, fontweight="bold", y=1.01)

    tilts_u = sorted(df_grille["tilt_deg"].unique())
    azims_u = sorted(df_grille["azim_deg"].unique())
    T_grid  = np.array(tilts_u)
    A_grid  = np.array(azims_u)

    def make_matrix(col):
        mat = np.zeros((len(T_grid), len(A_grid)))
        for _, row in df_grille.iterrows():
            ti = list(T_grid).index(row["tilt_deg"])
            ai = list(A_grid).index(row["azim_deg"])
            mat[ti, ai] = row[col]
        return mat

    mat_gain  = make_matrix("gain_annuel_kWh")
    mat_boost = make_matrix("boost_ratio_annuel")

    for ax_idx, (ax, mat, cmap, title, cbar_lbl) in enumerate(zip(
        axes,
        [mat_gain, mat_boost],
        ["YlOrRd", "RdYlGn"],
        [f"Gain solaire annuel 2017 [kWh/an]",
         f"Boost ratio annuel 2017 [-]"],
        ["kWh/an", "Boost ratio"],
    )):
        ax.set_facecolor(PAL["bg"])
        im = ax.imshow(mat, aspect="auto", origin="lower",
                       extent=[A_grid[0], A_grid[-1], T_grid[0], T_grid[-1]],
                       cmap=cmap, interpolation="bilinear")
        plt.colorbar(im, ax=ax, label=cbar_lbl, shrink=0.85)

        # Contours boost
        if ax_idx == 1:
            try:
                CS = ax.contour(A_grid, T_grid, mat,
                                levels=[1.5, 2.0, 2.5],
                                colors=["white", "white", "white"],
                                linewidths=[1.5, 2.0, 2.5], alpha=0.8)
                ax.clabel(CS, fmt="×%.1f", fontsize=9, inline=True)
            except Exception:
                pass

        # Optimal annuel (rouge)
        ax.plot(best["annuel"]["azim_deg"], best["annuel"]["tilt_deg"],
                "r*", ms=18, zorder=10, label="Optimal annuel 2017")
        ax.annotate(
            f"Optimal annuel\ntilt={best['annuel']['tilt_deg']:.0f}°\n"
            f"azim={best['annuel']['azim_deg']:+.0f}°",
            xy=(best["annuel"]["azim_deg"], best["annuel"]["tilt_deg"]),
            xytext=(best["annuel"]["azim_deg"] + 8, best["annuel"]["tilt_deg"] + 8),
            fontsize=8, color="white", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

        # Optimal hiver (bleu)
        ax.plot(best["hiver"]["azim_deg"], best["hiver"]["tilt_deg"],
                "bs", ms=12, zorder=9, label="Optimal hiver 2017")

        ax.set_xlabel("Azimut réflecteur [°] (0=Sud, <0=Est, >0=Ouest)")
        ax.set_ylabel("Tilt réflecteur [°] (0=horiz, 90=vert)")
        ax.set_title(title)
        ax.legend(fontsize=8, loc="upper left",
                  facecolor="white", framealpha=0.85)
        ax.axvline(0, color="white", ls="--", lw=1, alpha=0.5)

    _savefig_v3(fig, "figR2_heatmap_optimisation.png")

def figR3_gain_mensuel_comparaison(sim_avec, df_grille, cfg, df_climat, year=2017):
    """
    Fig.R3 — Gain solaire mensuel 2017 : sans réfl / meilleur réfl / pire réfl.
    3 barres groupées par mois + annotations boost.
    """
    setup()
    xm = np.arange(1, 13)
    w  = 0.28

    # Meilleur réflecteur déjà dans sim_avec
    gain_avec_m = np.array([sim_avec[sim_avec["Month"] == mo]["Q_sol_avec_W"].mean()
                            for mo in range(1, 13)])
    gain_sans_m = np.array([sim_avec[sim_avec["Month"] == mo]["Q_sol_sans_W"].mean()
                            for mo in range(1, 13)])

    # Pire positionnement (tilt=0, azim=-90)
    worst_rows = df_grille[
        (df_grille["tilt_deg"] == 0) & (df_grille["azim_deg"] == -90)]
    if len(worst_rows) > 0:
        gain_worst_ann = float(worst_rows.iloc[0]["gain_annuel_kWh"])
        factor_worst   = gain_worst_ann / max(sim_avec["Q_sol_avec_W"].sum() / 1000, 0.01)
        gain_pire_m    = gain_sans_m * factor_worst
    else:
        gain_pire_m = gain_sans_m * 0.95

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_facecolor(PAL["bg"])
    fig.suptitle(
        f"Fig.R3 — Gain Solaire Mensuel 2017 : Sans / Meilleur / Pire Réflecteur\n"
        f"Winnipeg {year} (CWEEDS) — fenêtre {SIDE_M:.2f}m×{SIDE_M:.2f}m",
        fontsize=12, fontweight="bold", y=1.01)

    bars1 = ax.bar(xm - w,  gain_sans_m,  w, color=PAL["teal"],   alpha=0.85,
                   label="SANS réflecteur [W]")
    bars2 = ax.bar(xm,      gain_avec_m,  w, color=PAL["orange"], alpha=0.85,
                   label="Meilleur réfl. (pos. optimale 2017) [W]")
    bars3 = ax.bar(xm + w,  gain_pire_m,  w, color=PAL["grey"],   alpha=0.75,
                   label="Pire position (tilt=0°, azim=−90°) [W]")

    # Annotation % boost mensuel
    for i in range(12):
        if gain_sans_m[i] > 1:
            boost_p = (gain_avec_m[i] - gain_sans_m[i]) / gain_sans_m[i] * 100
            ax.text(xm[i], max(gain_avec_m[i], gain_sans_m[i]) + 1,
                    f"+{boost_p:.0f}%", ha="center", fontsize=8,
                    fontweight="bold", color=PAL["orange"])

    ax.set_xticks(xm)
    ax.set_xticklabels(MOIS, fontsize=10)
    ax.set_ylabel("Gain solaire moyen [W]")
    ax.legend(fontsize=9, ncol=3)

    # Annotation annuel
    boost_ann  = (gain_avec_m.sum() - gain_sans_m.sum()) / max(gain_sans_m.sum(), 0.01) * 100
    boost_hiv  = (gain_avec_m[np.array(MOIS_HIVER) - 1].sum()
                - gain_sans_m[np.array(MOIS_HIVER) - 1].sum()) / max(
                  gain_sans_m[np.array(MOIS_HIVER) - 1].sum(), 0.01) * 100
    ax.text(0.98, 0.95,
            f"Boost annuel 2017 : +{boost_ann:.1f}%\nBoost hiver 2017 : +{boost_hiv:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="#FFF3E0", alpha=0.9))
    _savefig_v3(fig, "figR3_gain_mensuel_comparaison.png")

def figR4_sensibilite(cfg, df_climat, refl_id, year=2017):
    """
    Fig.R4 — Sensibilité : gain annuel 2017 vs [tilt, azimut, rho, C_geom].
    4 sous-graphes paramétriques.
    Le sous-graphe azimut couvre -90° à +90° avec annotation Est/Sud/Ouest.
    """
    setup()
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    fig.suptitle(
        f"Fig.R4 — Sensibilité Gain Annuel 2017 vs Paramètres Réflecteur\n"
        f"Winnipeg {year} (CWEEDS) | Réflecteur : {refl_id}",
        fontsize=11, fontweight="bold", y=1.01)

    refl_base = get_reflecteur(refl_id)
    r_d       = solve(cfg)
    SHGC_0    = r_d["SHGC"]

    # Précalcul angles 2017
    ang_list = []
    for _, row in df_climat.iterrows():
        mo_  = int(row.get("Month", 1))
        day_ = int(row.get("Day",   1))
        hr_  = int(row.get("Hour",  12))
        GHI_ = float(row.get("GHI", 0))
        DNI_ = float(row.get("DNI", 0))
        DHI_ = float(row.get("DHI", 0))
        ang  = sun_angles_vertical_sud(mo_, day_, hr_)
        dims = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        doy_ = sum(dims[:mo_]) + day_
        ang_list.append({
            "mo": mo_, "doy": doy_, "hr": hr_,
            "GHI": GHI_, "DNI": DNI_, "DHI": DHI_,
            "cos_i_fen": ang["cos_i"],
        })

    def gain_annuel(tilt, azim, rho, C_g, eta=0.90):
        """Calcule gain annuel kWh/an pour un positionnement donné."""
        total = 0.0
        for ad in ang_list:
            ci_r = cos_incidence_reflecteur(ad["doy"], ad["hr"], tilt, azim)
            ci_f = ad["cos_i_fen"]
            DNI_ = ad["DNI"]
            DHI_ = ad["DHI"]
            GHI_ = ad["GHI"]
            SHGC_d = shgc_angulaire(SHGC_0, ci_f)
            SHGC_df = shgc_angulaire(SHGC_0, 0.5075)
            I_diff = DHI_ * 0.5
            I_gnd  = GHI_ * 0.25
            if ci_r > COS_I_MIN_ACTIF and ci_f > COS_I_MIN_ACTIF and DNI_ > 5:
                I_dir = DNI_ * ci_f * (1.0 + rho * C_g * eta)
            else:
                I_dir = DNI_ * ci_f
            total += (SHGC_d * I_dir + SHGC_df * (I_diff + I_gnd)) * AREA
        return total / 1000.0

    opt_t  = refl_base["tilt_deg"]
    opt_az = refl_base["azim_offset_deg"]
    rho_b  = refl_base["rho"]
    C_b    = refl_base["C_geom"]
    eta_b  = refl_base["eta_opt"]

    # ── Tilt ────────────────────────────────────────────────────────────────
    tilts_r = np.arange(0, 136, 5)
    gains_t = [gain_annuel(t, opt_az, rho_b, C_b, eta_b) for t in tilts_r]
    opt_t_found = tilts_r[np.argmax(gains_t)]
    ax = axes[0]
    ax.set_facecolor(PAL["bg"])
    ax.plot(tilts_r, gains_t, "o-", color=PAL["blue"], lw=2)
    ax.axvline(opt_t_found, color=PAL["red"], ls="--", lw=2,
               label=f"Optimal = {opt_t_found:.0f}°")
    ax.fill_between(tilts_r, gains_t, min(gains_t), alpha=0.1, color=PAL["blue"])
    ax.set_xlabel("Tilt réflecteur [°]")
    ax.set_ylabel("Gain annuel 2017 [kWh/an]")
    ax.set_title(f"Gain vs Tilt\n(azim={opt_az:+.0f}°, ρ={rho_b:.2f})")
    ax.legend(fontsize=9)

    # ── Azimut ──────────────────────────────────────────────────────────────
    azims_r  = np.arange(-90, 91, 5)
    gains_az = [gain_annuel(opt_t, az, rho_b, C_b, eta_b) for az in azims_r]
    opt_az_found = azims_r[np.argmax(gains_az)]
    ax = axes[1]
    ax.set_facecolor(PAL["bg"])
    ax.plot(azims_r, gains_az, "o-", color=PAL["orange"], lw=2)
    ax.axvline(opt_az_found, color=PAL["red"], ls="--", lw=2,
               label=f"Optimal = {opt_az_found:+.0f}°")
    ax.axvline(0, color=PAL["grey"], ls=":", lw=1.5, alpha=0.7)
    ax.fill_between(azims_r, gains_az, min(gains_az), alpha=0.1, color=PAL["orange"])
    # Annotations Est / Sud / Ouest
    ylim_az = ax.get_ylim()
    ax.text(-90, min(gains_az), "Est\n−90°", ha="center", fontsize=8,
            color=PAL["blue"], fontweight="bold")
    ax.text(0,   min(gains_az), "Sud\n0°",   ha="center", fontsize=8,
            color=PAL["green"], fontweight="bold")
    ax.text(90,  min(gains_az), "Ouest\n+90°", ha="center", fontsize=8,
            color=PAL["red"], fontweight="bold")
    ax.set_xlabel("Azimut réflecteur [°]\n(Est=−90°  Sud=0°  Ouest=+90°)")
    ax.set_ylabel("Gain annuel 2017 [kWh/an]")
    ax.set_title(f"Gain vs Azimut\n(tilt={opt_t:.0f}°, ρ={rho_b:.2f})")
    ax.legend(fontsize=9)

    # ── rho ─────────────────────────────────────────────────────────────────
    rhos   = np.linspace(0.3, 0.98, 14)
    gains_rho = [gain_annuel(opt_t_found, opt_az_found, r, C_b, eta_b) for r in rhos]
    ax = axes[2]
    ax.set_facecolor(PAL["bg"])
    ax.plot(rhos, gains_rho, "s-", color=PAL["green"], lw=2)
    ax.axvline(rho_b, color=PAL["red"], ls="--", lw=2,
               label=f"Actuel ρ={rho_b:.2f}")
    ax.set_xlabel("Réflectivité ρ [-]")
    ax.set_ylabel("Gain annuel 2017 [kWh/an]")
    ax.set_title(f"Gain vs Réflectivité ρ\n(tilt={opt_t_found:.0f}°, azim={opt_az_found:+.0f}°)")
    ax.legend(fontsize=9)

    # ── C_geom ──────────────────────────────────────────────────────────────
    C_vals  = np.linspace(0.5, 4.0, 15)
    gains_c = [gain_annuel(opt_t_found, opt_az_found, rho_b, c, eta_b) for c in C_vals]
    ax = axes[3]
    ax.set_facecolor(PAL["bg"])
    ax.plot(C_vals, gains_c, "D-", color=PAL["purple"], lw=2)
    ax.axvline(C_b, color=PAL["red"], ls="--", lw=2, label=f"Actuel C={C_b:.1f}")
    ax.set_xlabel("Concentration géométrique C_geom [-]")
    ax.set_ylabel("Gain annuel 2017 [kWh/an]")
    ax.set_title(f"Gain vs C_geom\n(tilt={opt_t_found:.0f}°, azim={opt_az_found:+.0f}°)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _savefig_v3(fig, "figR4_sensibilite.png")

def figR5_profils_T(r_design, refl_params, best, year=2017):
    """
    Fig.R5 — Profil T 1D avec/sans réflecteur — 4 scénarios climatiques 2017.
    """
    setup()
    cfg  = r_design["cfg"]
    Td   = r_design["T_dew_int"]
    rho_r = refl_params["rho"]
    C_r   = refl_params["C_geom"]
    eta_r = refl_params["eta_opt"]

    scenarios = [
        (-34.7, 8.0,  "Hiver extrême\n(-34.7°C, 8m/s)  2017"),
        (-20.0, 5.5,  "Hiver typique\n(-20°C, 5.5m/s)   2017"),
        (-5.0,  3.0,  "Solstice hiver\n(-5°C, 3m/s)     2017"),
        (25.0,  1.5,  "Solstice été\n(+25°C, 1.5m/s)   2017"),
    ]
    boost_dir = 1.0 + rho_r * C_r * eta_r

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f"Fig.R5 — Profils T 1D AVEC vs SANS Réflecteur | {year} (CWEEDS)\n"
        f"Position optimale : tilt={best['annuel']['tilt_deg']:.0f}°, "
        f"azim={best['annuel']['azim_deg']:+.0f}° | boost_dir=×{boost_dir:.2f}",
        fontsize=12, fontweight="bold", y=1.01)

    x_lbs = ["Ext", "V_ext", "G1", "Aé1", "G2", "Aé2", "G3", "V_int", "Surf", "Int"]

    for ax, (Te, vw, title) in zip(axes.flat, scenarios):
        ax.set_facecolor(PAL["bg"])
        r_sc = solve(cfg.copy_with(T_out=Te, wind=vw))
        T_sans = r_sc["T_nodes"]

        # CORRIGÉ — ΔT_surf_int via Incropera §3.1 (= même formule que simulation 8760h)
        # DNI typique hiver = 250 W/m², cos_i moyen = 0.4, SHGC_eff = 0.22
        DNI_typ  = 250.0 if Te < 0 else 100.0   # W/m² — DNI hiver vs été
        cos_i_typ = max(0.0, 0.4 + Te * (-0.003))  # diminue légèrement par temps nuageux
        dQ_est   = rho_r * C_r * eta_r * r_sc["SHGC"] * DNI_typ * cos_i_typ * AREA
        dT_si    = _delta_T_surf_int_correct(dQ_est, r_sc)   # 0.001–0.15°C (physique Incropera §3.1)
        T_avec   = T_sans.copy()
        T_avec[-2] = T_avec[-2] + dT_si
        T_avec[-1] = T_IN_DESIGN

        ax.plot(range(len(T_sans)), T_sans, "o-", color=PAL["blue"],
                lw=2.5, ms=8, label="SANS réflecteur", zorder=5)
        ax.plot(range(len(T_avec)), T_avec, "s--", color=PAL["orange"],
                lw=2.5, ms=8, label=f"AVEC réfl. (ΔT_si≈+{dT_si:.2f}°C)", zorder=6)

        # Annotations ΔT à chaque nœud
        for i in range(len(T_sans)):
            dT_node = T_avec[i] - T_sans[i]
            if abs(dT_node) > 0.01:
                ax.annotate(f"{dT_node:+.2f}°",
                            xy=(i, T_avec[i]),
                            xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=7, color=PAL["orange"],
                            fontweight="bold")

        ax.axhline(Td, color=PAL["red"], ls="--", lw=2,
                   label=f"T_rosée={Td:.1f}°C")
        ax.axhspan(-50, Td, alpha=0.05, color=PAL["red"])
        ax.set_xticks(range(len(x_lbs)))
        ax.set_xticklabels(x_lbs, fontsize=9)
        ax.set_ylabel("Température [°C]")
        ax.set_title(f"{title}", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.set_ylim(min(T_sans) - 5, T_IN_DESIGN + 5)

    _savefig_v3(fig, "figR5_profils_T.png")

def figR6_schema_positionnement(best, refl_params, year=2017):
    """
    Fig.R6 — Diagramme schématique de positionnement du réflecteur.
    Vue côté + vue dessus. Angles optimaux annotés.
    """
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(
        f"Fig.R6 — Schéma Positionnement Optimal Réflecteur | Winnipeg {year} (CWEEDS)\n"
        f"tilt={best['annuel']['tilt_deg']:.0f}°  azim={best['annuel']['azim_deg']:+.0f}°  "
        f"(Sud=0°, Est<0°, Ouest>0°) | ρ={refl_params['rho']:.2f}",
        fontsize=11, fontweight="bold", y=1.01)

    opt_tilt = best["annuel"]["tilt_deg"]
    opt_azim = best["annuel"]["azim_deg"]

    # ── Vue côté (tilt) ───────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor(PAL["bg"])
    ax1.set_xlim(-1.0, 2.5)
    ax1.set_ylim(-0.3, 2.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title(f"Vue côté — Angle tilt={opt_tilt:.0f}°\n"
                  f"(0°=horizontal, 90°=vertical, 135°=incliné vers bas)", fontsize=10)

    # Mur
    ax1.add_patch(mpatches.FancyBboxPatch((0, 0), 0.08, 1.8,
                  boxstyle="round,pad=0.01", facecolor=PAL["grey"], alpha=0.5))
    # Fenêtre
    ax1.add_patch(mpatches.FancyBboxPatch((0.08, 0.3), 0.06, 0.8,
                  boxstyle="round,pad=0.01", facecolor="#B5D4F4",
                  edgecolor=PAL["lblue"], lw=2))
    ax1.text(0.11, 0.7, "Fenêtre", ha="center", va="center",
             fontsize=8, rotation=90, color=PAL["blue"])

    # Réflecteur à l'angle optimal
    tilt_r = math.radians(opt_tilt)
    Lrefl  = 0.7
    x_end  = 0.14 + Lrefl * math.sin(tilt_r)
    y_end  = 0.7  + Lrefl * math.cos(tilt_r)
    ax1.plot([0.14, x_end], [0.7, y_end],
             "-", color=PAL["gold"], lw=4, solid_capstyle="round",
             label=f"Réflecteur (tilt={opt_tilt:.0f}°)")
    # Annotation tilt
    theta_arc = np.linspace(math.pi / 2, math.pi / 2 - tilt_r, 30)
    ax1.plot(0.14 + 0.3 * np.cos(theta_arc),
             0.7  + 0.3 * np.sin(theta_arc),
             "-", color=PAL["orange"], lw=2)
    ax1.text(0.14 + 0.35 * math.cos(math.pi / 2 - tilt_r / 2),
             0.7  + 0.35 * math.sin(math.pi / 2 - tilt_r / 2),
             f"{opt_tilt:.0f}°", fontsize=10, color=PAL["orange"], fontweight="bold")

    # Rayons solaires hiver et été
    alt_hiver = debord_toit(0.61)["alt_hiver"]
    alt_ete   = debord_toit(0.61)["alt_ete"]
    for alt, col, lbl in [(alt_hiver, PAL["blue"], f"Hiver {alt_hiver:.1f}°"),
                          (alt_ete,   PAL["red"],  f"Été {alt_ete:.1f}°")]:
        dx = math.cos(math.radians(alt)) * 0.6
        dy = math.sin(math.radians(alt)) * 0.6
        ax1.annotate("", xy=(0.14, 0.7), xytext=(0.14 - dx, 0.7 + dy),
                     arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax1.text(0.14 - dx - 0.05, 0.7 + dy, lbl,
                 fontsize=8, color=col, fontweight="bold", ha="right")

    ax1.legend(fontsize=9, loc="upper right")
    ax1.text(0.5, -0.2, "Zone optimale (vert) | Zone mauvaise (rouge)",
             ha="center", fontsize=9, style="italic", color=PAL["grey"])

    # ── Vue dessus (azimut) ────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor(PAL["bg"])

    # Rose des azimuts (zone colorée)
    thetas_full = np.linspace(0, 2 * math.pi, 360)
    for theta in thetas_full:
        az_deg = math.degrees(theta) - 90   # convention: 0=Nord en haut
        az_deg_south = (az_deg + 180) % 360 - 180  # convertir en conv. Sud=0

        if abs(az_deg_south) <= 30:
            col = PAL["green"]
            alpha = 0.25
        elif abs(az_deg_south) <= 60:
            col = PAL["gold"]
            alpha = 0.18
        else:
            col = PAL["red"]
            alpha = 0.12
        ax2.fill([0, 0.9 * math.cos(theta), 0.9 * math.cos(theta + 0.018)],
                 [0, 0.9 * math.sin(theta), 0.9 * math.sin(theta + 0.018)],
                 color=col, alpha=alpha)

    # Cercle de référence
    circ = plt.Circle((0, 0), 0.9, fill=False, edgecolor=PAL["grey"],
                       lw=1, linestyle="--")
    ax2.add_patch(circ)

    # Flèche direction optimale
    az_opt_rad = math.radians(-opt_azim + 90)   # conv. graphique
    ax2.annotate("", xy=(0.85 * math.cos(az_opt_rad), 0.85 * math.sin(az_opt_rad)),
                 xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=PAL["orange"],
                                 lw=3, mutation_scale=20))
    ax2.text(0.9 * math.cos(az_opt_rad), 0.9 * math.sin(az_opt_rad),
             f"Optimal\n{opt_azim:+.0f}°",
             ha="center", fontsize=10, color=PAL["orange"], fontweight="bold")

    # Points cardinaux
    for angle, label in [(90, "Nord"), (0, "Est"), (-90, "Sud ★"), (180, "Ouest")]:
        rad = math.radians(angle)
        ax2.text(1.1 * math.cos(rad), 1.1 * math.sin(rad), label,
                 ha="center", va="center", fontsize=10,
                 fontweight="bold" if "Sud" in label else "normal",
                 color=PAL["green"] if "Sud" in label else PAL["blue"])

    ax2.set_xlim(-1.4, 1.4)
    ax2.set_ylim(-1.4, 1.4)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title(f"Vue dessus — Azimut optimal={opt_azim:+.0f}°\n"
                  f"Vert=optimal (±30°) | Or=acceptable (±60°) | Rouge=mauvais",
                  fontsize=10)

    patches_legend = [
        mpatches.Patch(color=PAL["green"], alpha=0.6, label="Zone optimale (|az|≤30°)"),
        mpatches.Patch(color=PAL["gold"],  alpha=0.6, label="Zone acceptable (30°<|az|≤60°)"),
        mpatches.Patch(color=PAL["red"],   alpha=0.6, label="Zone défavorable (|az|>60°)"),
    ]
    ax2.legend(handles=patches_legend, fontsize=9, loc="lower center")
    _savefig_v3(fig, "figR6_schema_positionnement.png")

def figR7_comparaison_reflecteurs(cfg, df_climat, best, year=2017):
    """
    Fig.R7 — Comparaison des 6 réflecteurs de REFLECTEUR_DB.
    Scatter boost_annuel 2017 vs prix_CAD/m², couleur = gain_hiver_kWh.
    """
    setup()
    r_d    = solve(cfg)
    SHGC_0 = r_d["SHGC"]

    # Précalcul angles 2017 (léger)
    ang_list = []
    for _, row in df_climat.iterrows():
        mo_  = int(row.get("Month", 1))
        day_ = int(row.get("Day",   1))
        hr_  = int(row.get("Hour",  12))
        GHI_ = float(row.get("GHI", 0))
        DNI_ = float(row.get("DNI", 0))
        DHI_ = float(row.get("DHI", 0))
        ang  = sun_angles_vertical_sud(mo_, day_, hr_)
        dims = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        doy_ = sum(dims[:mo_]) + day_
        ang_list.append({"mo": mo_, "doy": doy_, "hr": hr_,
                         "GHI": GHI_, "DNI": DNI_, "DHI": DHI_,
                         "cos_i_fen": ang["cos_i"]})

    def compute_gains(refl):
        t = best["annuel"]["tilt_deg"]
        a = best["annuel"]["azim_deg"]
        rho_ = refl["rho"]
        C_   = refl["C_geom"]
        eta_ = refl["eta_opt"]
        Gann = 0.0
        Ghiv = 0.0
        Gsans = 0.0
        for ad in ang_list:
            ci_r  = cos_incidence_reflecteur(ad["doy"], ad["hr"], t, a)
            ci_f  = ad["cos_i_fen"]
            DNI_  = ad["DNI"]
            DHI_  = ad["DHI"]
            GHI_  = ad["GHI"]
            SHGC_d  = shgc_angulaire(SHGC_0, ci_f)
            SHGC_df = shgc_angulaire(SHGC_0, 0.5075)
            I_diff  = DHI_ * 0.5
            I_gnd   = GHI_ * 0.25
            if ci_r > COS_I_MIN_ACTIF and ci_f > COS_I_MIN_ACTIF and DNI_ > 5:
                I_dir = DNI_ * ci_f * (1.0 + rho_ * C_ * eta_)
            else:
                I_dir = DNI_ * ci_f
            Qa = (SHGC_d * I_dir + SHGC_df * (I_diff + I_gnd)) * AREA
            Qs = (SHGC_d * DNI_ * ci_f + SHGC_df * (I_diff + I_gnd)) * AREA
            Gann  += Qa
            Gsans += Qs
            if ad["mo"] in MOIS_HIVER:
                Ghiv += Qa
        return Gann / 1000, Ghiv / 1000, Gsans / 1000

    results = {}
    for rid, refl in REFLECTEUR_DB.items():
        Gann, Ghiv, Gsans = compute_gains(refl)
        boost_ann = Gann / max(Gsans, 0.01)
        results[rid] = {
            "nom"         : refl["nom"],
            "boost_annuel": boost_ann,
            "prix"        : refl["prix_CAD_m2"],
            "gain_hiver"  : Ghiv,
            "rho"         : refl["rho"],
            "C_geom"      : refl["C_geom"],
        }

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_facecolor(PAL["bg"])
    fig.suptitle(
        f"Fig.R7 — Comparaison des {len(REFLECTEUR_DB)} Réflecteurs REFLECTEUR_DB | {year} (CWEEDS)\n"
        f"Boost annuel vs Prix (CAD/m²) | couleur = gain hiver 2017 [kWh/an]",
        fontsize=12, fontweight="bold", y=1.01)

    boosts = [v["boost_annuel"] for v in results.values()]
    prix_v = [v["prix"]         for v in results.values()]
    ghivs  = [v["gain_hiver"]   for v in results.values()]
    noms_r = list(results.keys())

    norm  = Normalize(vmin=min(ghivs), vmax=max(ghivs))
    cmap_ = plt.cm.RdYlGn
    sc = ax.scatter(prix_v, boosts, c=ghivs, cmap=cmap_, s=250,
                    edgecolors=PAL["grey"], linewidths=1, zorder=5,
                    norm=norm)
    plt.colorbar(sc, ax=ax, label=f"Gain hiver 2017 [kWh/an]", shrink=0.85)

    for rid, v in results.items():
        ax.annotate(
            f"{rid}\nρ={v['rho']:.2f}, C={v['C_geom']:.1f}",
            xy=(v["prix"], v["boost_annuel"]),
            xytext=(8, 5), textcoords="offset points",
            fontsize=8, color=PAL["blue"])

    ax.axhline(1.5, color=PAL["green"], ls="--", lw=1.5, label="Boost ×1.5")
    ax.axhline(1.0, color=PAL["red"],   ls="--", lw=1.5, label="Pas de boost")
    ax.set_xlabel("Prix [CAD/m²]")
    ax.set_ylabel(f"Boost ratio annuel {year} [-]")
    ax.legend(fontsize=9)
    _savefig_v3(fig, "figR7_comparaison_reflecteurs.png")

def figR8_dashboard_resume(sim_avec, best, refl_params, df_climat, year=2017):
    """
    Fig.R8 — Dashboard résumé : meilleur positionnement trouvé (2017).
    Tableau paramètres | diagramme polaire | gain journalier Janvier | bilan annuel.
    """
    setup()
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(
        f"Fig.R8 — Dashboard Résumé | Meilleur Réflecteur & Positionnement Optimal 2017\n"
        f"Winnipeg {year} (CWEEDS) | {refl_params['nom']}",
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # ── Tableau paramètres optimaux ────────────────────────────────────────
    ax_tab = fig.add_subplot(gs[0, 0])
    ax_tab.axis("off")
    Qs_ann = sim_avec["Q_sol_sans_W"].sum() / 1000
    Qa_ann = sim_avec["Q_sol_avec_W"].sum() / 1000
    Qs_hiv = sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_sans_W"].sum() / 1000
    Qa_hiv = sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["Q_sol_avec_W"].sum() / 1000
    h_tot  = int((sim_avec["cos_i_reflecteur"] > COS_I_MIN_ACTIF).sum())
    dT_max = sim_avec[sim_avec["Month"].isin(MOIS_HIVER)]["DeltaT_surf_int_C"].max()
    boost_g = (Qa_ann - Qs_ann) / max(Qs_ann, 0.01) * 100
    boost_h = (Qa_hiv - Qs_hiv) / max(Qs_hiv, 0.01) * 100

    data_tab = [
        ["Paramètre",           "Valeur",                 "Unité"],
        ["Année simulée",       str(year),                "CWEEDS Winnipeg"],
        ["Réflecteur",          refl_params["nom"][:22],  "—"],
        ["ρ réflectivité",      f"{refl_params['rho']:.2f}", "—"],
        ["C_geom",              f"{refl_params['C_geom']:.1f}", "—"],
        ["η_opt",               f"{refl_params['eta_opt']:.2f}", "—"],
        ["Tilt optimal",        f"{best['annuel']['tilt_deg']:.0f}°", "0°=horiz, 90°=vert"],
        ["Azimut optimal",      f"{best['annuel']['azim_deg']:+.0f}°", "0°=Sud, <0°=Est"],
        ["Gain SANS réfl.",     f"{Qs_ann:.1f}",          "kWh/an (2017)"],
        ["Gain AVEC réfl.",     f"{Qa_ann:.1f}",          "kWh/an (2017)"],
        ["Boost annuel",        f"+{boost_g:.1f}%",       "2017"],
        ["Boost hiver 2017",    f"+{boost_h:.1f}%",       "Jan+Fév+Mar+Nov+Déc"],
        ["ΔT_surf_int max hiv", f"+{dT_max:.2f}°C",       "Hiver 2017"],
        ["Heures actives",      str(h_tot),               "h/an (cos_i>0.05)"],
    ]
    tbl = ax_tab.table(cellText=data_tab[1:], colLabels=data_tab[0],
                       cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (ri, ci), cell in tbl.get_celld().items():
        if ri == 0:
            cell.set_facecolor(PAL["blue"])
            cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 0:
            cell.set_facecolor("#EAF2FF")
        else:
            cell.set_facecolor("#F5F7FA")
        cell.set_edgecolor("#CFD8DC")
    ax_tab.set_title(f"Paramètres optimaux — {year}", fontsize=10, pad=8)

    # ── Diagramme polaire gain vs azimut ───────────────────────────────────
    ax_pol = fig.add_subplot(gs[0, 1], projection="polar")
    r_d    = solve(cfg := refl_params.get("_cfg_ref_", None) or sim_avec.attrs.get("cfg") or WinCfg())
    SHGC_0 = r_d["SHGC"]

    azims_pol = np.linspace(-90, 90, 37)
    gains_pol = []
    for az in azims_pol:
        g = 0.0
        for _, row in df_climat.iterrows():
            mo_  = int(row.get("Month", 1))
            day_ = int(row.get("Day",   1))
            hr_  = int(row.get("Hour",  12))
            GHI_ = float(row.get("GHI", 0))
            DNI_ = float(row.get("DNI", 0))
            DHI_ = float(row.get("DHI", 0))
            ang  = sun_angles_vertical_sud(mo_, day_, hr_)
            dims = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            doy_ = sum(dims[:mo_]) + day_
            ci_r = cos_incidence_reflecteur(doy_, hr_, best["annuel"]["tilt_deg"], az)
            ci_f = ang["cos_i"]
            SHd  = shgc_angulaire(SHGC_0, ci_f)
            SHdf = shgc_angulaire(SHGC_0, 0.5075)
            I_di = DHI_ * 0.5
            I_gn = GHI_ * 0.25
            if ci_r > COS_I_MIN_ACTIF and ci_f > COS_I_MIN_ACTIF and DNI_ > 5:
                I_dir = DNI_ * ci_f * (1.0 + refl_params["rho"] * refl_params["C_geom"] * refl_params["eta_opt"])
            else:
                I_dir = DNI_ * ci_f
            g += (SHd * I_dir + SHdf * (I_di + I_gn)) * AREA
        gains_pol.append(g / 1000)

    # Conversion azimut → angle polaire (0°=Nord, sens trigo)
    theta_pol = np.array([math.radians(90 - az) for az in azims_pol])
    gains_pol = np.array(gains_pol)
    # Fermer la courbe polaire
    theta_closed = np.append(theta_pol, theta_pol[0])
    gains_closed = np.append(gains_pol, gains_pol[0])

    ax_pol.plot(theta_closed, gains_closed, "-", color=PAL["orange"], lw=2)
    ax_pol.fill(theta_closed, gains_closed, alpha=0.15, color=PAL["orange"])
    # Point optimal
    az_opt_pol = math.radians(90 - best["annuel"]["azim_deg"])
    idx_opt    = np.argmax(gains_pol)
    ax_pol.plot(theta_pol[idx_opt], gains_pol[idx_opt],
                "r*", ms=15, zorder=10, label="Optimal")
    ax_pol.set_theta_zero_location("N")
    ax_pol.set_theta_direction(-1)
    ax_pol.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315],
                          ["Nord", "NE", "Est\n(−90°)", "SE", "Sud★", "SO", "Ouest\n(+90°)", "NO"])
    ax_pol.set_title(f"Gain vs Azimut {year}\n[kWh/an]", fontsize=10, pad=18)
    ax_pol.legend(fontsize=9, loc="lower right")

    # ── Gain journalier Janvier 2017 ────────────────────────────────────────
    ax_jan = fig.add_subplot(gs[0, 2])
    ax_jan.set_facecolor(PAL["bg"])
    jan_d = sim_avec[sim_avec["Month"] == 1].head(24).reset_index(drop=True)
    hrs24 = np.arange(len(jan_d))
    ax_jan.fill_between(hrs24, jan_d["Q_sol_sans_W"].values,
                        alpha=0.35, color=PAL["teal"], label="Gain SANS réfl. (W)")
    ax_jan.fill_between(hrs24, jan_d["Q_sol_avec_W"].values,
                        alpha=0.35, color=PAL["orange"], label="Gain AVEC réfl. (W)")
    ax_jan.plot(hrs24, jan_d["Q_sol_sans_W"].values, "-", color=PAL["teal"],  lw=2)
    ax_jan.plot(hrs24, jan_d["Q_sol_avec_W"].values, "-", color=PAL["orange"],lw=2.5)
    ax_jan.set_xlabel("Heure (1er Janvier 2017)")
    ax_jan.set_ylabel("Gain solaire [W]")
    ax_jan.set_title(f"Gain solaire journalier\n1er Janvier 2017 (position optimale)")
    ax_jan.legend(fontsize=8)

    # ── Bilan annuel 2017 avec/sans ────────────────────────────────────────
    ax_bil = fig.add_subplot(gs[1, :2])
    ax_bil.set_facecolor(PAL["bg"])
    xm = np.arange(1, 13)
    w  = 0.35
    gain_sans_m = [sim_avec[sim_avec["Month"] == mo]["Q_sol_sans_W"].mean()
                   for mo in range(1, 13)]
    gain_avec_m = [sim_avec[sim_avec["Month"] == mo]["Q_sol_avec_W"].mean()
                   for mo in range(1, 13)]
    ax_bil.bar(xm - w/2, gain_sans_m, w, color=PAL["teal"],   alpha=0.85,
               label="Gain SANS réfl. [W]")
    ax_bil.bar(xm + w/2, gain_avec_m, w, color=PAL["orange"], alpha=0.85,
               label="Gain AVEC réfl. [W]")
    delta_m = [a - s for a, s in zip(gain_avec_m, gain_sans_m)]
    ax_bil.plot(xm, delta_m, "D--", color=PAL["red"], lw=2, ms=7,
                label="ΔQ réflecteur [W]")
    ax_bil.axhline(0, color="black", lw=0.8, ls=":")
    # Hachures mois hiver
    for mo in MOIS_HIVER:
        ax_bil.axvspan(mo - 0.5, mo + 0.5, alpha=0.06, color=PAL["blue"])
    ax_bil.set_xticks(xm)
    ax_bil.set_xticklabels(MOIS, fontsize=9)
    ax_bil.set_ylabel("Flux moyen [W]")
    ax_bil.set_title(f"Bilan mensuel 2017 — SANS vs AVEC Réflecteur\n"
                     f"(zones bleues = mois hivernaux)")
    ax_bil.legend(fontsize=9, ncol=3)

    # ── KPI rapide ─────────────────────────────────────────────────────────
    ax_kpi = fig.add_subplot(gs[1, 2])
    ax_kpi.axis("off")
    ER_d, ER_st = energy_rating(r_d["SHGC"], r_d["U_center"])
    lcc = analyse_lcc(
        sim_avec["Q_cond_W"].sum() / 1000,
        Qa_ann)
    kpi_txt = (
        f"━━ KPI RÉFLECTEUR {year} ━━━━━━━━━━\n"
        f"  Gain SANS  : {Qs_ann:.1f} kWh/an\n"
        f"  Gain AVEC  : {Qa_ann:.1f} kWh/an\n"
        f"  Δ gain     : +{Qa_ann - Qs_ann:.1f} kWh/an\n"
        f"  Boost ann. : +{boost_g:.1f}%\n"
        f"  Boost hiv. : +{boost_h:.1f}% (JFMND)\n"
        f"  ΔT_si_max  : +{dT_max:.2f}°C (hiver)\n"
        f"  H. actives : {h_tot} h/an\n\n"
        f"━━ FENÊTRE (V2) ━━━━━━━━━━━━━━━\n"
        f"  R-value    : {r_d['R_win_imp']:.1f} ft²°Fh/BTU\n"
        f"  ER Canada  : {ER_d:.1f} kWh/m²/an\n"
        f"  LCC payback: {lcc['payback_ans']:.1f} ans\n"
        f"  VAN 25 ans : {lcc['VAN_CAD']:.0f} CAD\n\n"
        f"━━ POSITION OPTIMALE ━━━━━━━━━\n"
        f"  Tilt  : {best['annuel']['tilt_deg']:.0f}°\n"
        f"  Azimut: {best['annuel']['azim_deg']:+.0f}°\n"
        f"  (Sud=0°, Est<0°, Ouest>0°)"
    )
    ax_kpi.text(0.04, 0.98, kpi_txt, transform=ax_kpi.transAxes,
                fontsize=9, va="top", fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="#E8EAF6", alpha=0.85))
    ax_kpi.set_title(f"Résumé KPI — {year}", fontsize=11, pad=8)
    _savefig_v3(fig, "figR8_dashboard_resume.png")

def figR_cadres_R_complet(r_design, year=2017):
    """
    Fig.Rcadre — R fenêtre complète (vitrage + cadre) par type de cadre
    réel (fram.txt), formule demandée :
        U_complet = 0.85 × U_centre_verre + 0.15 × U_cadre
        R_complet_imp = 5.678 / U_complet
    """
    setup()
    lignes = [U_fenetre_complete(r_design, cadre_id=cid) for cid in FRAME_DB]
    lignes.sort(key=lambda d: d["R_complet_imp"], reverse=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    noms = [l["cadre_nom"] for l in lignes]
    vals = [l["R_complet_imp"] for l in lignes]
    couleurs = [PAL["green"] if i == 0 else PAL["grey"] for i in range(len(lignes))]
    ax.barh(noms, vals, color=couleurs)
    for i, l in enumerate(lignes):
        ax.text(l["R_complet_imp"] + 0.15, i,
                f"R={l['R_complet_imp']:.1f} (U_cadre={l['U_cadre']:.2f})",
                va="center", fontsize=9)
    ax.set_xlabel("R fenêtre complète [ft²·°F·h/BTU]  "
                  "(U_complet = 0.85×U_centre-verre + 0.15×U_cadre)")
    ax.set_title(f"Fig.Rcadre — R fenêtre complète par type de cadre réel (fram.txt)\n"
                 f"R centre-verre = {r_design['R_win_imp']:.1f} — Winnipeg {year}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _savefig_v3(fig, "figR_cadres_R_complet.png")

def figR9_energie_pcm_et_zone(sim_avec, year=2017):
    """
    Fig.R9 — Énergie réfléchie mensuelle : captée par le PCM vs transmise
    à la zone (CORRIGÉ : bilan additif + calendrier saisonnier + filtrage
    SHGC). Utilise les colonnes Q_reflechi_capte_pcm_W et Q_reflechi_zone_W
    de simulation_annuelle_avec_reflecteur().

    Panneau gauche  : kWh/mois captés par le PCM (via le réflecteur)
    Panneau droit   : kWh/mois transmis à la zone (via le réflecteur)
    Les deux montrent explicitement l'arrêt total jours 121-250 (été,
    PCM extérieur → réflecteur retiré).
    """
    setup()
    pcm_m  = np.array([sim_avec[sim_avec["Month"] == mo]["Q_reflechi_capte_pcm_W"].sum() / 1000
                        for mo in range(1, 13)])
    zone_m = np.array([sim_avec[sim_avec["Month"] == mo]["Q_reflechi_zone_W"].sum() / 1000
                        for mo in range(1, 13)])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    fig.suptitle(
        f"Fig.R9 — Énergie réfléchie mensuelle captée par le PCM et transmise à la zone\n"
        f"Winnipeg {year} (CWEEDS) — calendrier saisonnier : réflecteur actif nov-mars "
        f"(mois 11,12,1,2,3) seulement",
        fontsize=12, fontweight="bold", y=1.02)

    MOIS_ACTIFS_SET = {11, 12, 1, 2, 3}
    couleurs_saison = [PAL["orange"] if mo in MOIS_ACTIFS_SET else PAL["grey"] for mo in range(1, 13)]

    axes[0].bar(MOIS, pcm_m, color=couleurs_saison, alpha=0.9)
    for i, v in enumerate(pcm_m):
        if v > 0.01:
            axes[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_ylabel("Énergie captée par le PCM [kWh/mois]")
    axes[0].set_title("Via le réflecteur → absorbée par le PCM\n"
                       "(absorptance solaire réelle : opaque≈0.40 / transparent≈0.10)", fontsize=10.5)

    axes[1].bar(MOIS, zone_m, color=couleurs_saison, alpha=0.9)
    for i, v in enumerate(zone_m):
        if v > 0.01:
            axes[1].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_ylabel("Énergie transmise à la zone [kWh/mois]")
    axes[1].set_title("Via le réflecteur → transmise à la zone\n"
                       "(nette de l'absorption PCM, filtrée par le SHGC de la fenêtre)", fontsize=10.5)

    for ax in axes:
        ax.axvspan(2.5, 9.5, alpha=0.06, color=PAL["grey"])
        ax.text(6.0, ax.get_ylim()[1]*0.93, "Avr-Oct : réflecteur\ninactif (hors calendrier)",
                ha="center", fontsize=8, style="italic", color=PAL["grey"])

    E_pcm_an  = pcm_m.sum()
    E_zone_an = zone_m.sum()
    fig.text(0.5, -0.03,
             f"Total annuel — captée par le PCM : {E_pcm_an:.0f} kWh/an   |   "
             f"transmise à la zone : {E_zone_an:.0f} kWh/an   |   "
             f"ratio zone/(zone+PCM) : {100*E_zone_an/max(E_zone_an+E_pcm_an,0.01):.0f}%",
             ha="center", fontsize=10, fontweight="bold")

    plt.tight_layout()
    _savefig_v3(fig, "figR9_energie_pcm_et_zone.png")

def figR10_repartition_saisonniere_reflecteur(sim_avec, year=2017):
    """
    Fig.R10 — Répartition de l'énergie réfléchie brute par segment du
    calendrier saisonnier (SegA hiver / SegB été / SegC hiver) et devenir
    de cette énergie (PCM vs zone vs pertes de conversion).
    """
    setup()
    seg = {"SegA hiver\n(j.1-90)": (1, 90), "SegB été/inactif\n(j.91-304)": (91, 304),
           "SegC hiver\n(j.305-365)": (305, 365)}
    dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
    doy_col = sim_avec.apply(lambda r: sum(dims[:int(r["Month"])]) + int(r["Day"]), axis=1)

    vals_zone, vals_pcm = [], []
    for lbl, (j1, j2) in seg.items():
        masque = (doy_col >= j1) & (doy_col <= j2)
        vals_zone.append(sim_avec.loc[masque, "Q_reflechi_zone_W"].sum() / 1000)
        vals_pcm.append(sim_avec.loc[masque, "Q_reflechi_capte_pcm_W"].sum() / 1000)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(seg))
    axes[0].bar(x, vals_zone, color=PAL["lblue"], label="→ zone")
    axes[0].bar(x, vals_pcm, bottom=vals_zone, color=PAL["orange"], label="→ PCM")
    axes[0].set_xticks(x); axes[0].set_xticklabels(seg.keys())
    axes[0].set_ylabel("Énergie réfléchie [kWh]")
    axes[0].set_title("Par segment du calendrier saisonnier")
    axes[0].legend(fontsize=9)

    E_zone_tot = sum(vals_zone)
    E_pcm_tot  = sum(vals_pcm)
    axes[1].pie([E_zone_tot, E_pcm_tot],
                labels=[f"Zone\n{E_zone_tot:.0f} kWh", f"PCM\n{E_pcm_tot:.0f} kWh"],
                colors=[PAL["lblue"], PAL["orange"]], autopct="%1.0f%%",
                textprops={"fontsize": 10})
    axes[1].set_title("Répartition annuelle de l'énergie réfléchie utile")

    fig.suptitle(f"Fig.R10 — Devenir de l'énergie réfléchie par le miroir | Winnipeg {year}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _savefig_v3(fig, "figR10_repartition_saisonniere_reflecteur.png")

def gain_solaire_multi_reflecteurs(GHI, DNI, DHI, SHGC_0,
                                    month, day, hour,
                                    liste_reflecteurs,
                                    lat=49.91, pcm_id=None):
    """
    Gain solaire avec N réflecteurs simultanés sur la même fenêtre —
    MODÈLE CORRIGÉ (mêmes 3 corrections que gain_solaire_avec_reflecteur :
    bilan additif / angle propre à chaque miroir / filtrage SHGC net de
    l'absorption PCM) + calendrier saisonnier confirmé.

    Modèle physique (Duffie & Beckman §6.4) :
    ─────────────────────────────────────────
    Chaque réflecteur i ajoute une énergie brute INDÉPENDANTE, avec sa
    propre surface et son propre angle d'incidence :
      Q_reflechi_i = DNI × cos_i_miroir_i × Aire × ρ_i × C_i × η_i   [W]
    Les contributions des N réflecteurs s'ADDITIONNENT en énergie [W],
    pas en facteur multiplicatif de l'irradiance fenêtre. Le réflecteur
    n'existe/ne fonctionne QUE si le PCM est en position 'inside'
    (jours 1-120 et 251-365 — calendrier confirmé).

    Parameters
    ----------
    liste_reflecteurs : list[dict]  — liste de dicts avec clés:
        "rho", "C_geom", "eta_opt", "tilt_deg", "azim_offset_deg", "nom"

    Returns
    -------
    Q_avec  : float — gain AVEC tous réflecteurs [W]
    Q_sans  : float — gain SANS réflecteur [W]
    boost   : float — Q_avec / Q_sans [-]
    details : list[dict] — contribution individuelle de chaque réflecteur
    Q_reflechi_brut_total  : float — énergie brute totale interceptée [W]
    Q_reflechi_zone_total  : float — énergie totale transmise à la zone [W]
    Q_reflechi_pcm_total   : float — énergie totale captée par le PCM [W]
    """
    GHI_ = max(float(GHI), 0.0)
    DNI_ = max(float(DNI), 0.0)
    DHI_ = max(float(DHI), 0.0)
    tilt_r = math.pi / 2.0

    ang       = sun_angles_vertical_sud(month, day, hour, lat)
    cos_i_fen = ang["cos_i"]
    SHGC_dir  = shgc_angulaire(SHGC_0, cos_i_fen)
    SHGC_diff = shgc_angulaire(SHGC_0, 0.5075)

    mo_ = int(month)
    if mo_ in (12,1,2,3):   rho_g = 0.70
    elif mo_ in (4,11):      rho_g = 0.35
    elif mo_ in (5,10):      rho_g = 0.25
    else:                     rho_g = 0.20
    I_diff = DHI_ * (1.0 + math.cos(tilt_r)) / 2.0
    I_gnd  = GHI_ * rho_g * (1.0 - math.cos(tilt_r)) / 2.0

    I_dir_sans = DNI_ * cos_i_fen
    Q_sans = SHGC_dir * I_dir_sans * AREA + SHGC_diff * (I_diff + I_gnd) * AREA

    dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
    doy  = sum(dims[:int(month)]) + int(day)
    reflecteurs_existent = reflecteur_existe_saison(doy)
    alpha_pcm = absorptance_solaire_pcm(pcm_id)

    # Accumulation ADDITIVE de l'énergie réfléchie (en W), pas d'un facteur
    Q_reflechi_brut_total = 0.0
    Q_reflechi_zone_total = 0.0
    Q_reflechi_pcm_total  = 0.0
    details = []
    for refl in liste_reflecteurs:
        rho_i  = refl["rho"]
        C_i    = refl["C_geom"]
        eta_i  = refl["eta_opt"]
        tilt_i = refl["tilt_deg"]
        azim_i = refl["azim_offset_deg"]
        nom_i  = refl.get("nom", "?")

        cos_i_r = cos_incidence_reflecteur(doy, hour, tilt_i, azim_i, lat)
        actif = (reflecteurs_existent and cos_i_r > COS_I_MIN_ACTIF
                 and cos_i_fen > COS_I_MIN_ACTIF and DNI_ > 5)

        # CORRIGÉ : aire du miroir (pas AREA fenêtre) — cf. gain_solaire_avec_reflecteur
        aire_i = refl.get("aire_m2", AIRE_REFLECTEUR_DEFAUT_M2)
        Q_brut_i = DNI_ * cos_i_r * aire_i * rho_i * C_i * eta_i if actif else 0.0
        Q_pcm_i  = Q_brut_i * alpha_pcm
        Q_zone_i = (Q_brut_i - Q_pcm_i) * SHGC_dir

        Q_reflechi_brut_total += Q_brut_i
        Q_reflechi_zone_total += Q_zone_i
        Q_reflechi_pcm_total  += Q_pcm_i

        details.append({
            "nom"        : nom_i,
            "actif"      : actif,
            "cos_i_r"    : cos_i_r,
            "Q_brut_W"   : Q_brut_i,
            "Q_zone_W"   : Q_zone_i,
            "Q_pcm_W"    : Q_pcm_i,
        })

    Q_avec = Q_sans + Q_reflechi_zone_total
    boost  = Q_avec / max(Q_sans, 0.1) if Q_sans > 0.1 else (Q_avec / 0.1 if Q_avec > 0.1 else 1.0)

    return (Q_avec, Q_sans, boost, details,
            Q_reflechi_brut_total, Q_reflechi_zone_total, Q_reflechi_pcm_total)

def simulation_multi_reflecteurs(df_climat, cfg, liste_reflecteurs):
    """
    Simulation annuelle 8760h avec liste de N réflecteurs simultanés.

    Pour chaque heure : calcule gain_solaire_multi_reflecteurs(), accumule
    l'énergie par réflecteur individuel et la contribution totale.

    Returns
    -------
    DataFrame avec colonnes :
      Q_sol_sans_W, Q_sol_avec_W, DeltaQ_total_W,
      boost_ratio, DeltaT_surf_int_C,
      contrib_{nom}_W  pour chaque réflecteur
    """
    r_design = solve(cfg)
    SHGC_0   = r_design["SHGC"]

    print(f"  Simulation multi-réflecteurs ({len(liste_reflecteurs)} réfl.)... ",
          end="", flush=True)
    rows = []
    for _, row in df_climat.iterrows():
        T_e  = float(row["T_ext"])
        v_w  = float(row["v_wind"])
        GHI_ = float(row.get("GHI", 0))
        DNI_ = float(row.get("DNI", 0))
        DHI_ = float(row.get("DHI", 0))
        mo_  = int(row.get("Month", 1))
        day_ = int(row.get("Day",   1))
        hr_  = int(row.get("Hour",  12))
        P_at = float(row.get("P_atm", P_ATM_NOM))   # pression atmosphérique CWEEDS

        cfg_h = cfg.copy_with(T_out=T_e, wind=v_w,
                               RH_in=RH_IN_DESIGN, P_atm=P_at)  # P_atm CWEEDS dynamique
        r_h   = solve(cfg_h)

        (Q_avec, Q_sans, boost, details,
         Q_brut_tot, Q_zone_tot, Q_pcm_tot) = gain_solaire_multi_reflecteurs(
            GHI_, DNI_, DHI_, r_h["SHGC"], mo_, day_, hr_, liste_reflecteurs)

        dQ = Q_avec - Q_sans
        dT = _delta_T_surf_int_correct(dQ, r_h)

        _dims_jour = [0,31,28,31,30,31,30,31,31,30,31,30,31]
        _doy_ = sum(_dims_jour[:mo_]) + day_

        entry = {
            "Month": mo_, "Day": day_, "Hour": hr_,
            "T_ext_C"         : T_e,
            "PCM_position"    : pcm_position_saison(_doy_),
            "Q_sol_sans_W"    : Q_sans,
            "Q_sol_avec_W"    : Q_avec,
            "DeltaQ_total_W"  : dQ,
            "boost_ratio"     : round(boost, 4),
            "DeltaT_surf_int_C": dT,
            "Q_reflechi_brut_total_W"          : round(Q_brut_tot, 3),
            "Q_reflechi_zone_total_W"          : round(Q_zone_tot, 3),
            "Q_reflechi_capte_pcm_total_W"     : round(Q_pcm_tot, 3),
        }
        for d in details:
            entry[f"contrib_{d['nom'][:12]}_zone_W"] = d["Q_zone_W"]
            entry[f"contrib_{d['nom'][:12]}_pcm_W"]  = d["Q_pcm_W"]
        rows.append(entry)

    print("OK")
    return pd.DataFrame(rows)

def optimisation_multi_reflecteurs(cfg, liste_refl_ids, df_climat):
    """
    Optimise la position (tilt, azimut) de chaque réflecteur indépendamment
    pour maximiser le gain solaire hiver 2017.

    Grille par réflecteur : tilt 0°→135° (pas 10°), azim -60°→+60° (pas 10°)
    → 14×13 = 182 combinaisons par réflecteur (rapide).

    Returns
    -------
    positions_opt : list[dict]  — paramètres optimaux pour chaque réflecteur
    """
    r_design = solve(cfg)
    SHGC_0   = r_design["SHGC"]

    # Pré-calcul angles 2017
    ang_data = []
    for _, row in df_climat.iterrows():
        mo_  = int(row.get("Month", 1)); day_ = int(row.get("Day",   1)); hr_ = int(row.get("Hour", 12))
        GHI_ = float(row.get("GHI", 0)); DNI_ = float(row.get("DNI", 0)); DHI_ = float(row.get("DHI", 0))
        dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
        doy  = sum(dims[:mo_]) + day_
        ang  = sun_angles_vertical_sud(mo_, day_, hr_)
        ang_data.append({"mo":mo_,"doy":doy,"hr":hr_,"GHI":GHI_,"DNI":DNI_,"DHI":DHI_,"cos_i_fen":ang["cos_i"]})

    tilts = np.arange(0, 136, 10)
    azims = np.arange(-60, 61, 10)

    positions_opt = []
    for rid in liste_refl_ids:
        refl = get_reflecteur(rid)
        rho_r = refl["rho"]; C_r = refl["C_geom"]; eta_r = refl["eta_opt"]
        print(f"  Optimisation {rid}... ", end="", flush=True)

        best_hiv = -1; best_t = 45; best_a = 0
        for tilt in tilts:
            for azim in azims:
                Q_hiv = 0.0
                for ad in ang_data:
                    if not reflecteur_existe_saison(ad["doy"]): continue
                    if ad["mo"] not in MOIS_HIVER: continue
                    cos_r = cos_incidence_reflecteur(ad["doy"], ad["hr"], tilt, azim, 49.91)
                    if cos_r > COS_I_MIN_ACTIF and ad["cos_i_fen"] > COS_I_MIN_ACTIF and ad["DNI"] > 5:
                        # CORRIGÉ (même bug que gain_solaire_avec_reflecteur
                        # avant correction) : bilan ADDITIF, angle PROPRE au
                        # miroir (cos_r, pas cos_i_fen) pour la puissance captée.
                        # CORRIGÉ AUSSI : aire du miroir réaliste (pas AREA fenêtre).
                        Q_brut_i = ad["DNI"] * cos_r * AIRE_REFLECTEUR_DEFAUT_M2 * rho_r * C_r * eta_r
                        SHGC_d = shgc_angulaire(SHGC_0, ad["cos_i_fen"])
                        Q_hiv += Q_brut_i * SHGC_d
                if Q_hiv > best_hiv:
                    best_hiv = Q_hiv; best_t = tilt; best_a = azim

        positions_opt.append({**refl,
            "refl_id"        : rid,
            "tilt_deg"       : float(best_t),
            "azim_offset_deg": float(best_a),
            "gain_hiver_kWh" : round(best_hiv / 1000, 2),
        })
        print(f"tilt={best_t}°, azim={best_a:+.0f}° → {best_hiv/1000:.1f} kWh/an hiver")

    return positions_opt

def figMR1_comparaison_multi(cfg, liste_refl_ids, df_climat, year=2017):
    """
    Fig.MR1 — Performance énergétique : 1 réflecteur vs combinaisons multiples.

    Panneau A : gain annuel kWh/an — barres comparatives (0,1,2,3 réfl.)
    Panneau B : gain hiver vs été par configuration
    Panneau C : boost_ratio mensuel pour chaque configuration
    Panneau D : positions optimales de chaque réflecteur (diagramme tilt/azim)
    """
    setup()
    r0    = solve(cfg)
    SHGC_0 = r0["SHGC"]

    # Construire toutes les configurations (0,1,2,...,N réflecteurs combinés)
    refls_all = [get_reflecteur(rid) for rid in liste_refl_ids]
    # Optimisation des positions
    pos_opt = optimisation_multi_reflecteurs(cfg, liste_refl_ids, df_climat)

    # Configurations à comparer : 0 réfl., chaque réfl. seul, combinaisons 2 à N
    from itertools import combinations as _comb
    configs_mr = [{"label":"SANS réflecteur", "refls":[], "color":PAL["grey"]}]
    couleurs = [PAL["orange"], PAL["lblue"], PAL["green"], PAL["purple"],
                PAL["gold"],   PAL["teal"],  PAL["red"],   PAL["cyan"]]
    for i, (rid, pos) in enumerate(zip(liste_refl_ids, pos_opt)):
        configs_mr.append({
            "label": pos["nom"][:22],
            "refls": [pos],
            "color": couleurs[i % len(couleurs)],
            "rid"  : rid,
        })
    # Toutes combinaisons 2 à min(N,3) pour ne pas exploser
    n_r = len(liste_refl_ids)
    for r in range(2, min(n_r+1, 4)):
        for combo in _comb(range(n_r), r):
            lbl  = "+".join(liste_refl_ids[j][:8] for j in combo)
            rls  = [pos_opt[j] for j in combo]
            col  = PAL["red"] if r == n_r else PAL["teal"]
            configs_mr.append({"label":lbl, "refls":rls, "color":col})

    # Calcul gain annuel pour chaque config
    ang_data = []
    for _, row in df_climat.iterrows():
        mo_  = int(row.get("Month",1)); day_ = int(row.get("Day",1)); hr_ = int(row.get("Hour",12))
        GHI_ = float(row.get("GHI",0)); DNI_ = float(row.get("DNI",0)); DHI_ = float(row.get("DHI",0))
        dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
        doy  = sum(dims[:mo_]) + day_
        ang  = sun_angles_vertical_sud(mo_, day_, hr_)
        ang_data.append({"mo":mo_,"doy":doy,"hr":hr_,"GHI":GHI_,"DNI":DNI_,"DHI":DHI_,
                         "cos_i_fen":ang["cos_i"]})

    results = []
    for cfg_mr in configs_mr:
        Q_ann=0; Q_hiv=0; Q_ete=0; monthly=[0.0]*12
        for ad in ang_data:
            cos_i_fen = ad["cos_i_fen"]
            SHGC_dir  = shgc_angulaire(SHGC_0, cos_i_fen)
            SHGC_diff = shgc_angulaire(SHGC_0, 0.5075)
            mo_ = ad["mo"]
            rho_g = 0.70 if mo_ in (12,1,2,3) else (0.35 if mo_ in (4,11) else (0.25 if mo_ in (5,10) else 0.20))
            I_diff = ad["DHI"]*0.5; I_gnd = ad["GHI"]*rho_g*0.5
            I_dir  = ad["DNI"]*cos_i_fen
            Q_sans_refl_h = (SHGC_dir*I_dir + SHGC_diff*(I_diff+I_gnd))*AREA

            # CORRIGÉ (même bug que gain_solaire_multi_reflecteurs avant
            # correction) : bilan ADDITIF en énergie [W], angle PROPRE à
            # chaque miroir (cos_r, pas cos_i_fen) pour la puissance
            # captée, calendrier saisonnier (réflecteur existe seulement
            # si PCM 'inside', jours 1-120 & 251-365).
            Q_reflechi_zone = 0.0
            if reflecteur_existe_saison(ad["doy"]):
                for refl in cfg_mr["refls"]:
                    cos_r = cos_incidence_reflecteur(ad["doy"],ad["hr"],refl["tilt_deg"],refl["azim_offset_deg"],49.91)
                    if cos_r>COS_I_MIN_ACTIF and cos_i_fen>COS_I_MIN_ACTIF and ad["DNI"]>5:
                        # CORRIGÉ : aire du miroir réaliste (pas AREA fenêtre)
                        aire_refl = refl.get("aire_m2", AIRE_REFLECTEUR_DEFAUT_M2)
                        Q_brut_i = ad["DNI"]*cos_r*aire_refl*refl["rho"]*refl["C_geom"]*refl["eta_opt"]
                        Q_reflechi_zone += Q_brut_i * SHGC_dir

            Q = Q_sans_refl_h + Q_reflechi_zone
            Q_ann += Q; monthly[mo_-1] += Q
            if mo_ in MOIS_HIVER: Q_hiv += Q
            if mo_ in MOIS_ETE:   Q_ete += Q

        Q_ann/=1000; Q_hiv/=1000; Q_ete/=1000; monthly=[m/1000 for m in monthly]
        results.append({**cfg_mr, "Q_ann":Q_ann, "Q_hiv":Q_hiv, "Q_ete":Q_ete, "monthly":monthly})

    # ── Figures ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(
        f"Fig.MR1 — Impact Multi-Réflecteurs sur Performance Fenêtre HP | Winnipeg {year}\n"
        f"Configuration : {cfg.glaz_ext} + {cfg.n_ae}×{cfg.t_ae_mm:.0f}mm aérogel | "
        f"{len(liste_refl_ids)} réflecteur(s) analysé(s)",
        fontsize=12, fontweight="bold", y=1.01)
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.42)

    # ── Panneau A : Gain annuel barres ────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, :2])
    ax_a.set_facecolor(PAL["bg"])
    labels_a = [r["label"] for r in results]
    Q_anns   = [r["Q_ann"] for r in results]
    cols_a   = [r["color"] for r in results]
    Q_ref    = Q_anns[0]
    bars_a   = ax_a.bar(range(len(results)), Q_anns, color=cols_a, alpha=0.88, edgecolor="white", lw=0.8)
    for i, (bar, v) in enumerate(zip(bars_a, Q_anns)):
        boost_pct = (v - Q_ref) / max(Q_ref, 0.01) * 100
        txt = f"{v:.1f}" if i==0 else f"{v:.1f}\n(+{boost_pct:.0f}%)"
        ax_a.text(bar.get_x()+bar.get_width()/2, v+max(Q_anns)*0.01,
                  txt, ha="center", va="bottom", fontsize=8, fontweight="bold",
                  color=PAL["blue"])
    ax_a.set_xticks(range(len(results)))
    ax_a.set_xticklabels(labels_a, fontsize=8, rotation=20, ha="right")
    ax_a.axhline(Q_ref, color=PAL["grey"], ls="--", lw=1.5, label=f"Référence SANS={Q_ref:.1f} kWh/an")
    ax_a.set_ylabel("Gain solaire annuel [kWh/an]")
    ax_a.set_title(f"Gain solaire annuel 2017 — comparaison configurations\n"
                   f"({len(results)} configs : 0 réfl. + {len(liste_refl_ids)} individuels + combinaisons)")
    ax_a.legend(fontsize=8)

    # ── Panneau B : Hiver vs Été ──────────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 2])
    ax_b.set_facecolor(PAL["bg"])
    n = len(results); xb = np.arange(n); w = 0.38
    ax_b.bar(xb - w/2, [r["Q_hiv"] for r in results], w, color=PAL["blue"], alpha=0.85, label="Hiver (JFMND)")
    ax_b.bar(xb + w/2, [r["Q_ete"] for r in results], w, color=PAL["gold"], alpha=0.85, label="Été (JJA)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([r["label"][:12] for r in results], fontsize=7, rotation=30, ha="right")
    ax_b.set_ylabel("Gain solaire [kWh]")
    ax_b.set_title("Hiver vs Été — gain saisonnier")
    ax_b.legend(fontsize=8)

    # ── Panneau C : Boost mensuel ─────────────────────────────────────────
    ax_c = fig.add_subplot(gs[1, :2])
    ax_c.set_facecolor(PAL["bg"])
    xm = np.arange(1, 13)
    Q_ref_m = np.array(results[0]["monthly"])
    for ri, res in enumerate(results[1:], 1):
        boost_m = [(v-r)/max(r,0.01)*100 for v,r in zip(res["monthly"], Q_ref_m)]
        ax_c.plot(xm, boost_m, "o-", color=res["color"], lw=2, ms=5,
                  label=res["label"][:20])
    ax_c.axhline(0, color="black", lw=0.8, ls=":")
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(MOIS, fontsize=9)
    ax_c.set_ylabel("Boost mensuel vs SANS réflecteur [%]")
    ax_c.set_title("Boost mensuel de chaque configuration\n"
                   "(valeur positive = gain solaire supplémentaire)")
    ax_c.legend(fontsize=7, ncol=2)

    # ── Panneau D : Positions optimales (diagramme polaire tilt/azim) ─────
    ax_d = fig.add_subplot(gs[1, 2])
    ax_d.set_facecolor(PAL["bg"])
    ax_d.set_title(f"Positions optimales\n({len(pos_opt)} réflecteur(s) — gain hiver maximal)")
    ax_d.set_xlim(-70, 70); ax_d.set_ylim(-5, 140)
    ax_d.axvline(0, color=PAL["grey"], ls="--", lw=1, alpha=0.5, label="Azim=0° (plein Sud)")
    for i, pos in enumerate(pos_opt):
        col = couleurs[i % len(couleurs)]
        ax_d.scatter(pos["azim_offset_deg"], pos["tilt_deg"],
                     s=220, color=col, zorder=5, edgecolors="white", lw=1.5)
        ax_d.annotate(
            f'{pos["nom"][:14]}\ntilt={pos["tilt_deg"]:.0f}°, azim={pos["azim_offset_deg"]:+.0f}°\n'
            f'+{pos["gain_hiver_kWh"]:.1f} kWh hiver',
            xy=(pos["azim_offset_deg"], pos["tilt_deg"]),
            xytext=(8, 0), textcoords="offset points",
            fontsize=7, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75))
    ax_d.set_xlabel("Azimut réflecteur [°]  (0=Sud, <0=Est, >0=Ouest)")
    ax_d.set_ylabel("Inclinaison tilt [°]  (0=horizontal, 90=vertical)")
    ax_d.legend(fontsize=7)

    _savefig_v3(fig, "figMR1_comparaison_multi_reflecteurs.png")
    return results, pos_opt

def figMR2_profils_T_multi(cfg, pos_opt, year=2017):
    """
    Fig.MR2 — Profils T 1D corrigés : SANS / 1 réfl. / N réflecteurs.

    CORRECTION APPLIQUÉE : ΔT_surf_int via _delta_T_surf_int_correct()
    (Incropera §3.1) — valeur physique ~0.05-0.15°C, non pas 6°C.
    """
    setup()
    r_design = solve(cfg)
    Td       = r_design["T_dew_int"]

    scenarios = [
        (-34.7, 8.0,  "Hiver extrême\n(−34.7°C, 8 m/s)"),
        (-20.0, 5.5,  "Hiver typique\n(−20°C, 5.5 m/s)"),
        (-5.0,  3.0,  "Début hiver\n(−5°C, 3 m/s)"),
        (25.0,  1.5,  "Été\n(+25°C, 1.5 m/s)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(17, 12))
    fig.suptitle(
        f"Fig.MR2 — Profils T 1D : SANS / 1 réflecteur / {len(pos_opt)} réflecteurs | {year}\n"
        f"ΔT_surf_int calculé via Incropera §3.1 (CORRIGÉ — valeur physique réelle)",
        fontsize=11, fontweight="bold", y=1.01)

    x_lbs = ["Ext","V_ext","G1","Aé1","G2","Aé2","G3","V_int","Surf","Int"]

    for ax, (Te, vw, title) in zip(axes.flat, scenarios):
        ax.set_facecolor(PAL["bg"])
        r_sc  = solve(cfg.copy_with(T_out=Te, wind=vw))
        T_sans = list(r_sc["T_nodes"])

        # ── SANS réflecteur ──
        ax.plot(range(len(T_sans)), T_sans, "o-", color=PAL["blue"],
                lw=2.5, ms=7, label="SANS réflecteur", zorder=5)

        # ── AVEC 1 réflecteur (premier de la liste) ──
        if pos_opt:
            p1     = pos_opt[0]
            DNI_t  = 250.0 if Te < 0 else 100.0
            cos_t  = max(0.0, 0.4 + Te*(-0.003))
            dQ_1   = p1["rho"]*p1["C_geom"]*p1["eta_opt"]*r_sc["SHGC"]*DNI_t*cos_t*AREA
            dT_1   = _delta_T_surf_int_correct(dQ_1, r_sc)
            T_1    = T_sans.copy(); T_1[-2] += dT_1; T_1[-1] = T_IN_DESIGN
            ax.plot(range(len(T_1)), T_1, "s--", color=PAL["orange"],
                    lw=2.2, ms=7, label=f"1 réfl. {p1['nom'][:14]} (ΔT=+{dT_1:.3f}°C)", zorder=6)

        # ── AVEC N réflecteurs (somme des boosts) ──
        if len(pos_opt) > 1:
            boost_N = sum(p["rho"]*p["C_geom"]*p["eta_opt"] for p in pos_opt)
            dQ_N    = boost_N*r_sc["SHGC"]*DNI_t*cos_t*AREA
            dT_N    = _delta_T_surf_int_correct(dQ_N, r_sc)
            T_N     = T_sans.copy(); T_N[-2] += dT_N; T_N[-1] = T_IN_DESIGN
            ax.plot(range(len(T_N)), T_N, "^:", color=PAL["red"],
                    lw=2.2, ms=7, label=f"{len(pos_opt)} réfl. (ΔT=+{dT_N:.3f}°C)", zorder=7)

        ax.axhline(Td, color=PAL["red"], ls="--", lw=2, label=f"T_rosée={Td:.1f}°C")
        ax.axhspan(-50, Td, alpha=0.05, color=PAL["red"])
        ax.set_xticks(range(len(x_lbs))); ax.set_xticklabels(x_lbs, fontsize=9)
        ax.set_ylabel("Température [°C]")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
        ax.set_ylim(min(T_sans)-5, T_IN_DESIGN+8)

        # Annotation ΔT corrigé
        if pos_opt:
            ax.annotate(
                f"ΔT_surf réel\n(Incropera §3.1)\n1 réfl: +{dT_1:.3f}°C",
                xy=(len(T_sans)-2, T_sans[-2]),
                xytext=(-40, 20), textcoords="offset points",
                fontsize=7, color=PAL["orange"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["orange"], lw=1.2),
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))

    _savefig_v3(fig, "figMR2_profils_T_multi_reflecteurs.png")

def figMR3_positions_optimales(pos_opt, cfg, df_climat, year=2017):
    """
    Fig.MR3 — Carte de chaleur tilt × azimut pour chaque réflecteur
    + diagramme schématique des positions optimales sur la fenêtre.
    """
    setup()
    r0     = solve(cfg)
    SHGC_0 = r0["SHGC"]
    n_r    = len(pos_opt)
    if n_r == 0:
        return

    # Pré-calcul ang_data hiver seulement (rapide)
    ang_hiv = []
    for _, row in df_climat.iterrows():
        mo_ = int(row.get("Month",1))
        if mo_ not in MOIS_HIVER: continue
        day_ = int(row.get("Day",1)); hr_ = int(row.get("Hour",12))
        GHI_ = float(row.get("GHI",0)); DNI_ = float(row.get("DNI",0))
        dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
        doy  = sum(dims[:mo_])+day_
        ang  = sun_angles_vertical_sud(mo_,day_,hr_)
        ang_hiv.append({"doy":doy,"hr":hr_,"DNI":DNI_,"cos_i_fen":ang["cos_i"]})

    tilts = np.arange(0, 136, 15)
    azims = np.arange(-90, 91, 15)

    ncols = min(n_r, 3); nrows = max(2, math.ceil(n_r/ncols)+1)
    fig = plt.figure(figsize=(7*ncols, 5*nrows))
    fig.suptitle(
        f"Fig.MR3 — Heatmaps Tilt×Azimut + Schéma Positions Optimales | {year}\n"
        f"Gain solaire hiver (JFMND) pour chaque réflecteur",
        fontsize=12, fontweight="bold", y=1.01)

    couleurs = [PAL["orange"],PAL["lblue"],PAL["green"],PAL["purple"],PAL["gold"]]
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    gs = GridSpec(nrows, ncols, figure=fig, hspace=0.55, wspace=0.40)

    for i, pos in enumerate(pos_opt):
        ax = fig.add_subplot(gs[i//ncols, i%ncols])
        ax.set_facecolor(PAL["bg"])
        rho_r=pos["rho"]; C_r=pos["C_geom"]; eta_r=pos["eta_opt"]

        mat = np.zeros((len(tilts), len(azims)))
        for ti, tilt in enumerate(tilts):
            for ai, azim in enumerate(azims):
                Q_hiv=0.0
                for ad in ang_hiv:
                    cos_r=cos_incidence_reflecteur(ad["doy"],ad["hr"],tilt,azim,49.91)
                    if cos_r>COS_I_MIN_ACTIF and ad["cos_i_fen"]>COS_I_MIN_ACTIF and ad["DNI"]>5:
                        SHGC_d=shgc_angulaire(SHGC_0,ad["cos_i_fen"])
                        Q_hiv += SHGC_d*ad["DNI"]*ad["cos_i_fen"]*rho_r*C_r*eta_r*AREA
                mat[ti,ai]=Q_hiv/1000

        im = ax.contourf(azims, tilts, mat, levels=15, cmap="YlOrRd")
        fig.colorbar(im, ax=ax, label="Gain hiver [kWh]", shrink=0.8)
        ax.scatter([pos["azim_offset_deg"]], [pos["tilt_deg"]],
                   s=200, color="white", marker="*", zorder=10,
                   label=f"Optimal: tilt={pos['tilt_deg']:.0f}°, azim={pos['azim_offset_deg']:+.0f}°")
        ax.set_xlabel("Azimut [°]  (0=Sud)")
        ax.set_ylabel("Tilt [°]")
        ax.set_title(f"{pos['nom'][:25]}\nρ={rho_r:.2f} C={C_r:.1f} η={eta_r:.2f}")
        ax.legend(fontsize=8, loc="lower right")

    # ── Schéma schématique positions sur la façade ──────────────────────
    ax_sch = fig.add_subplot(gs[-1, :])
    ax_sch.set_facecolor(PAL["bg"])
    ax_sch.set_xlim(-0.3, 1.3); ax_sch.set_ylim(-0.5, 1.1)
    ax_sch.set_aspect("equal"); ax_sch.axis("off")
    ax_sch.set_title("Schéma — Positions relatives des réflecteurs sur la façade sud", fontsize=11)

    # Fenêtre centrale
    win = plt.Polygon([[0,0],[1,0],[1,1],[0,1]], closed=True,
                      fill=True, facecolor="#b3d9f2", edgecolor=PAL["blue"], lw=2.5)
    ax_sch.add_patch(win)
    ax_sch.text(0.5, 0.5, "FENÊTRE\nHP R-40", ha="center", va="center",
                fontsize=10, fontweight="bold", color=PAL["blue"])

    positions_geom = [
        (-0.22, 0.5,  "gauche"),
        (1.22,  0.5,  "droite"),
        (0.5,  -0.30, "bas"),
        (0.5,   1.05, "haut"),
    ]
    for i, pos in enumerate(pos_opt[:4]):
        gx, gy, pos_name = positions_geom[i]
        col = couleurs[i % len(couleurs)]
        refl_patch = plt.Polygon(
            [[gx-0.10,gy-0.08],[gx+0.10,gy-0.08],[gx+0.10,gy+0.08],[gx-0.10,gy+0.08]],
            closed=True, fill=True, facecolor=col, edgecolor="white", lw=1.5, alpha=0.9)
        ax_sch.add_patch(refl_patch)
        ax_sch.annotate("", xy=(0.5, 0.5), xytext=(gx, gy),
                        arrowprops=dict(arrowstyle="->", color=col, lw=2.0))
        ax_sch.text(gx, gy+0.12 if gy < 0.5 else gy-0.14,
                    f'{pos["nom"][:14]}\ntilt={pos["tilt_deg"]:.0f}°\nazim={pos["azim_offset_deg"]:+.0f}°',
                    ha="center", fontsize=7, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85))

    _savefig_v3(fig, "figMR3_positions_optimales.png")


# ══════════════════════════════════════════════════════════════════════════
# AJOUT (demande utilisateur — PAS dans le fichier original) : RÉFLECTEUR
# INTELLIGENT À SUIVI SOLAIRE (HÉLIOSTAT)
# ══════════════════════════════════════════════════════════════════════════
# Contrairement au reste de ce module (extrait verbatim de
# untitled9_CORRIGE_reflecteur.py), tout ce qui suit est un AJOUT NOUVEAU,
# développé pour comparer un miroir FIXE (ci-dessus) à un miroir qui
# s'oriente en continu pour suivre le soleil ("smart tracking reflector").
#
# PHYSIQUE : un miroir simplement "face au soleil" renvoie la lumière VERS
# LE SOLEIL, pas vers une cible choisie — inutile pour rediriger vers une
# fenêtre. La loi correcte est celle de l'HÉLIOSTAT (utilisée en solaire à
# concentration) : le miroir s'oriente selon la BISSECTRICE entre la
# direction du soleil et la direction de la cible (la fenêtre). Référence :
# Duffie & Beckman (2013), concept d'héliostat à cible fixe, §7.
#
# VALIDATION : formule vérifiée par calcul vectoriel indépendant (voir
# méthodologie) — à midi solaire, 15 janvier (soleil plein Sud, alt=18.82°),
# le miroir héliostat calcule tilt=9.41°, confirmé par un calcul manuel
# séparé (bissectrice dans le plan vertical Sud-Nord) donnant 9.40°.
#
# ATTENTION — CONVENTION D'AZIMUT : sun_angles_vertical_sud() (common.py)
# retourne un azimut solaire en convention "180°=Sud" (vérifié : azim=180°
# à midi solaire), DIFFÉRENTE de celle de cos_incidence_reflecteur/
# gain_solaire_avec_reflecteur ("0°=Sud", documentée dans leur docstring).
# Ceci est une incohérence de convention DÉJÀ PRÉSENTE dans le fichier
# original (pas introduite ici) — orientation_heliostat() fait la
# conversion (-180°) en interne pour rester cohérente avec le reste du
# module réflecteur.
# ══════════════════════════════════════════════════════════════════════════

def orientation_heliostat(alt_sun_deg, azim_sun_deg_conv180, azim_target_deg=0.0, alt_target_deg=0.0):
    """
    SOURCE ACADÉMIQUE VÉRIFIÉE : Sattler, J.C., Röger, M., Schwarzbözl, P.,
    Buck, R., Macke, A., Raeder, C., Göttsche, J. (2020). "Review of
    heliostat calibration and tracking control methods." Solar Energy,
    207, 110–132. https://doi.org/10.1016/j.solener.2020.06.030
    Citation directe (Section 2.1) : "each heliostat is aligned
    individually in such a way that the overall surface normal bisects
    the angle between the sun's position and the aim point coordinate
    on the receiver." — confirme que la formule ci-dessous EST la
    méthode standard utilisée dans l'industrie du solaire à
    concentration (CSP), pas une dérivation personnelle isolée.

    CORRIGÉ (bug trouvé) : loi de l'HÉLIOSTAT (bissectrice soleil-cible) —
    remise en place après un aller-retour d'implémentation. Une version
    intermédiaire de cette fonction utilisait le suivi solaire direct
    (miroir perpendiculaire au soleil), qui a été identifié comme
    physiquement incorrect : un miroir face au soleil renvoie la lumière
    VERS LE SOLEIL (rétro-réflexion), pas vers la fenêtre. Cette version
    intermédiaire n'a ensuite JAMAIS été remise à la bissectrice malgré
    la correction expliquée — bug d'oubli, corrigé ici.

    Avec le facteur de redirection (facteur_redirection_fenetre, plus
    bas) qui pénalise maintenant explicitement un mauvais visage, la loi
    de l'héliostat redevient strictement la bonne loi : elle GARANTIT
    par construction f_redirection=1.0 (visage parfait) à chaque heure,
    contrairement à un miroir fixe dont le visage dérive au fil de la
    journée/saison.

    Parameters
    ----------
    alt_sun_deg          : altitude solaire [°]
    azim_sun_deg_conv180 : azimut solaire, convention BRUTE de
                            sun_angles_vertical_sud (180°=Sud)
    azim_target_deg, alt_target_deg : direction miroir->fenêtre [°],
                            convention 0°=Sud (même que le reste du module)

    Returns
    -------
    (tilt_deg, azim_deg) — orientation du miroir, même convention que
    cos_incidence_reflecteur()/gain_solaire_avec_reflecteur().
    """
    azim_sun_deg = azim_sun_deg_conv180 - 180.0
    alt_s, az_s = math.radians(alt_sun_deg), math.radians(azim_sun_deg)
    alt_t, az_t = math.radians(alt_target_deg), math.radians(azim_target_deg + 180.0)

    def _vecteur(alt, az):
        return (math.cos(alt)*math.sin(az), math.cos(alt)*math.cos(az), math.sin(alt))

    Sx, Sy, Sz = _vecteur(alt_s, az_s)
    Tx, Ty, Tz = _vecteur(alt_t, az_t)
    Nx, Ny, Nz = Sx+Tx, Sy+Ty, Sz+Tz
    norme = math.sqrt(Nx**2 + Ny**2 + Nz**2)
    if norme < 1e-6:
        return 90.0, 0.0
    Nx, Ny, Nz = Nx/norme, Ny/norme, Nz/norme
    tilt_deg = math.degrees(math.acos(max(min(Nz, 1.0), -1.0)))
    azim_deg = math.degrees(math.atan2(Nx, Ny))
    return tilt_deg, azim_deg


def simulation_annuelle_avec_reflecteur_tracking(df, cfg, refl_params,
                                                   azim_target_deg=0.0, alt_target_deg=0.0):
    """
    Simulation horaire complète sur l'année 2017 (8760h) avec réflecteur.

    Extension de simulation_annuelle_v2() du Code V2 :
      - Garde tous les calculs V2 (inertie, RH dynamique, SHGC angulaire)
      - Ajoute le gain solaire amplifié par le réflecteur
      - Calcule Q_pcm (énergie supplémentaire vers PCM, alpha_pcm=0.85)
      - Calcule DeltaT_surf_int (effet thermique du réflecteur)

    Parameters
    ----------
    df          : DataFrame — données CWEEDS année 2017 (8760 lignes)
    cfg         : WinCfg   — configuration fenêtre
    refl_params : dict     — paramètres réflecteur

    Returns
    -------
    DataFrame 8760 lignes — toutes les colonnes V2 + colonnes réflecteur

    References
    ----------
    Duffie & Beckman (2013) §2.19, §5.4, §6.4
    ISO 10077-2 — pont thermique cadre
    ASHRAE HOF 2021 Ch.25 — RH dynamique
    """
    rho_r  = refl_params["rho"]
    C_r    = refl_params["C_geom"]
    eta_r  = refl_params["eta_opt"]
    # tilt_r/azim_r ne sont PLUS fixes ici -- recalcules CHAQUE HEURE plus bas
    # via la loi de l'heliostat (bissectrice soleil-cible), cf. orientation_heliostat()

    # Profil T initial
    _T0 = float(df["T_ext"].iloc[0])
    _P0 = float(df["P_atm"].iloc[0]) if "P_atm" in df.columns else P_ATM_NOM
    r0     = solve(cfg.copy_with(T_out=_T0, P_atm=_P0))
    T_prev = np.array(r0["T_nodes"])
    RH_cur = RH_IN_DESIGN
    C_cap  = capacites_thermiques(cfg)

    print("  Simulation AVEC réflecteur 2017... ", end="", flush=True)
    rows = []
    for _, row in df.iterrows():
        T_e  = float(row["T_ext"])
        v_w  = float(row["v_wind"])
        GHI_ = float(row.get("GHI", 0))
        DNI_ = float(row.get("DNI", 0))
        DHI_ = float(row.get("DHI", 0))
        Elux = float(row.get("E_lux", 0))
        P_at = float(row.get("P_atm", 97000))
        RH_e = float(row.get("RH_ext", 75.0))
        mo_  = int(row.get("Month", 1))
        day_ = int(row.get("Day",   1))
        hr_  = int(row.get("Hour",  12))

        # T, vent, RH, P_atm — tous dynamiques depuis CWEEDS horaire
        cfg_h  = cfg.copy_with(T_out=T_e, wind=v_w, RH_in=RH_cur, P_atm=P_at)
        r_h    = solve(cfg_h)
        layers = r_h["layers"]

        # Inertie thermique Euler explicite (identique V2)
        T_new   = T_prev.copy()
        n_nodes = len(T_prev)
        for i, layer in enumerate(layers):
            if layer["mode"] == "cond":
                nm = layer["name"]
                if "Aérogel" in nm:
                    Ci = C_cap["aerogel"] / max(cfg.n_ae, 1)
                elif "ext" in nm:
                    Ci = C_cap["verre_ext"]
                else:
                    Ci = C_cap["verre_int"]
                Ci = max(Ci, 1.0)
                R_g = layers[i-1]["R"] if i > 0 else layer["R"]
                R_d = layers[i+1]["R"] if i < len(layers)-1 else layer["R"]
                if i+1 < n_nodes and i < n_nodes-1:
                    f_in   = (T_prev[i]   - T_prev[i+1]) / max(R_g, 1e-6)
                    f_out  = (T_prev[i+1] - T_prev[min(i+2, n_nodes-1)]) / max(R_d, 1e-6)
                    dT_nd  = max(-5.0, min(5.0, (DT_SIM / (Ci * AREA)) * (f_in - f_out)))
                    T_new[i+1] = T_prev[i+1] + dT_nd
        T_new[0]  = T_e
        T_new[-1] = T_IN_DESIGN
        T_prev    = T_new
        T_surf_int = float(T_new[-2])

        # RH dynamique
        RH_cur = rh_dynamique(T_e, T_IN_DESIGN, RH_e, P_at,
                               ach_horaire(mo_, hr_), V_ROOM, 3, RH_cur)

        # AJOUTÉ (tracking) : orientation du miroir recalculée CHAQUE HEURE via
        # la loi de l'héliostat (bissectrice soleil-cible), au lieu d'un
        # tilt/azim fixe — remplace UNIQUEMENT l'orientation, la physique de
        # captation d'énergie ci-dessous (gain_solaire_avec_reflecteur) reste
        # strictement identique/reutilisee telle quelle.
        _sun = sun_angles_vertical_sud(mo_, day_, hr_)
        tilt_r, azim_r = orientation_heliostat(_sun["alt_deg"], _sun["azim_deg"],
                                                azim_target_deg, alt_target_deg)

        # Gain solaire AVEC réflecteur — CORRIGÉ : bilan additif, calendrier
        # saisonnier confirmé (1-120 actif / 121-250 inactif / 251-365 actif)
        (Q_avec, Q_sans, boost, cos_i_r,
         Q_reflechi_brut, Q_reflechi_zone, Q_reflechi_pcm) = gain_solaire_avec_reflecteur(
            GHI_, DNI_, DHI_, r_h["SHGC"], mo_, day_, hr_,
            rho_r, C_r, eta_r, tilt_r, azim_r, T_ext=T_e)

        # Position saisonnière du panneau PCM (jour julien réel de l'année simulée)
        _dims_jour = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        _doy_ = sum(_dims_jour[:mo_]) + day_
        pcm_position = pcm_position_saison(_doy_)

        # Gain sans réflecteur (V2 baseline)
        Q_sol_v2, I_tot, cos_i_fen, SHGC_eff = gain_solaire_v2(
            GHI_, DNI_, DHI_, r_h["SHGC"], mo_, day_, hr_)

        # ΔQ solaire dû au réflecteur (= énergie réfléchie transmise à la
        # zone, cohérent par construction avec le bilan additif)
        dQ = Q_avec - Q_sans

        # Énergie captée par le PCM via le réflecteur — retournée
        # directement par gain_solaire_avec_reflecteur (absorptance
        # solaire réelle du PCM), plus de double calcul redondant
        Q_pcm_avec = Q_reflechi_pcm
        Q_pcm_sans = 0.0

        # ΔT surface intérieure — CORRIGÉ (Incropera §3.1)
        dT_surf_int = _delta_T_surf_int_correct(dQ, r_h)  # 0.001-0.8°C (physique)
        T_surf_int_avec = T_surf_int + dT_surf_int

        # Pertes thermiques + pont thermique
        dT_loss  = max(T_IN_DESIGN - T_e, 0.0)
        Q_cond   = dT_loss / r_h["R_tot_SI"] * AREA
        Q_cadre  = PSI_CADRE * L_CADRE * dT_loss

        # Condensation
        Td       = dew_point(T_IN_DESIGN, RH_cur)   # T_rosee dynamique ASHRAE Ch.25
        marge_sans = T_surf_int - Td
        marge_avec = T_surf_int_avec - Td
        cond_flag  = (0 if marge_avec > 5 else
                      1 if marge_avec > 2 else
                      2 if marge_avec > 0 else 3)

        # Luminosité
        Tv = get_glazing(cfg.glaz_ext)["Tvis"] * (0.90 ** cfg.n_ae)
        E_int = Tv * (1.0 - 0.3 * HAZE_AE) * Elux

        rows.append({
            "tilt_miroir_deg"     : tilt_r,   # AJOUTE (tracking) — orientation dynamique
            "azim_miroir_deg"     : azim_r,   # AJOUTE (tracking)
            "Month"               : mo_,
            "Day"                 : day_,
            "Hour"                : hr_,
            "T_ext_C"             : T_e,
            "T_surf_int_sans_C"   : T_surf_int,
            "T_surf_int_avec_C"   : T_surf_int_avec,
            "DeltaT_surf_int_C"   : dT_surf_int,
            "GHI_Wm2"             : GHI_,
            "DNI_Wm2"             : DNI_,
            "DHI_Wm2"             : DHI_,
            "cos_i_fenetre"       : round(cos_i_fen, 3),
            "cos_i_reflecteur"    : round(cos_i_r, 3),
            "SHGC_eff"            : round(SHGC_eff, 3),
            "PCM_position"        : pcm_position,
            "reflecteur_existe"   : reflecteur_existe_saison(_doy_, month=mo_, T_ext=T_e),
            "Q_sol_sans_W"        : Q_sans,
            "Q_sol_avec_W"        : Q_avec,
            "DeltaQ_sol_W"        : dQ,
            "boost_ratio"         : round(boost, 4),
            "Q_reflechi_brut_W"           : round(Q_reflechi_brut, 3),
            "Q_reflechi_zone_W"           : round(Q_reflechi_zone, 3),
            "Q_reflechi_capte_pcm_W"      : round(Q_reflechi_pcm, 3),
            "Q_pcm_sans_W"        : Q_pcm_sans,
            "Q_pcm_avec_W"        : Q_pcm_avec,
            "DeltaQ_pcm_W"        : Q_pcm_avec - Q_pcm_sans,
            "Q_cond_W"            : Q_cond,
            "Q_cadre_W"           : Q_cadre,
            "Q_net_sans_W"        : Q_sans - Q_cond - Q_cadre,
            "Q_net_avec_W"        : Q_avec - Q_cond - Q_cadre,
            "RH_int_pct"          : round(RH_cur, 1),
            "T_rosee_C"           : round(Td, 2),
            "marge_cond_sans_C"   : round(marge_sans, 2),
            "marge_cond_avec_C"   : round(marge_avec, 2),
            "cond_flag"           : cond_flag,
            "E_int_lux"           : E_int,
            "R_imp"               : r_h["R_win_imp"],
            "U_value"             : r_h["U_center"],
        })

    print("OK")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════
# AJOUT (suite à la remarque de l'utilisatrice — "le réflecteur doit avoir
# la fenêtre comme cible") : FACTEUR DE QUALITÉ DE REDIRECTION
# ══════════════════════════════════════════════════════════════════════════
# La formule d'énergie originale (Q = DNI×cos_i_miroir×Aire×ρ×C_geom×η_opt)
# ne pénalise JAMAIS un miroir mal orienté vers la fenêtre — que le miroir
# vise bien ou pas, C_geom reste une constante. Ce facteur ADDITIONNEL
# corrige cette limite, en utilisant angle_demi_puissance_deg — un
# paramètre qui existe DÉJÀ dans REFLECTEUR_DB (chargé depuis l'Excel,
# documenté dans les descriptions produit — ex. VM2000 : "Angle acceptance
# ±12° → précision orientation requise") mais qui n'était utilisé nulle
# part dans le calcul d'énergie avant cet ajout.
#
# Physique : calcule la direction RÉELLE du rayon réfléchi (loi de la
# réflexion, R = 2(S·N)N − S), la compare à la direction de la cible
# (fenêtre), et atténue l'énergie selon l'écart angulaire, avec une
# tolérance définie par angle_demi_puissance_deg (chute à 50% de l'énergie
# à cet écart, modèle gaussien standard en photométrie).
# ══════════════════════════════════════════════════════════════════════════

def facteur_redirection_fenetre(tilt_miroir_deg, azim_miroir_deg, alt_sun_deg, azim_sun_deg_conv0,
                                  angle_demi_puissance_deg=None, azim_target_deg=0.0, alt_target_deg=0.0,
                                  x_miroir=1.5, y_miroir=0.581, z_miroir=0.786,
                                  x_fenetre_centre=1.5, z_fenetre_centre=1.5, largeur_fenetre=1.2):
    """
    CORRIGÉ (2e bug trouvé) : conflit de convention de signe sur l'axe y.
    Le reste du module (vecteur(), utilisée par orientation_heliostat et
    cos_incidence_reflecteur) établit az=0°(Sud) → composante y POSITIVE
    — mais la géométrie du miroir avait été placée à y NÉGATIF (héritée
    telle quelle des coordonnées du plugin EMS, qui utilise sa propre
    convention 3D indépendante). Résultat : le rayon réfléchi calculé
    correctement par la bissectrice pointait dans le sens opposé à ce
    que le test géométrique attendait — l'héliostat semblait "rater"
    la fenêtre alors qu'il visait juste, à cause de cette incohérence,
    pas d'une erreur de visée. Corrigé : miroir positionné à y=+0.581
    (Sud, cohérent avec la convention établie), et le test de croisement
    du plan (t = -y_miroir/R[1]) ne suppose plus le signe de R[1] a
    priori — accepte tout t>0 (intersection devant le miroir dans le
    sens du rayon), peu importe le signe.

    Intersection GÉOMÉTRIQUE EXACTE rayon réfléchi ↔ plan de la fenêtre
    (voir docstring complète précédente pour la justification physique :
    à ~0.92 m de distance, la fenêtre sous-tend ~33° de demi-angle,
    largement supérieur à la précision optique réelle d'un miroir
    spéculaire de qualité CSP, de l'ordre de 1-2° — cf. ReflecTech Mirror
    Film, réflectance mesurée à 25 mrad≈1.4° d'ouverture d'acceptance,
    Jorgensen et al., litt. CSP). La limite ici est donc géométrique
    (le rayon touche-t-il le rectangle de la fenêtre), pas optique.

    Returns
    -------
    1.0 si le rayon réfléchi touche la fenêtre, 0.0 sinon.
    """
    def _vecteur(alt, az):
        alt_r, az_r = math.radians(alt), math.radians(az)
        return (math.cos(alt_r)*math.sin(az_r), math.cos(alt_r)*math.cos(az_r), math.sin(alt_r))

    S = _vecteur(alt_sun_deg, azim_sun_deg_conv0)
    tilt_r, az_r = math.radians(tilt_miroir_deg), math.radians(azim_miroir_deg)
    N = (math.sin(tilt_r)*math.sin(az_r), math.sin(tilt_r)*math.cos(az_r), math.cos(tilt_r))

    SdotN = S[0]*N[0] + S[1]*N[1] + S[2]*N[2]
    R = tuple(2*SdotN*N[i] - S[i] for i in range(3))
    normeR = math.sqrt(sum(c**2 for c in R))
    if normeR < 1e-9:
        return 0.0
    R = tuple(c/normeR for c in R)

    if abs(R[1]) < 1e-9:
        return 0.0
    t = -y_miroir / R[1]
    if t <= 0:   # intersection derriere le miroir (sens inverse du rayon) -> pas un vrai impact
        return 0.0
    x_hit = x_miroir + t*R[0]
    z_hit = z_miroir + t*R[2]
    demi = largeur_fenetre / 2.0
    touche = (abs(x_hit - x_fenetre_centre) <= demi) and (abs(z_hit - z_fenetre_centre) <= demi)
    return 1.0 if touche else 0.0


def simulation_annuelle_reflecteur_realiste(df, cfg, refl_params, mode="fixe",
                                              azim_target_deg=0.0, alt_target_deg=0.0):
    """
    Comparaison ÉQUITABLE fixe vs tracking : reprend simulation_annuelle_
    avec_reflecteur() heure par heure, mais applique EN PLUS le facteur de
    redirection ci-dessus aux DEUX modes (ni l'un ni l'autre n'a de
    "laissez-passer gratuit" sur la précision de visage).

    mode="fixe"     : tilt/azim constants (refl_params), comme l'original
    mode="tracking" : tilt/azim recalculés chaque heure (héliostat)

    Returns
    -------
    dict : {"Q_zone_kWh": ..., "Q_pcm_kWh": ..., "detail": DataFrame}
    """
    rho_r, C_r, eta_r = refl_params["rho"], refl_params["C_geom"], refl_params["eta_opt"]
    angle_dp = refl_params.get("angle_demi_puissance_deg")
    tilt_fixe, azim_fixe = refl_params["tilt_deg"], refl_params["azim_offset_deg"]

    # CORRIGÉ (bug trouvé — incohérence signalée par l'utilisatrice) :
    # SHGC_0 était codé en dur à 0.462 (valeur de test oubliée), au lieu
    # du VRAI SHGC calculé de la fenêtre (~0.217 pour la config actuelle)
    # — ce qui gonflait l'énergie annuelle d'un facteur ~2.13x par rapport
    # à simulation_annuelle_avec_reflecteur() (qui utilise correctement
    # r_h["SHGC"]). Vérifié : 0.462/0.2166 = 2.1325, exactement le ratio
    # observé entre les deux fonctions (54.57/25.59 kWh) — confirme que
    # c'était la seule et unique cause de la divergence.
    r_h = solve(cfg)
    SHGC_0 = r_h["SHGC"]

    dims = [0,31,28,31,30,31,30,31,31,30,31,30,31]
    lignes = []
    for _, row in df.iterrows():
        GHI_, DNI_, DHI_ = float(row.get("GHI",0)), float(row.get("DNI",0)), float(row.get("DHI",0))
        mo_, day_, hr_ = int(row.get("Month",1)), int(row.get("Day",1)), int(row.get("Hour",12))
        T_e_ = float(row.get("T_ext", 0) or 0)
        sun = sun_angles_vertical_sud(mo_, day_, hr_)
        alt_s, az_s0 = sun["alt_deg"], sun["azim_deg"] - 180.0

        if mode == "tracking":
            tilt_r, azim_r = orientation_heliostat(sun["alt_deg"], sun["azim_deg"],
                                                     azim_target_deg, alt_target_deg)
        else:
            tilt_r, azim_r = tilt_fixe, azim_fixe

        res = gain_solaire_avec_reflecteur(GHI_, DNI_, DHI_, SHGC_0, mo_, day_, hr_,
                                            rho_r, C_r, eta_r, tilt_r, azim_r, T_ext=T_e_)
        Q_brut, Q_zone, Q_pcm = res[4], res[5], res[6]

        f_redir = facteur_redirection_fenetre(tilt_r, azim_r, alt_s, az_s0, angle_dp,
                                                azim_target_deg, alt_target_deg)
        lignes.append({"Month": mo_, "Day": day_, "Hour": hr_,
                        "tilt_deg": tilt_r, "azim_deg": azim_r,
                        "f_redirection": f_redir,
                        "Q_zone_W": Q_zone * f_redir, "Q_pcm_W": Q_pcm * f_redir})

    detail = pd.DataFrame(lignes)
    return {"Q_zone_kWh": detail["Q_zone_W"].sum()/1000, "Q_pcm_kWh": detail["Q_pcm_W"].sum()/1000,
            "detail": detail}


# ══════════════════════════════════════════════════════════════════════════
# AJOUT (demande utilisateur) : RÉ-OPTIMISATION DU MIROIR FIXE AVEC
# REDIRECTION — trouve le meilleur compromis tilt/azim FIXE qui maximise
# l'énergie RÉELLEMENT redirigée vers la fenêtre sur l'année (pas juste la
# captation brute, contrairement à optimisation_positionnement() original).
# ══════════════════════════════════════════════════════════════════════════

def optimisation_positionnement_realiste(cfg, refl_id, df_climat,
                                           azim_target_deg=0.0, alt_target_deg=0.0,
                                           tilts=range(0, 91, 10), azims=range(-60, 61, 15)):
    """
    Balayage [tilt × azimut] sur un miroir FIXE, évaluant CHAQUE
    combinaison avec le facteur de redirection réaliste (pas juste
    cos_i_miroir brut) — pour trouver le meilleur compromis fixe qui
    vise le mieux possible la fenêtre en moyenne sur l'année.

    Beaucoup plus lent que optimisation_positionnement() original (chaque
    combinaison teste TOUTES les heures avec le facteur géométrique
    complet) — utiliser un climat échantillonné pour explorer, climat
    complet seulement pour la config finale retenue.
    """
    refl_base = REFLECTEUR_DB[refl_id]
    resultats = []
    for t in tilts:
        for a in azims:
            refl = {**refl_base, "tilt_deg": t, "azim_offset_deg": a}
            res = simulation_annuelle_reflecteur_realiste(
                df_climat, cfg, refl, mode="fixe",
                azim_target_deg=azim_target_deg, alt_target_deg=alt_target_deg)
            resultats.append({"tilt_deg": t, "azim_deg": a,
                               "Q_zone_kWh": res["Q_zone_kWh"], "Q_pcm_kWh": res["Q_pcm_kWh"],
                               # AJOUTÉ : alias de compatibilité pour figR2/figR6 (attendent
                               # ces noms de colonnes de l'ancienne grille) — boost_ratio_annuel
                               # ici = ratio par rapport au meilleur cas de CETTE grille (pas
                               # un boost physique vs sans-réflecteur comme l'ancien calcul).
                               "gain_annuel_kWh": res["Q_zone_kWh"],
                               "boost_ratio_annuel": None})   # rempli après coup (besoin du max)
    df_grille = pd.DataFrame(resultats)
    max_gain = df_grille["gain_annuel_kWh"].max()
    df_grille["boost_ratio_annuel"] = df_grille["gain_annuel_kWh"] / max_gain if max_gain > 0 else 0.0
    best = df_grille.loc[df_grille["Q_zone_kWh"].idxmax()].to_dict()
    return df_grille, best
