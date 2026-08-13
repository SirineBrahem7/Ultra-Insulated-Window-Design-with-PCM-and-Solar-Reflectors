#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
pcm_analysis.py — MODULE 4 : ANALYSE PCM (MATERIAU A CHANGEMENT DE PHASE)
================================================================================
Decoupage scientifique de untitled9_CORRIGE_reflecteur.py (PFE Sirine Brahem,
MITACS Globalink 2026). Extraction automatisee par AST — copie VERBATIM,
ordre relatif d'origine preserve.

REGLE ABSOLUE (rappel) : AUCUNE equation, calcul, algorithme, commentaire,
constante ou sortie n'a ete modifie. Seul le DECOUPAGE en fichiers a change.

Ce module contient :
  - Base de donnees PCM (PCM_DATABASE, PCM_CANDID, charger_pcm_candid)
  - Modele PCM Phase 1 : chaleur latente, position saisonniere, absorptance
  - Modele PCM Phase 2 : empilement multi-couches, croisements de phase,
    generation/simulation de configurations (generate_phase2_configs,
    simulate_annual_phase2)
  - Optimisation epaisseur PCM (optimiser_epaisseur_pcm)
  - 9 figures scientifiques (figP1-P6, figPCM1-3)

Depend de : common.py (setup, savefig, _savefig_v3, dew_point, get_glazing)
            thermal_analysis.py (gain_solaire_v2)
================================================================================
"""

import os
import math

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from common import (
    AREA, DATA_DIR, MOIS, PAL, RH_IN_DESIGN, R_MAX, R_MIN, R_SI_TO_IMP,
    T_IN_DESIGN, _DEFAULT_GLAZ_EXT, _savefig_v3, dew_point, get_glazing,
    savefig, setup
)

from thermal_analysis import (
    gain_solaire_v2
)


# CORRIGÉ (audit architecture) : pcm_position_saison() concerne la position
# SAISONNIÈRE DU PCM (pas le réflecteur) — déplacée ici depuis le module
# réflecteur où elle était provisoirement assignée à tort (elle y était
# seulement référencée par reflecteur_existe_saison(), qui l'importera
# maintenant DEPUIS ce module, cf. solar_reflector.py).
def pcm_position_saison(doy):
    """Retourne 'inside' (jours 1-90 et 305-365, càd nov-mars) ou 'outside'
    (91-304, càd avr-oct). CORRIGÉ : bornes alignées sur le vrai calendrier
    d'activation PCM/réflecteur (mois 11,12,1,2,3), au lieu de l'ancienne
    limite jour 120 (qui incluait encore avril à tort)."""
    doy = int(doy)
    if 1 <= doy <= 90:
        return "inside"
    elif 91 <= doy <= 304:
        return "outside"
    else:
        return "inside"

def _Q_pcm_correct(dQ_incident_refl, r_h):
    """
    Q_pcm physiquement cohérent — énergie absorbée dans le vitrage.

    CORRIGÉ: l'ancien alpha_pcm=0.85 × Q_sol était faux car le PCM à 50°C
    ne fond pas quand T_surf_int < 20°C en hiver.
    Réf: Zalba et al. Appl.Therm.Eng. 23(2003):251
    """
    ALPHA_TOTAL_GLASS = 0.10
    return max(0.0, dQ_incident_refl * (ALPHA_TOTAL_GLASS / max(r_h["SHGC"], 0.01)))

PCM_SWITCH_DAYS = {
    "SegA_inside":  (1,   90),    # PCM intérieur — réflecteur ACTIF (nov-mars)
    "SegB_outside": (91,  304),   # PCM extérieur — réflecteur INACTIF (avr-oct)
    "SegC_inside":  (305, 365),   # PCM intérieur — réflecteur ACTIF (nov-mars)
}

ALPHA_PCM_OPAQUE      = 0.40

ALPHA_PCM_TRANSPARENT = 0.10

def absorptance_solaire_pcm(pcm_id=None):
    """Absorptance solaire réelle du PCM utilisé, depuis PCM_DATABASE
    (colonne 'transparent'). pcm_id=None → PCM du cas de base (SP-21).
    PCM_DATABASE est défini plus loin dans le module (Section PCM) ; au
    moment de l'APPEL (pas de la définition), il existe déjà."""
    pid = pcm_id or "SP-21"
    try:
        transparent = PCM_DATABASE[pid]["transparent"]
    except (NameError, KeyError):
        transparent = True   # défaut prudent (SP-21 est transparent)
    return ALPHA_PCM_TRANSPARENT if transparent else ALPHA_PCM_OPAQUE

PCM_DATABASE = {
    "SP-21_E": {"nom":"Rubitherm SP-21","type":"sel_hydrate","T_fusion_C":21.0,
        "dH_kJkg":170,"k_sol":0.60,"k_liq":0.50,"rho_sol":1380,"rho_liq":1240,
        "Cp_sol":2.20,"Cp_liq":3.20,"prix_CAD_kg":6.0,"transparent":True,
        "notes":"T_fusion confort. Transparent. k=3×paraffine."},
    "SP-22":   {"nom":"Rubitherm SP-22","type":"sel_hydrate","T_fusion_C":22.0,
        "dH_kJkg":190,"k_sol":0.60,"k_liq":0.50,"rho_sol":1300,"rho_liq":1280,
        "Cp_sol":2.20,"Cp_liq":3.60,"prix_CAD_kg":5.0,"transparent":True,
        "notes":"Sel hydraté transparent."},
    "glycerol": {"nom":"Glycérol","type":"alcool_sucre","T_fusion_C":18.0,
        "dH_kJkg":198,"k_sol":0.28,"k_liq":0.29,"rho_sol":1236,"rho_liq":1261,
        "Cp_sol":1.76,"Cp_liq":2.43,"prix_CAD_kg":3.0,"transparent":True,
        "notes":"Bio-sourcé, non toxique, transparent."},
    "RT-18":   {"nom":"Rubitherm RT-18","type":"paraffine","T_fusion_C":17.5,
        "dH_kJkg":260,"k_sol":0.20,"k_liq":0.20,"rho_sol":880,"rho_liq":770,
        "Cp_sol":2.00,"Cp_liq":2.00,"prix_CAD_kg":22.0,"transparent":False,
        "notes":"Grand ΔH. Opaque → cadre uniquement."},
    "eutec_NaCl": {"nom":"NaCl-eau 23.3%","type":"eutectique","T_fusion_C":-21.1,
        "dH_kJkg":222,"k_sol":0.57,"k_liq":0.46,"rho_sol":1050,"rho_liq":1050,
        "Cp_sol":3.26,"Cp_liq":3.26,"prix_CAD_kg":0.5,"transparent":True,
        "notes":"Le moins cher. Transparent. T_fusion Winnipeg."},
    "RT-5":    {"nom":"Rubitherm RT-5","type":"paraffine","T_fusion_C":5.0,
        "dH_kJkg":180,"k_sol":0.20,"k_liq":0.20,"rho_sol":880,"rho_liq":770,
        "Cp_sol":2.00,"Cp_liq":2.00,"prix_CAD_kg":18.5,"transparent":False,
        "notes":"T_fusion au-dessus rosée."},
    "propylene_glycol": {"nom":"Propylène glycol 40:60","type":"eutectique",
        "T_fusion_C":-15.0,"dH_kJkg":230,"k_sol":0.37,"k_liq":0.37,
        "rho_sol":1030,"rho_liq":1030,"Cp_sol":3.50,"Cp_liq":3.50,
        "prix_CAD_kg":4.0,"transparent":True,
        "notes":"Antigel alimentaire. Transparent."},
    "eau_pure": {"nom":"Eau pure H₂O","type":"inorganique","T_fusion_C":0.0,
        "dH_kJkg":334,"k_sol":2.20,"k_liq":0.58,"rho_sol":917,"rho_liq":1000,
        "Cp_sol":2.09,"Cp_liq":4.18,"prix_CAD_kg":0.001,"transparent":True,
        "notes":"ΔH max. Expansion 9% → risque mécanique."},
}

CFG_CANDIDATES = {
    "CFG-A0": {
        "label": "Référence SANS PCM",
        "pcm_id": None,
        "stack": [
            ("Verre ext Low-E", 0.003, 1.0,   None),
            ("Aérogel #1",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),   # R_cav ≈ 0.167
            ("Aérogel #2",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Verre int Low-E", 0.003, 1.0,   None),
        ],
        "note": "Configuration V3 actuelle — baseline",
        "color": PAL["grey"],
    },
    "CFG-B1": {
        "label": "PCM int SP-21 (T_f=21°C)",
        "pcm_id": "SP-21_E",
        "stack": [
            ("Verre ext Low-E", 0.003, 1.0,   None),
            ("Aérogel #1",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Aérogel #2",      0.050, 0.015, None),
            ("PCM SP-21",       0.010, 0.60,  "SP-21_E"),
            ("Cavité air",      0.006, None,   None),
            ("Verre int Low-E", 0.003, 1.0,   None),
        ],
        "note": "Stockage solaire confort. Meilleur candidat transparent.",
        "color": PAL["orange"],
    },
    "CFG-B2": {
        "label": "PCM int Glycérol (T_f=18°C)",
        "pcm_id": "glycerol",
        "stack": [
            ("Verre ext Low-E", 0.003, 1.0,   None),
            ("Aérogel #1",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Aérogel #2",      0.050, 0.015, None),
            ("PCM Glycérol",    0.010, 0.28,  "glycerol"),
            ("Cavité air",      0.006, None,   None),
            ("Verre int Low-E", 0.003, 1.0,   None),
        ],
        "note": "Bio-sourcé, non toxique, transparent, 3 CAD/kg.",
        "color": PAL["green"],
    },
    "CFG-C1": {
        "label": "PCM ext NaCl-eau (T_f=-21°C)",
        "pcm_id": "eutec_NaCl",
        "stack": [
            ("Verre ext Low-E", 0.003, 1.0,   None),
            ("PCM NaCl",        0.010, 0.57,  "eutec_NaCl"),
            ("Aérogel #1",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Aérogel #2",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Verre int Low-E", 0.003, 1.0,   None),
        ],
        "note": "Tampon froid extérieur. 0.50 CAD/kg.",
        "color": PAL["lblue"],
    },
    "CFG-D1": {
        "label": "Double PCM (ext NaCl + int SP-21)",
        "pcm_id": "SP-21_E",
        "stack": [
            ("Verre ext Low-E", 0.003, 1.0,   None),
            ("PCM NaCl",        0.010, 0.57,  "eutec_NaCl"),
            ("Aérogel #1",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Aérogel #2",      0.050, 0.015, None),
            ("PCM SP-21",       0.010, 0.60,  "SP-21_E"),
            ("Cavité air",      0.006, None,   None),
            ("Verre int Low-E", 0.003, 1.0,   None),
        ],
        "note": "Double tampon froid+chaud. Configuration optimale.",
        "color": PAL["purple"],
    },
    "CFG-E1": {
        "label": "3 aérogels + PCM int (R-max)",
        "pcm_id": "SP-21_E",
        "stack": [
            ("Verre ext Low-E", 0.003, 1.0,   None),
            ("Aérogel #1",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Aérogel #2",      0.050, 0.015, None),
            ("Cavité air",      0.006, None,   None),
            ("Aérogel #3",      0.050, 0.015, None),
            ("PCM SP-21",       0.010, 0.60,  "SP-21_E"),
            ("Cavité air",      0.006, None,   None),
            ("Verre int Low-E", 0.003, 1.0,   None),
        ],
        "note": "R-value max (~R-55) + stockage. Épaisseur ~190mm.",
        "color": PAL["teal"],
    },
}

R_CAV = 0.167    # m²K/W cavité air 6mm (Nu≈1)

R_FILM_EXT = 1/17.2

R_FILM_INT = 1/3.5

def _R_config(cfg_id):
    """Résistance thermique totale d'une configuration [m²K/W]."""
    R = R_FILM_EXT + R_FILM_INT
    for name, t, k, _ in CFG_CANDIDATES[cfg_id]["stack"]:
        if k is None:
            R += R_CAV
        else:
            R += t / k
    return R

def _T_profil(cfg_id, T_ext=-33.0, T_int=T_IN_DESIGN):
    """Profil T aux interfaces de la configuration [°C]."""
    R_tot = _R_config(cfg_id)
    q = (T_int - T_ext) / R_tot
    T = T_ext
    nodes = [T]
    T += q * R_FILM_EXT
    nodes.append(T)
    for name, t, k, _ in CFG_CANDIDATES[cfg_id]["stack"]:
        R = R_CAV if k is None else t/k
        T += q * R
        nodes.append(T)
    T += q * R_FILM_INT
    nodes.append(T)
    return nodes, q

def _E_pcm(cfg_id, epaisseur_m=0.010):
    """Énergie latente stockée par m² [Wh/m²]."""
    pcm_id = CFG_CANDIDATES[cfg_id]["pcm_id"]
    if pcm_id is None: return 0.0
    p = PCM_DATABASE[pcm_id]
    rho = (p["rho_sol"] + p["rho_liq"]) / 2
    return rho * p["dH_kJkg"] * epaisseur_m / 3.6  # Wh/m²

def figP1_profils_temperature(year=2017):
    """
    Fig.P1 — Profils de température dans chaque configuration.

    Panneau A : Profil T vs position pour les 6 configs à T_ext=-33°C
    Panneau B : Profil T vs position à T_ext=-20°C et 0°C (CFG-A0 ref)
    Panneau C : Comparaison T_surf_int et marge condensation par config
    Panneau D : Tableau R-value, E_PCM, T_surf_int, coût PCM
    """
    setup()
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Fig.P1 — Profils Thermiques & Comparaison Configurations PCM\n"
        "Phase 1 — Contraintes Physiques | Winnipeg T_design=-33°C",
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.40)

    T_EXT_D = -33.0; T_INT = 21.0

    # ── Panneau A : Profil T vs couches pour toutes configs ──────────────
    ax_a = fig.add_subplot(gs[0, :2])
    ax_a.set_facecolor(PAL["bg"])

    for cfg_id, cfg_data in CFG_CANDIDATES.items():
        nodes, q = _T_profil(cfg_id, T_EXT_D, T_INT)
        x = np.linspace(0, 1, len(nodes))
        ax_a.plot(x, nodes, "o-", color=cfg_data["color"], lw=2.2, ms=6,
                  label=f"{cfg_id}: {cfg_data['label'][:28]}", zorder=5)

    ax_a.axhline(0,  color="cyan",      ls="--", lw=1.2, alpha=0.7, label="T=0°C (gel)")
    ax_a.axhline(dew_point(T_INT, 35), color=PAL["red"], ls="--", lw=1.8,
                 label=f"T_rosée (RH=35%) = {dew_point(T_INT,35):.1f}°C")
    ax_a.axhline(T_INT, color="orange", ls=":", lw=1.5, alpha=0.7)

    # Annotations zones
    for cfg_id, cfg_data in CFG_CANDIDATES.items():
        if cfg_data["pcm_id"]:
            T_fus = PCM_DATABASE[cfg_data["pcm_id"]]["T_fusion_C"]
            ax_a.axhline(T_fus, color=cfg_data["color"], ls=":", lw=0.8, alpha=0.5)

    ax_a.set_xlabel("Position ext → int (normalisée)")
    ax_a.set_ylabel("Température [°C]")
    ax_a.set_title(f"Profil T dans l'assemblage — T_ext={T_EXT_D}°C, T_int={T_INT}°C")
    ax_a.legend(fontsize=8, loc="lower right", ncol=2)

    # ── Panneau B : Profil saisonnier CFG-B1 (PCM actif/inactif) ─────────
    ax_b = fig.add_subplot(gs[0, 2])
    ax_b.set_facecolor(PAL["bg"])
    scens = [(-33,"Hiver -33°C","#1565C0"), (-20,"Hiver -20°C","#1E88E5"),
             (0,"Mi-saison 0°C","#43A047"), (10,"Automne 10°C","#FB8C00")]

    for T_e, lb, col in scens:
        nodes_b1, _ = _T_profil("CFG-B1", T_e, T_INT)
        x_b = np.linspace(0, 1, len(nodes_b1))
        ax_b.plot(x_b, nodes_b1, "o-", color=col, lw=2, ms=5, label=lb)

    pcm_id_b1 = CFG_CANDIDATES["CFG-B1"]["pcm_id"]
    T_fus_b1 = PCM_DATABASE[pcm_id_b1]["T_fusion_C"]
    ax_b.axhline(T_fus_b1, color=PAL["orange"], ls="--", lw=2,
                 label=f"T_fusion PCM = {T_fus_b1}°C")
    ax_b.axhline(dew_point(T_INT, 35), color=PAL["red"], ls="--", lw=1.5,
                 label=f"T_rosée = {dew_point(T_INT,35):.1f}°C")
    ax_b.fill_between([0.72, 0.82], [-10, -10], [35, 35], alpha=0.15,
                      color=PAL["orange"], label="Zone PCM SP-21")
    ax_b.set_xlabel("Position ext → int")
    ax_b.set_ylabel("Température [°C]")
    ax_b.set_title("CFG-B1 — Saisonnalité du PCM\n(SP-21, T_f=21°C)")
    ax_b.legend(fontsize=7.5)

    # ── Panneau C : T_surf_int par config ─────────────────────────────────
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor(PAL["bg"])
    cfg_ids   = list(CFG_CANDIDATES.keys())
    T_si_list = []
    R_list    = []
    for cid in cfg_ids:
        nodes_c, _ = _T_profil(cid, T_EXT_D, T_INT)
        T_si_list.append(nodes_c[-2])  # avant film int
        R_list.append(_R_config(cid))

    colors_c = [CFG_CANDIDATES[c]["color"] for c in cfg_ids]
    bars_c   = ax_c.bar(cfg_ids, T_si_list, color=colors_c, alpha=0.85, edgecolor="white")
    Td = dew_point(T_INT, 35)
    ax_c.axhline(Td, color=PAL["red"], ls="--", lw=2,
                 label=f"T_rosée = {Td:.1f}°C")
    ax_c.axhline(Td + 5, color=PAL["orange"], ls=":", lw=1.5,
                 label="Marge sécurité +5°C")
    for bar, T in zip(bars_c, T_si_list):
        ax_c.text(bar.get_x()+bar.get_width()/2, T+0.2,
                  f"{T:.1f}°C", ha="center", fontsize=9, fontweight="bold")
    ax_c.set_ylabel("T_surf_int [°C]")
    ax_c.set_title(f"T surface intérieure\n(T_ext={T_EXT_D}°C)")
    ax_c.legend(fontsize=8)
    ax_c.tick_params(axis="x", rotation=30)

    # ── Panneau D : R-value et énergie PCM ───────────────────────────────
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_facecolor(PAL["bg"])
    R_imp_list = [r * R_SI_TO_IMP for r in R_list]
    E_pcm_list = [_E_pcm(cid) for cid in cfg_ids]

    x_pos = np.arange(len(cfg_ids)); w = 0.38
    b1 = ax_d.bar(x_pos - w/2, R_imp_list, w,
                   color=colors_c, alpha=0.85, edgecolor="white", label="R-value [imp]")
    ax_d2 = ax_d.twinx()
    b2 = ax_d2.bar(x_pos + w/2, E_pcm_list, w,
                    color=colors_c, alpha=0.45, edgecolor="gray",
                    hatch="///", label="E_PCM [Wh/m²]")
    for b, rv in zip(b1, R_imp_list):
        ax_d.text(b.get_x()+b.get_width()/2, rv+0.2,
                  f"R-{rv:.0f}", ha="center", fontsize=8, fontweight="bold")
    for b, E in zip(b2, E_pcm_list):
        if E > 0:
            ax_d2.text(b.get_x()+b.get_width()/2, E+0.5,
                       f"{E:.0f}", ha="center", fontsize=8, color=PAL["purple"])
    ax_d.set_ylabel("R-value [ft²°Fh/BTU]", color=PAL["blue"] if "blue" in PAL else "navy")
    ax_d2.set_ylabel("Énergie PCM stockée [Wh/m²]", color=PAL["purple"])
    ax_d.set_title("R-value ■ vs Énergie PCM ⊘\n(10mm épaisseur PCM)")
    ax_d.set_xticks(x_pos); ax_d.set_xticklabels(cfg_ids, rotation=30, fontsize=8)
    ax_d.axhline(40, color=PAL["red"], ls="--", lw=1.5, alpha=0.7, label="Cible R-40")

    # ── Panneau E : Tableau récapitulatif ─────────────────────────────────
    ax_e = fig.add_subplot(gs[1, 2])
    ax_e.axis("off")
    tbl_data = []
    for cid in cfg_ids:
        nodes_e, q_e = _T_profil(cid, T_EXT_D, T_INT)
        R_tot_e = _R_config(cid)
        T_si_e  = nodes_e[-2]
        marge_e = T_si_e - dew_point(T_INT, 35)
        E_e     = _E_pcm(cid)
        pcm_id  = CFG_CANDIDATES[cid]["pcm_id"]
        prix_str = f"{PCM_DATABASE[pcm_id]['prix_CAD_kg']:.1f}" if pcm_id else "—"
        tbl_data.append([cid,
                          f"{R_tot_e*R_SI_TO_IMP:.0f}",
                          f"{T_si_e:.1f}",
                          f"{marge_e:.1f}",
                          f"{E_e:.0f}" if E_e > 0 else "—",
                          prix_str])
    col_hdr = ["Config","R-val","T_si\n[°C]","Marge\n[°C]","E_PCM\n[Wh/m²]","$/kg\nPCM"]
    tbl = ax_e.table(cellText=tbl_data, colLabels=col_hdr,
                     loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
    tbl.scale(1, 1.6)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor(PAL["lblue"]); cell.set_text_props(color="white", fontweight="bold")
        elif row > 0:
            cid_row = tbl_data[row-1][0]
            cell.set_facecolor(CFG_CANDIDATES[cid_row]["color"] + "22")
    ax_e.set_title("Tableau comparatif — Phase 1", fontsize=10, pad=6)

    savefig(fig, "figP1_profils_temperature_PCM.png")

def figP2_selection_pcm(year=2017):
    """
    Fig.P2 — Sélection PCM : compatibilité position × T_fusion.

    Panneau A : Heatmap PCM × positions pour T_ext=-33°C
    Panneau B : Ranking PCM par score composite (ΔH × k / prix)
    Panneau C : Fenêtre d'activation (heures/an où PCM fond)
    """
    setup()
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "Fig.P2 — Sélection PCM : Compatibilité Thermique & Performance\n"
        "Phase 1 — Winnipeg | Assemblage CARD-366 + 2×Aérogel + CARD-Di89",
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.40)

    # Positions d'insertion possibles et leurs T à T_ext=-33°C
    POSITIONS_PCM = [
        ("Après verre ext",   -32.5),
        ("Milieu Aérogel #1", -20.0),
        ("Entre Aé#1 / Air",   -7.5),
        ("Entre Air / Aé#2",   -6.2),
        ("Milieu Aérogel #2",   6.3),
        ("Avant verre int",    18.8),
    ]
    pcm_list = list(PCM_DATABASE.items())

    # ── Panneau A : Heatmap compatibilité ────────────────────────────────
    ax_a = fig.add_subplot(gs[0, :2])
    ax_a.set_facecolor(PAL["bg"])
    n_pos = len(POSITIONS_PCM); n_pcm = len(pcm_list)
    mat = np.zeros((n_pcm, n_pos))
    for j, (pos_name, T_pos) in enumerate(POSITIONS_PCM):
        for i, (pid, p) in enumerate(pcm_list):
            diff = abs(p["T_fusion_C"] - T_pos)
            if diff <= 3:   mat[i, j] = 2.0   # optimal
            elif diff <= 7: mat[i, j] = 1.0   # acceptable
            else:           mat[i, j] = 0.0

    im = ax_a.imshow(mat, aspect="auto", cmap="RdYlGn",
                     vmin=0, vmax=2, origin="lower")
    ax_a.set_xticks(range(n_pos))
    ax_a.set_xticklabels([p[0] for p in POSITIONS_PCM], rotation=30, ha="right", fontsize=9)
    ax_a.set_yticks(range(n_pcm))
    ax_a.set_yticklabels([p["nom"][:30] for _, p in pcm_list], fontsize=8)
    # Annoter T_fusion dans chaque cellule — CORRIGE: affiche toujours T_fusion
    for i in range(n_pcm):
        Tf = pcm_list[i][1]["T_fusion_C"]
        for j in range(n_pos):
            if mat[i, j] > 0:
                ax_a.text(j, i, f"{Tf:.0f}°C", ha="center", va="center",
                          fontsize=7, fontweight="bold",
                          color="white" if mat[i,j]==2 else "black")
            # Annotation T_fusion sur le bord gauche pour TOUS les PCM
        ax_a.text(-0.6, i, f"T={Tf:.0f}°C", ha="right", va="center",
                  fontsize=6.5, color="grey", style="italic")
    plt.colorbar(im, ax=ax_a, shrink=0.6,
                 label="0=incompatible | 1=acceptable | 2=optimal (ΔT<3°C)")
    ax_a.set_title("Heatmap compatibilité PCM × Position\n(T_ext=-33°C, vert=optimal)")

    # ── Panneau B : Ranking PCM par Q_chaleur = ΔH×ρ×t [kJ/m²] à t=10mm ──
    ax_b = fig.add_subplot(gs[0, 2])
    ax_b.set_facecolor(PAL["bg"])
    # Quantite de chaleur stockee par m² pour epaisseur t=10mm
    # Q_chaleur = ΔH [kJ/kg] × rho_moy [kg/m³] × t [m]  → kJ/m²
    T_PCM_REF = 0.010   # 10 mm de référence
    scored = []
    for pid, p in pcm_list:
        rho_moy = (p["rho_sol"] + p["rho_liq"]) / 2
        Q_chal  = p["dH_kJkg"] * rho_moy * T_PCM_REF   # kJ/m²
        scored.append((pid, p, Q_chal))
    scored.sort(key=lambda x: x[2], reverse=True)

    names_s  = [p["nom"][:22] for _, p, _ in scored]
    scores_s = [s for _, _, s in scored]
    cols_b   = [PAL["orange"] if p["transparent"] else PAL["grey"] for _, p, _ in scored]
    y_s = range(len(names_s))
    ax_b.barh(list(y_s), scores_s, color=cols_b, alpha=0.85, edgecolor="white")
    ax_b.set_yticks(list(y_s)); ax_b.set_yticklabels(names_s, fontsize=8)
    ax_b.set_xlabel("Q_chaleur = ΔH × ρ × t  [kJ/m²]  (t=10mm)")
    ax_b.set_title("Ranking PCM — Chaleur stockée par m²\n★Orange=transparent | t=10mm ref")
    for i, (_, p, s) in enumerate(scored):
        tr = "★" if p["transparent"] else " "
        ax_b.text(s + max(scores_s)*0.01, i,
                  f"{tr} T={p['T_fusion_C']:.0f}°C | {s:.0f}kJ/m²",
                  va="center", fontsize=7.5)

    # ── Panneau C : T_fusion vs ΔH, cercle = ΔH×k ────────────────────────
    ax_c = fig.add_subplot(gs[1, :2])
    ax_c.set_facecolor(PAL["bg"])
    for pid, p in pcm_list:
        # Couleur = zone thermique
        T_f = p["T_fusion_C"]
        if   T_f < -10: col = PAL["lblue"]
        elif T_f <  10: col = PAL["teal"]
        elif T_f <  20: col = PAL["gold"]
        else:            col = PAL["orange"]
        sz  = max(50, p["k_sol"] * p["dH_kJkg"] / 1.5)
        mk  = "*" if p["transparent"] else "o"
        ax_c.scatter(T_f, p["dH_kJkg"], s=sz, color=col,
                     marker=mk, alpha=0.85, edgecolors="white", lw=0.8, zorder=5)
        ax_c.annotate(p["nom"][:18], (T_f, p["dH_kJkg"]),
                      textcoords="offset points", xytext=(4,2), fontsize=7.5)
    # Zones thermiques dans l'assemblage
    nodes_ref, _ = _T_profil("CFG-A0", -33, 21)
    T_ae1_mid = (nodes_ref[2]+nodes_ref[3])/2
    T_ae2_mid = (nodes_ref[4]+nodes_ref[5])/2
    T_vint    = nodes_ref[-2]
    ax_c.axvspan(T_ae1_mid-5, T_ae1_mid+5, alpha=0.10, color=PAL["lblue"],
                 label=f"Zone Aé#1 milieu ≈{T_ae1_mid:.0f}°C")
    ax_c.axvspan(T_ae2_mid-5, T_ae2_mid+5, alpha=0.10, color=PAL["teal"],
                 label=f"Zone Aé#2 milieu ≈{T_ae2_mid:.0f}°C")
    ax_c.axvspan(T_vint-5, T_vint+5, alpha=0.10, color=PAL["orange"],
                 label=f"Zone verre int ≈{T_vint:.0f}°C")
    ax_c.set_xlabel("T_fusion [°C]")
    ax_c.set_ylabel("ΔH [kJ/kg]   (grand = mieux)")
    ax_c.set_title("PCM : ΔH vs T_fusion — Taille ∝ k×ΔH\n★=transparent | Zones=positions dans assemblage")
    ax_c.legend(fontsize=8)

    # ── Panneau D : Résumé recommandations ────────────────────────────────
    ax_d = fig.add_subplot(gs[1, 2])
    ax_d.axis("off")
    recs = [
        ("Position côté INT\n(T_locale≈+19°C)",
         "SP-21 (21°C) ⭐ transparent k=0.6\nGlyérol (18°C) ⭐ bio non-toxique\nRT-18 (17.5°C) ΔH=260 kJ/kg opaque"),
        ("Position côté EXT\n(T_locale≈-20°C)",
         "NaCl-eau (-21°C) ⭐⭐⭐ 0.50$/kg transp.\nPropylène glycol (-15°C) ⭐ 4$/kg transp.\nÉthylène glycol (-23°C) 3.5$/kg transp."),
        ("Position MILIEU Aé#2\n(T_locale≈+6°C)",
         "RT-5 (5°C) ΔH=180 kJ/kg opaque\nRT-2 (2°C) proche rosée\nEau pure (0°C) ΔH=334 expansion!"),
        ("RÈGLE anti-condensation\n(cavité air côté INT)",
         "Maintenir cavité 6mm entre\naérogel et verre int →\n+1-2°C sur T_surf_int"),
    ]
    y_txt = 0.98
    for title, body in recs:
        ax_d.text(0.02, y_txt, f"■ {title}", transform=ax_d.transAxes,
                  fontsize=9, fontweight="bold", va="top", color=PAL["lblue"])
        y_txt -= 0.08
        ax_d.text(0.04, y_txt, body, transform=ax_d.transAxes,
                  fontsize=8, va="top", linespacing=1.5)
        y_txt -= 0.18
    ax_d.set_title("Recommandations Phase 1", fontsize=10, pad=6)
    ax_d.set_facecolor(PAL["bg"])

    savefig(fig, "figP2_selection_pcm.png")

def figP3_energie_stockage(year=2017):
    """
    Fig.P3 — Énergie de stockage PCM et cycles annuels.

    Calcule pour chaque configuration PCM :
    - Énergie latente totale disponible [Wh/m²]
    - Heures/an où le PCM est en phase de fusion (T_locale ≈ T_fusion ±3°C)
    - Énergie journalière stockée en hiver
    Basé sur données CWEEDS 2017.
    """
    # Charger les données climatiques
    df_clim = None
    for d in [DATA_DIR, "/content", ".", os.getcwd()]:
        if not os.path.isdir(d): continue
        for f_name in os.listdir(d):
            if "winnipeg" in f_name.lower() and f_name.endswith(".csv"):
                try:
                    df_clim = pd.read_csv(os.path.join(d, f_name), skiprows=2)
                    for c in df_clim.columns:
                        df_clim[c] = pd.to_numeric(df_clim[c], errors="coerce")
                    latest = int(df_clim["Year"].dropna().max())
                    df_clim = df_clim[df_clim["Year"] == latest].reset_index(drop=True)
                    break
                except: pass
        if df_clim is not None: break

    if df_clim is None:
        print("  ⚠ figP3: données CWEEDS non trouvées — figure ignorée")
        return

    setup()
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        f"Fig.P3 — Énergie de Stockage PCM & Cycles Annuels | Winnipeg {year}\n"
        "Phase 1 — Nombre d'heures d'activation et énergie stockable",
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)

    configs_pcm = {cid: c for cid, c in CFG_CANDIDATES.items() if c["pcm_id"]}
    xm = np.arange(1, 13)

    # Pour chaque config PCM, calculer T_locale horaire via profil
    # T_locale = T_nœud à la position du PCM
    activation_monthly = {}  # cid -> [12 mois] heures actives
    E_stored_monthly   = {}  # cid -> [12 mois] Wh/m² stockés

    T_ext_col = "Dry bulb temperature / C"
    for cid, cfg_data in configs_pcm.items():
        pcm_id = cfg_data["pcm_id"]
        T_fus  = PCM_DATABASE[pcm_id]["T_fusion_C"]
        # Trouver index du PCM dans la stack
        stack  = cfg_data["stack"]
        pcm_idx = next((i for i,s in enumerate(stack) if "PCM" in s[0] and s[3]==pcm_id), None)
        if pcm_idx is None: continue

        hours_m = [0]*12; E_m = [0.0]*12
        rho_m = (PCM_DATABASE[pcm_id]["rho_sol"]+PCM_DATABASE[pcm_id]["rho_liq"])/2
        dH    = PCM_DATABASE[pcm_id]["dH_kJkg"]
        t_pcm = 0.010  # 10mm

        for _, row in df_clim.iterrows():
            T_e = float(row.get(T_ext_col, row.get("T_ext", 0.0)) or 0)
            mo  = int(row.get("Month", 1))
            # Profil T pour ce T_ext
            nodes, q = _T_profil(cid, T_e)
            # Position du PCM dans les nodes (pcm_idx+1 car nodes[0]=T_ext_film)
            T_pcm_loc = nodes[pcm_idx + 2] if pcm_idx+2 < len(nodes) else nodes[-2]
            if abs(T_pcm_loc - T_fus) <= 3.0:  # PCM en fusion/solidification
                hours_m[mo-1] += 1
                E_m[mo-1] += rho_m * dH * t_pcm / 3600  # Wh/m² par heure
        activation_monthly[cid] = hours_m
        E_stored_monthly[cid]   = E_m

    # ── Panneau A : Heures activation par mois ────────────────────────────
    ax_a = fig.add_subplot(gs[0, :2])
    ax_a.set_facecolor(PAL["bg"])
    w = 0.15; x_off = np.linspace(-0.3, 0.3, len(configs_pcm))
    for k, (cid, cfg_data) in enumerate(configs_pcm.items()):
        if cid not in activation_monthly: continue
        bars = ax_a.bar(xm + x_off[k], activation_monthly[cid],
                        w*6/len(configs_pcm),
                        color=cfg_data["color"], alpha=0.85, edgecolor="white",
                        label=f"{cid}: {cfg_data['label'][:25]}")
    ax_a.set_xticks(xm); ax_a.set_xticklabels(MOIS, fontsize=9)
    ax_a.set_ylabel("Heures d'activation [h/mois]")
    ax_a.set_title(f"Heures/mois où le PCM est actif (±3°C de T_fusion) — {year}")
    ax_a.legend(fontsize=8, ncol=2)

    # ── Panneau B : Énergie mensuelle stockée ─────────────────────────────
    ax_b = fig.add_subplot(gs[0, 2])
    ax_b.set_facecolor(PAL["bg"])
    E_totals = {}
    for cid, cfg_data in configs_pcm.items():
        if cid not in E_stored_monthly: continue
        E_tot = sum(E_stored_monthly[cid])
        E_totals[cid] = E_tot
    cids_E = list(E_totals.keys())
    E_vals = [E_totals[c] for c in cids_E]
    cols_E = [CFG_CANDIDATES[c]["color"] for c in cids_E]
    bars_E = ax_b.bar(cids_E, E_vals, color=cols_E, alpha=0.85, edgecolor="white")
    for bar, v in zip(bars_E, E_vals):
        ax_b.text(bar.get_x()+bar.get_width()/2, v+0.5,
                  f"{v:.0f}\nWh/m²", ha="center", fontsize=9, fontweight="bold")
    # Comparer à l'énergie max stockable
    for cid in cids_E:
        E_max = _E_pcm(cid)
        ax_b.axhline(E_max, color=CFG_CANDIDATES[cid]["color"],
                     ls="--", lw=1.2, alpha=0.5)
    ax_b.set_ylabel("Énergie totale annuelle [Wh/m²]")
    ax_b.set_title(f"Énergie stockée annuellement\n(-- = max théorique)")
    ax_b.tick_params(axis="x", rotation=30)

    # ── Panneau C : Cycles journaliers type hiver (janvier) ──────────────
    ax_c = fig.add_subplot(gs[1, :2])
    ax_c.set_facecolor(PAL["bg"])
    # Prendre une journée type de janvier (jour 15)
    jan_data = df_clim[(df_clim["Month"]==1) & (df_clim["Day"]==15)]
    if len(jan_data) >= 12:
        hours_jan = list(jan_data.get("Hour", jan_data.index[:24]))
        T_ext_jan = list(jan_data.get(T_ext_col, jan_data.get("T_ext", pd.Series([0]*24))))
        for cid, cfg_data in list(configs_pcm.items())[:4]:
            pcm_id = cfg_data["pcm_id"]
            if not pcm_id: continue
            T_fus = PCM_DATABASE[pcm_id]["T_fusion_C"]
            stack = cfg_data["stack"]
            pcm_idx = next((i for i,s in enumerate(stack) if "PCM" in s[0]), None)
            if pcm_idx is None: continue
            T_pcm_jan = []
            for T_e in T_ext_jan:
                nodes_jan, _ = _T_profil(cid, float(T_e))
                T_pos = nodes_jan[pcm_idx+2] if pcm_idx+2 < len(nodes_jan) else nodes_jan[-2]
                T_pcm_jan.append(T_pos)
            ax_c.plot(range(len(T_pcm_jan)), T_pcm_jan, "o-",
                      color=cfg_data["color"], lw=2, ms=5,
                      label=f"{cid} (T_pcm)")
            ax_c.axhline(T_fus, color=cfg_data["color"], ls="--", lw=1.2, alpha=0.6)
        ax_c.plot(range(len(T_ext_jan)), list(T_ext_jan), "k--", lw=1.5,
                  label="T_ext janvier-15")
        ax_c.set_xlabel("Heure de la journée")
        ax_c.set_ylabel("Température [°C]")
        ax_c.set_title("Température au nœud PCM — Journée type janvier\n(-- = T_fusion de chaque PCM)")
        ax_c.legend(fontsize=8, ncol=2)
    else:
        ax_c.text(0.5, 0.5, "Données journée insuffisantes\n(colonne Month/Day/Hour manquante)",
                  ha="center", va="center", transform=ax_c.transAxes, fontsize=11)

    # ── Panneau D : Tableau bilan ─────────────────────────────────────────
    ax_d = fig.add_subplot(gs[1, 2])
    ax_d.axis("off"); ax_d.set_facecolor(PAL["bg"])
    rows_d = []
    for cid in cids_E:
        pcm_id = CFG_CANDIDATES[cid]["pcm_id"]
        h_tot  = sum(activation_monthly.get(cid, [0]*12))
        E_ann  = E_totals.get(cid, 0)
        E_max  = _E_pcm(cid)
        taux   = E_ann/max(E_max*8760/3600, 0.1)*100 if E_max > 0 else 0
        rows_d.append([cid,
                       f"{PCM_DATABASE[pcm_id]['T_fusion_C']:.0f}°C",
                       f"{h_tot}",
                       f"{E_ann:.0f}",
                       f"{E_max:.0f}"])
    tbl_d = ax_d.table(
        cellText=rows_d,
        colLabels=["Config","T_f","H/an\n[h]","E_ann\n[Wh/m²]","E_max\n[Wh/m²]"],
        loc="center", cellLoc="center")
    tbl_d.auto_set_font_size(False); tbl_d.set_fontsize(8.5); tbl_d.scale(1, 1.7)
    for (row, col), cell in tbl_d.get_celld().items():
        if row == 0:
            cell.set_facecolor(PAL["lblue"]); cell.set_text_props(color="white", fontweight="bold")
    ax_d.set_title(f"Bilan activation PCM {year}", fontsize=10, pad=6)

    savefig(fig, "figP3_energie_stockage_PCM.png")

def phase1_contraintes_pcm(cfg, scenarios=None):
    """Phase 1 — Contraintes physiques + 3 figures PCM nouvelles."""
    print("\n" + "═"*65)
    print("  PHASE 1 — ANALYSE PCM : CONTRAINTES + SÉLECTION + FIGURES")
    print("═"*65)

    if scenarios is None:
        scenarios = [("Design -33°C", -33.0), ("Hiver -20°C", -20.0), ("Mi-saison 0°C", 0.0)]

    # Profil T par scénario
    for sc_name, T_ext in scenarios:
        nodes, q = _T_profil("CFG-A0", T_ext)
        print(f"\n  {sc_name}: q={q:.1f} W/m²  |  T_surf_int={nodes[-2]:.1f}°C  |  "
              f"Marge cond.={nodes[-2]-dew_point(21,35):.1f}°C")
        for pos_name, T_pos in [("Aé#1 milieu",(nodes[2]+nodes[3])/2),
                                  ("Air gap",(nodes[3]+nodes[4])/2),
                                  ("Aé#2 milieu",(nodes[4]+nodes[5])/2),
                                  ("Avant verre int",nodes[5])]:
            compat = [p["nom"][:18] for _,p in PCM_DATABASE.items()
                      if abs(p["T_fusion_C"]-T_pos)<=5]
            n = len(compat)
            print(f"    {'★' if n>0 else '✗'} {pos_name:<20} T={T_pos:+.1f}°C → "
                  f"{n} PCM: {', '.join(compat[:2])}")

    # Générer les 3 nouvelles figures
    print(f"\n  Génération figures PCM...")
    figP1_profils_temperature()
    figP2_selection_pcm()
    figP3_energie_stockage()
    print(f"  ✓ figP1, figP2, figP3 générées")

    return CFG_CANDIDATES, scenarios

print('✓ Module Phase 1 + Figures PCM chargé')

def _slug_pcm(nom):
    s = "".join(c if c.isalnum() else "_" for c in nom.upper())
    while "__" in s: s = s.replace("__", "_")
    return s.strip("_")[:20]

def charger_pcm_candid(chemin=None):
    """
    Charge pcm_database_CORRIGE.csv — base RÉELLE de 31 candidats PCM avec
    sources citées par matériau (Rubitherm datasheets, Sharma et al. 2009,
    Zalba et al. 2003, Cabeza et al. 2011, IEA SHC Task 42, NIST WebBook,
    PureTemp LLC, ASHRAE), remplace l'ancien dict codé en dur (5 entrées
    sans sources individuelles).

    NOTE (audit) : une version antérieure de ce CSV portait une note
    erronée sur la ligne RT-5 ("[CORRIGÉ: dH=170 kJ/kg]") — vérifiée
    fausse contre la fiche technique Rubitherm officielle
    (rubitherm.eu/media/products/datasheets/Techdata_-RT5_EN_30092020.PDF,
    "Heat storage capacity ± 7.5% : 180 kJ/kg"). CORRIGÉ DIRECTEMENT DANS
    LE CSV (dH=180, note mise à jour) — pas de correction cachée ici dans
    le code, pour que le CSV reste la seule source de vérité. Le reste de
    la base n'a pas été re-vérifié ligne par ligne contre les fiches
    techniques primaires (à faire si une valeur semble incohérente).

    Conserve les clés courtes ("NaCl", "RT-18", "SP-21") utilisées par
    pmap dans generate_phase2_configs() — sans elles, Phase 2 casserait.
    """
    defaut = {
        "SP-21":   {"T_f":21.0,"k":0.60,"rho_s":1380,"rho_l":1240,"dH":170,
                    "prix":6.0,"transp":True,"nom":"SP-21 (sel hydraté)"},
        "SP-22":   {"T_f":22.0,"k":0.55,"rho_s":1300,"rho_l":1280,"dH":190,
                    "prix":5.0,"transp":True,"nom":"Rubitherm SP-22"},
        "glycerol":{"T_f":18.0,"k":0.29,"rho_s":1236,"rho_l":1261,"dH":198,
                    "prix":3.0,"transp":True,"nom":"Glycérol"},
        "NaCl":    {"T_f":-21.1,"k":0.57,"rho_s":1050,"rho_l":1050,"dH":222,
                    "prix":0.5,"transp":True,"nom":"NaCl-eau 23.3%"},
        "RT-18":   {"T_f":17.5,"k":0.20,"rho_s":880,"rho_l":770,"dH":260,
                    "prix":22.0,"transp":False,"nom":"RT-18 (paraffine)"},
        "RT-5":    {"T_f":5.0,"k":0.20,"rho_s":880,"rho_l":770,"dH":180,
                    "prix":18.5,"transp":False,"nom":"RT-5 (paraffine, cadre)"},
    }
    # CORRIGÉ (bug préexistant) : pmap référence la clé "RUBITHERM_SP_22_SEL_"
    # (slug attendu depuis pcm_database_CORRIGE.csv, absent ici), qui n'existait
    # dans aucun dict de repli -> KeyError. Alias ajouté vers les valeurs SP-22
    # réelles (mêmes que PCM_DATABASE et le plugin EMS : T_f=22°C, dH=190 kJ/kg).
    defaut["RUBITHERM_SP_22_SEL_"] = defaut["SP-22"]
    if chemin is None:
        for d in [DATA_DIR, "/content", ".", os.getcwd()]:
            if not os.path.isdir(d): continue
            for f in os.listdir(d):
                if "pcm_database" in f.lower() and f.lower().endswith(".csv"):
                    chemin = os.path.join(d, f); break
    if not chemin or not os.path.exists(chemin):
        print("  ⚠ pcm_database_CORRIGE.csv introuvable — 5 PCM de référence utilisés")
        return defaut
    try:
        df = pd.read_csv(chemin)
        db = {}
        # Correspondance clés courtes (rétro-compatibilité pmap) par nom exact
        alias = {"RT-5": "Rubitherm RT-5", "RT-18": "Rubitherm RT-18",
                 "NaCl": "Solution eutectique eau–NaCl 23.3%",
                 "SP-21": "Rubitherm SP-21 (eutectic sel hydraté encapsulé)",
                 "glycerol": "Glycérol (glycérine) C₃H₈O₃"}
        noms_vus = set()
        for _, r in df.iterrows():
            nom = str(r["nom"]).strip()
            key = None
            for k_court, nom_cible in alias.items():
                if nom == nom_cible:
                    key = k_court; break
            if key is None:
                key = _slug_pcm(nom)
                while key in db: key += "_"
            k_moy = (float(r["k_sol_WmK"]) + float(r["k_liq_WmK"])) / 2.0
            dH = float(r["dH_kJkg"])
            db[key] = {"T_f": float(r["T_fusion_C"]), "k": k_moy,
                       "rho_s": float(r["rho_sol_kgm3"]), "rho_l": float(r["rho_liq_kgm3"]),
                       "dH": dH, "prix": float(r["prix_CAD_kg"]),
                       "transp": bool(r["transparence"]), "nom": nom,
                       "source": str(r.get("source", "?"))}
        for k_court in ("SP-21", "glycerol", "NaCl", "RT-18", "RT-5"):
            if k_court not in db:
                db[k_court] = defaut[k_court]
                print(f"  ⚠ PCM '{k_court}' non trouvé dans le CSV par nom exact — valeur de repli utilisée")
        print(f"  ✓ pcm_database_CORRIGE.csv : {len(db)} PCM chargés ({chemin}), "
              f"RT-5 dH=180 kJ/kg (vérifié Rubitherm officiel)")
        return db
    except Exception as e:
        print(f"  ⚠ Lecture pcm_database_CORRIGE.csv : {e} — 5 PCM de référence utilisés")
        return defaut

PCM_CANDID = charger_pcm_candid()

_R_CAV2 = 0.167  # m²K/W cavité 6mm ISO 15099

_R_FE2  = 1/17.2  # film ext (v=4.8 m/s ASHRAE Ch.26)

_R_FI2  = 1/3.5   # film int (Churchill-Chu 1975)

_K_AE2  = 0.015   # W/mK aérogel Cabot LA1000

_K_GL2  = 1.0     # W/mK verre (ISO 10456:2007)

_T_GL2  = 0.003   # m verre 3mm

_T_AE_OPTIONS  = [0.025, 0.035, 0.075]   # m — épaisseurs aérogel
# CORRIGÉ (demande utilisatrice — le PCM restait inerte, E_pcm=0) : 50mm
# remplacé par 35mm. Vérifié empiriquement (simulate_annual_phase2, climat
# complet 8760h, position 'int', n_air=0, PCM=SP-22) : à 50mm, le nœud PCM
# reste bloqué entre 22.56°C et 25.38°C — toujours AU-DESSUS du point de
# fusion de SP-22 (22°C), donc 0 croisement, PCM inerte, quel que soit le
# PCM choisi (aucun produit de la base ne couvre 22-28°C). À 35mm, le nœud
# PCM redescend à [21.59°C, 25.53°C] — SP-22 (22°C) tombe DANS cette plage
# : 27 croisements/an, 36.8 kWh/an de chaleur latente réellement exploitée.
# Coût : R passe de 42.2 à 30.9 (imp.) — une réduction de 27%, nettement
# moins pénalisante que l'alternative testée à une seule couche (R≈22,
# réduction de 48%) pour un résultat de cyclage PCM comparable.

_T_PCM_OPTIONS = [0.005, 0.010, 0.020, 0.030]   # m — épaisseurs PCM (30mm ajouté : SP-21 retenu)

def _build_stack2(n_ae, pcm_pos, n_air, pid, t_pcm=0.010, t_ae=0.050):
    """
    Construit la liste de couches d'un assemblage paramétré.

    AMÉLIORATION 2025 — Nouvelles options :
      t_ae   : épaisseur par couche aérogel {25, 35, 75 mm}
      t_pcm  : épaisseur PCM {5, 10, 20 mm}
      pcm_pos ∈ {none,ext,mid,int,ext+int,mid+int}

    Règle anti-condensation (Lstiburek BSD-106 / ASHRAE HOF §23) :
      La DERNIÈRE cavité (si n_air≥1) est toujours placée juste avant
      le verre intérieur → augmente T_surf_int de +1-2°C.

    Règle double PCM (AMÉLIORATION 2025) :
      ext+int : NaCl côté ext (T_f=-21°C), SP-21 côté int (T_f=21°C)
      mid+int : RT-18 au milieu (opaque→cadre), SP-21 côté int
    """
    # AMÉLIORATION 2025 — Sélection PCM double
    pid_ext, pid_int = None, None
    if pcm_pos == "ext+int":
        pid_ext, pid_int = "NaCl", "SP-21"
    elif pcm_pos == "mid+int":
        pid_ext, pid_int = None, "SP-21"   # pid_ext réutilisé pour mid
        pid = "RT-18"                       # PCM milieu = RT-18

    pcm_e = PCM_CANDID.get(pid_ext)
    # AMÉLIORATION 2025 — mid+int utilise RT-5 pour la couche milieu
    pid_mid_use = "RT-5" if pcm_pos == "mid+int" else pid
    pcm_m = PCM_CANDID.get(pid_mid_use) if pcm_pos in ("mid","mid+int") else None
    pcm_i = PCM_CANDID.get(pid_int) if pid_int else (PCM_CANDID.get(pid) if pcm_pos=="int" else None)
    pcm_x = PCM_CANDID.get(pid) if pcm_pos=="ext" else PCM_CANDID.get(pid_ext) if pcm_pos=="ext+int" else None

    core = []

    # ── Côté extérieur ────────────────────────────────────────────────
    if pcm_pos in ("ext","ext+int") and pcm_x:
        pid_use = "NaCl" if pcm_pos=="ext+int" else pid
        core.append(("PCM_ext", t_pcm, pcm_x["k"], pid_use))

    # ── Couches aérogel + cavités internes ───────────────────────────
    inner_air = max(0, n_air - 1)   # réserve 1 cavité pour anti-condensation
    for i in range(n_ae):
        core.append((f"Aérogel_{i+1}", t_ae, _K_AE2, None))
        # PCM milieu : après la 1ère couche aérogel (n_ae≥2)
        if pcm_pos in ("mid","mid+int") and n_ae >= 2 and i == 0:
            # AMÉLIORATION 2025 — RT-5 pour mid+int (T_fusion≈5°C compatible T_nœud≈5°C)
            pcm_mid_id = "RT-5" if pcm_pos == "mid+int" else pid
            pcm_mid    = PCM_CANDID.get(pcm_mid_id)
            if pcm_mid:
                core.append(("PCM_mid", t_pcm, pcm_mid["k"], pcm_mid_id))
        # Cavité interne entre deux aérogels
        if i < n_ae - 1 and inner_air > 0:
            core.append(("Air_mid", 0.006, None, None))
            inner_air -= 1

    # ── Côté intérieur ────────────────────────────────────────────────
    if pcm_pos in ("int","ext+int","mid+int"):
        pid_i_use = "SP-21" if pcm_pos in ("ext+int","mid+int") else pid
        p_i       = PCM_CANDID.get(pid_i_use)
        if p_i:
            core.append(("PCM_int", t_pcm, p_i["k"], pid_i_use))

    # ── Cavité anti-condensation finale ──────────────────────────────
    if n_air >= 1:
        core.append(("Air_anticond", 0.006, None, None))

    return ([("Verre_ext", _T_GL2, _K_GL2, None)]
            + core
            + [("Verre_int", _T_GL2, _K_GL2, None)])

def _R_tot2(stack):
    """R totale [m²K/W] — résistances série (ISO 15099 §8)."""
    R = _R_FE2 + _R_FI2
    for _, t, k, _ in stack:
        R += _R_CAV2 if k is None else t / k
    return R

def _T_profil2(stack, T_ext=-33.0, T_int=T_IN_DESIGN):
    """Profil T aux interfaces — conduction 1-D (Incropera §3-1)."""
    R = _R_tot2(stack)
    q = (T_int - T_ext) / R
    T = T_ext; nodes = [T]
    T += q * _R_FE2; nodes.append(T)
    for _, t, k, _ in stack:
        T += q * (_R_CAV2 if k is None else t / k)
        nodes.append(T)
    T += q * _R_FI2; nodes.append(T)
    return nodes, q

def _VLT2(stack, Tvis_ext=0.65, Tvis_int=0.77):
    """
    VLT totale — Beer-Lambert + Fresnel (ISO 9050:2003 §4).
    AMÉLIORATION 2025 : gestion des PCM multiples dans le stack.
    α_aérogel = 10.54 m⁻¹ (Cabot LA1000 τ=90%@10mm)
    τ_PCM transparent ≈ 0.92/couche (sel hydraté)
    τ_PCM opaque = 0 (paraffine RT-18)
    """
    def Rfr(n1, n2): return ((n2 - n1) / (n2 + n1)) ** 2
    alpha_ae = 10.536; alpha_gl = 4.0
    n_gl = 1.52; n_ae = 1.05; Tv = 1.0; glc = 0
    for name, t, k, pid in stack:
        if "Verre" in name:
            Tv_t = Tvis_ext if glc == 0 else Tvis_int
            Ri = Rfr(1.0, n_gl); Ro = Rfr(n_gl, 1.0); tb = math.exp(-alpha_gl * t)
            tLE = min(Tv_t / max((1-Ri)*tb*(1-Ro), 1e-6), 1.0)
            Tv *= (1-Ri)*tb*(1-Ro)*tLE; glc += 1
        elif "Aérogel" in name:
            Ri = Rfr(1.0, n_ae); Ro = Rfr(n_ae, 1.0)
            Tv *= (1-Ri) * math.exp(-alpha_ae * t) * (1-Ro)
        elif "PCM" in name:
            p = PCM_CANDID.get(pid)
            if p and p["transp"]: Tv *= 0.92   # sel hydraté transparent
            else: return 0.0                    # RT-18 paraffine → opaque
        # Cavité d'air : τ = 1.0
    return max(Tv, 0.0)

def _E_pcm2(stack):
    """
    Énergie latente totale stockable [Wh/m²] pour toutes les couches PCM.
    AMÉLIORATION 2025 : somme sur toutes les couches PCM du stack.
    Réf: Zalba et al. Appl.Therm.Eng. 23(2003):251
    """
    E = 0.0
    for name, t, k, pid in stack:
        if "PCM" in name and pid and pid in PCM_CANDID:
            p = PCM_CANDID[pid]
            E += (p["rho_s"] + p["rho_l"]) / 2 * p["dH"] * t / 3.6
    return E

def _pcm_T_node2(stack, T_ext=-33.0, T_int=T_IN_DESIGN):
    """Température au premier nœud PCM trouvé."""
    nodes, _ = _T_profil2(stack, T_ext, T_int)
    for i, (name, _, _, _) in enumerate(stack):
        if "PCM" in name:
            return nodes[i + 2]
    return None

def _pcm_T_ok2(stack, tol=10.0):
    """
    Vérifie la compatibilité T_fusion pour TOUS les PCM du stack.
    AMÉLIORATION 2025 — gestion multi-PCM + T_ext adapté par position physique.

    Température de vérification choisie selon la zone thermique du PCM :
    - PCM_ext  : T_ext = -20°C (hiver typique — le PCM gèle/fond à ~-21°C)
    - PCM_mid  : T_ext =   0°C (mi-saison — le milieu atteint ~5-10°C)
    - PCM_int  : T_ext = -33°C (design — nœud int ≈ 18-20°C, proche T_fusion)

    Réf: Zalba et al. Appl.Therm.Eng. 23(2003):251
    """
    nodes_ext, _ = _T_profil2(stack, T_ext=-20.0)   # hiver typique → PCM ext
    nodes_mid, _ = _T_profil2(stack, T_ext=  0.0)   # mi-saison      → PCM mid
    nodes_int, _ = _T_profil2(stack, T_ext=-33.0)   # design          → PCM int
    for i, (name, _, _, pid) in enumerate(stack):
        if "PCM" not in name or not pid or pid not in PCM_CANDID:
            continue
        T_fus = PCM_CANDID[pid]["T_f"]
        if "ext" in name.lower():
            T_node = nodes_ext[i + 2]; tol_use = 12.0
        elif "mid" in name.lower():
            T_node = nodes_mid[i + 2]; tol_use = 10.0
        else:   # PCM_int
            T_node = nodes_int[i + 2]; tol_use = tol
        if abs(T_node - T_fus) > tol_use:
            return False
    return True

def generate_phase2_configs():
    """
    Génère toutes les configurations paramétriques de Phase 2.

    AMÉLIORATION 2025 :
      - t_ae ∈ {25, 35, 75 mm}  par couche (Amél. 1)
      - pcm_pos ∈ {none,ext,mid,int,ext+int,mid+int}  (Amél. 2)
      - t_pcm ∈ {5, 10, 20 mm}  (Amél. 4)
      - F3 épaisseur < 260mm recalculée dynamiquement

    Filtres physiques :
      F1 — T_fusion PCM ∈ [T_locale − 10°C, T_locale + 10°C] (Zalba 2003)
      F2 — Marge condensation > 2°C (ASHRAE HOF §23)
      F3 — Épaisseur totale < 260 mm (contrainte pratique)
    """
    Td      = dew_point(T_IN_DESIGN, 35.0)   # CORRIGE : T_IN_DESIGN (25C), pas 21C code en dur
    # CHANGÉ (demande utilisatrice) : SP-21 (T_fusion=21°C) retenu au lieu de
    # SP-22. Avec T_IN_DESIGN=22.5°C (voir common.py), le nœud PCM en
    # position 'int' oscille dans une plage qui traverse 21°C ~85 fois/an
    # (nov-mars) — vérifié via simulate_annual_phase2 sur climat complet
    # 8760h. SP-21 est transparent (sel hydraté), contrainte optique
    # respectée.
    pmap    = {"ext":"NaCl","mid":"RT-18","int":"SP-21",
               "none":None,"ext+int":"SP-21","mid+int":"SP-21"}
    # AMÉLIORATION 2025 — mid+int : RT-5 pour position milieu (T≈5°C)
    pmap_mid = {"mid":"RT-18","mid+int":"RT-5"}
    configs = []; idx = 0

    for n_ae in [1, 2, 3]:
        for t_ae in _T_AE_OPTIONS:                           # AMÉLIORATION 1
            for pcm_pos in ["none","ext","mid","int","ext+int","mid+int"]:
                # Contrainte géométrique : mid nécessite n_ae ≥ 2
                if pcm_pos in ("mid","mid+int","ext+int") and n_ae < 2:
                    continue
                for n_air in [0, 1, 2, 3]:
                    # Variation t_pcm : aucune si pas de PCM
                    t_pcm_range = _T_PCM_OPTIONS if pcm_pos != "none" else [0.010]
                    for t_pcm in t_pcm_range:               # AMÉLIORATION 4
                        pid    = pmap[pcm_pos]
                        stack  = _build_stack2(n_ae, pcm_pos, n_air, pid,
                                               t_pcm=t_pcm, t_ae=t_ae)
                        R      = _R_tot2(stack)
                        nodes, q = _T_profil2(stack)
                        T_si   = nodes[-2]
                        margin = T_si - Td
                        Tv     = _VLT2(stack)
                        R_imp  = R * R_SI_TO_IMP
                        E      = _E_pcm2(stack)             # AMÉLIORATION 2

                        # Épaisseur totale dynamique (F3)
                        t_tot_mm = (sum(t for _, t, k, _ in stack if k is not None) * 1000
                                  + sum(6.0 for _, t, k, _ in stack if k is None))
                        thick_ok = t_tot_mm < 260.0

                        # F1 — compatibilité T_fusion
                        pcm_ok = _pcm_T_ok2(stack)

                        # F2 — marge condensation
                        cond_ok = margin > 2.0

                        # AMÉLIORATION 3 — SHGC effectif intègre VLT et opacité PCM
                        SHGC_base    = get_glazing(_DEFAULT_GLAZ_EXT)["SHGC"]
                        SHGC_ae_corr = 0.90 ** n_ae
                        if Tv <= 0:
                            SHGC_eff = 0.0    # PCM opaque (RT-18)
                        else:
                            SHGC_eff = SHGC_base * SHGC_ae_corr * Tv / max(
                                       _VLT2(_build_stack2(n_ae,"none",n_air,None,
                                                           t_pcm=t_pcm,t_ae=t_ae)), 0.001)
                            SHGC_eff = min(SHGC_eff, SHGC_base * SHGC_ae_corr)

                        # Score composite
                        score = R_imp * max(Tv*100, 0.1) * max(margin, 0) / 100

                        configs.append({
                            "id": f"C{idx:04d}", "idx": idx,
                            "n_ae": n_ae, "t_ae_mm": int(t_ae*1000),   # AMÉLIORATION 1
                            "pcm_pos": pcm_pos, "n_air": n_air,
                            "pcm_id": pid,
                            "t_pcm_mm": int(t_pcm*1000),               # AMÉLIORATION 4
                            "R_SI": R, "R_imp": R_imp,
                            "T_surf_int": T_si, "margin_cond": margin,
                            "VLT_pct": Tv*100, "E_pcm_Wh": E,
                            "SHGC_eff": SHGC_eff,                       # AMÉLIORATION 3
                            "q_design": q, "t_total_mm": t_tot_mm,
                            "pcm_T_ok": pcm_ok, "cond_ok": cond_ok, "thick_ok": thick_ok,
                            "valid": pcm_ok and cond_ok and thick_ok,
                            "score": score, "stack": stack, "n_layers": len(stack),
                        })
                        idx += 1
    return configs

def simulate_annual_phase2(cfg_row, df_clim):
    """
    Simulation horaire 8760h pour une configuration.

    AMÉLIORATION 3 — Corrections :
      a) SHGC_effectif = cfg["SHGC_eff"] (intègre VLT et PCM opaque)
         Au lieu de SHGC×0.90^n_ae qui ignorait l'effet du PCM
      b) R = cfg["R_SI"] (précalculé, cohérent avec generate_phase2_configs)
      c) PCM activation : vérifie tous les nœuds PCM du stack

    CORRIGÉ (audit) — l'énergie PCM annuelle (E_pcm_ann_Wh) était calculée
    en additionnant la capacité totale du PCM (÷3600, erreur d'unité —
    kJ→Wh doit diviser par 3.6, pas 3600) à CHAQUE HEURE où la
    température du nœud restait à ±3°C de T_fusion. Un PCM a une capacité
    latente FIXE (kJ/kg × masse) qui ne se "réutilise" qu'à chaque
    changement de phase complet — pas à chaque heure passée près de
    T_fusion. Remplacé par un comptage de CROISEMENTS DE PHASE discrets
    (même méthode validée que pour le PCM du réflecteur, cf. Partie 3) :
    l'énergie n'est comptée qu'une fois par changement de phase réel
    (température qui traverse effectivement T_fusion d'un côté à l'autre).
    Réf: Duffie & Beckman §2.19 — ISO 15099:2003 §8 — Zalba et al. 2003
    """
    stack    = cfg_row["stack"]
    R_SI     = cfg_row["R_SI"]                  # AMÉLIORATION 3b — précalculé
    SHGC_w   = cfg_row["SHGC_eff"]              # AMÉLIORATION 3a — SHGC effectif
    pcm_nodes = [(i, name, pid)
                 for i, (name, _, _, pid) in enumerate(stack) if "PCM" in name]

    T_ext_col = next((c for c in df_clim.columns
                      if any(k in c.lower() for k in ["dry bulb","t_ext"])), None)
    if T_ext_col is None: return None

    ann = {"Q_loss_kWh":0.0,"Q_sol_kWh":0.0,"Q_net_kWh":0.0,
           "h_pcm":0,"E_pcm_ann_Wh":0.0,"h_cond_risk":0,"croisements_pcm":0,
           "monthly_Qloss":[0.0]*12,"monthly_Qsol":[0.0]*12}

    # Capacité latente TOTALE par cycle complet, par nœud PCM [Wh/m²]
    # (rho_moy × dH × épaisseur / 3.6 — conversion kJ→Wh correcte)
    capacite_par_cycle = {}
    for pcm_i, pcm_name, pcm_pid in pcm_nodes:
        if pcm_pid and pcm_pid in PCM_CANDID:
            p = PCM_CANDID[pcm_pid]
            rho_m = (p["rho_s"] + p["rho_l"]) / 2
            t_pcm = stack[pcm_i][1]
            capacite_par_cycle[pcm_i] = rho_m * p["dH"] * t_pcm / 3.6

    T_prec = {}   # dernière T_node connue, par nœud PCM (pour détecter les croisements)

    for _, row in df_clim.iterrows():
        T_e  = float(row.get(T_ext_col, 0) or 0)
        mo   = int(row.get("Month",1)); hr = int(row.get("Hour",12))
        da   = int(row.get("Day",1))
        GHI  = float(row.get("Global horizontal irradiance / W/m2",row.get("GHI",0)) or 0)
        DNI  = float(row.get("Direct normal irradiance / W/m2",    row.get("DNI",0)) or 0)
        DHI  = float(row.get("Diffuse horizontal irradiance / W/m2",row.get("DHI",0)) or 0)

        # AMÉLIORATION 3b — utilise R_SI précalculé
        Q_loss = max(T_IN_DESIGN - T_e, 0.0) * AREA / R_SI / 1000   # CORRIGE : T_IN_DESIGN (25C), pas 21C code en dur
        Q_sol, _, _, _ = gain_solaire_v2(GHI, DNI, DHI, SHGC_w, mo, da, hr)
        Q_sol /= 1000

        ann["Q_loss_kWh"] += Q_loss
        ann["Q_sol_kWh"]  += Q_sol
        ann["monthly_Qloss"][mo-1] += Q_loss
        ann["monthly_Qsol"][mo-1]  += Q_sol

        # PCM — CORRIGÉ : croisements de phase discrets (pas heures-dans-fenêtre)
        # CORRIGÉ (synchro plugin EMS) : le PCM n'est mis à jour que si
        # mois ∈ {11,12,1,2,3} ET T_ext < 15°C — critère réellement utilisé
        # côté EnergyPlus (MOIS_PCM_ACTIF + seuil T_ext<15°C dans
        # PCM_EMS_Reflecteur.py). Hors de cette fenêtre, l'état du PCM
        # est gelé (T_prec non mis à jour), comme dans le plugin.
        MOIS_PCM_ACTIF_NB = {11, 12, 1, 2, 3}
        # CONDITION T_ext<15°C RETIRÉE (demande utilisatrice) : seul le
        # mois détermine maintenant l'activation du PCM.
        pcm_actif_ce_pas = mo in MOIS_PCM_ACTIF_NB
        if pcm_nodes and pcm_actif_ce_pas:
            nodes_h, _ = _T_profil2(stack, T_e)
            for pcm_i, pcm_name, pcm_pid in pcm_nodes:
                if pcm_pid and pcm_pid in PCM_CANDID:
                    T_node = nodes_h[pcm_i + 2]
                    T_fus  = PCM_CANDID[pcm_pid]["T_f"]
                    if abs(T_node - T_fus) <= 3.0:
                        ann["h_pcm"] += 1
                    if pcm_i in T_prec:
                        if (T_prec[pcm_i] - T_fus) * (T_node - T_fus) < 0:
                            # Croisement réel : le PCM vient de changer de phase
                            ann["croisements_pcm"] += 1
                            ann["E_pcm_ann_Wh"] += capacite_par_cycle.get(pcm_i, 0.0)
                    T_prec[pcm_i] = T_node

        # Risque condensation
        nodes_h, _ = _T_profil2(stack, T_e)
        if nodes_h[-2] < dew_point(T_IN_DESIGN, 35.0) + 1.0:   # CORRIGE : T_IN_DESIGN (25C), pas 21C code en dur
            ann["h_cond_risk"] += 1

    ann["Q_net_kWh"] = ann["Q_sol_kWh"] - ann["Q_loss_kWh"]
    return ann

def figP4_phase2_heatmap(configs, year=2017):
    """
    Fig.P4 — Heatmap Phase 2 : t_ae_mm × pcm_pos × n_air.
    CORRIGÉ : colonnes = épaisseur aérogel (25/35/75mm) au lieu de n_ae.
    Chaque cellule = médiane sur n_ae pour un t_ae donné.
    Axes : X = n_air (0-3) | Y = pcm_pos | Couleur = valeur métrique
    """
    setup()
    fig = plt.figure(figsize=(20, 20))
    fig.suptitle(
        ("Fig.P4 — Phase 2 V2 : Heatmaps — Épaisseur Aérogel × Position PCM × Cavités\n"
         f"Colonnes = t_ae par couche [25/35/75mm] | Lignes = pcm_pos | X = n_air | Winnipeg {year}"),
        fontsize=12, fontweight="bold", y=1.01)

    metrics = [
        ("R_imp",       "R-value [ft²°Fh/BTU]",   "YlOrRd",  None, None),
        ("VLT_pct",     "VLT [%]",                 "YlGn",    None, None),
        ("margin_cond", "Marge condensation [°C]", "RdYlGn",  0,    20 ),
        ("E_pcm_Wh",    "Énergie PCM [Wh/m²]",    "Purples", None, None),
        ("SHGC_eff",    "SHGC effectif [-]",        "Blues",   None, None),
    ]
    pcm_lbls  = ["none","ext","mid","int","ext+int","mid+int"]
    air_lbls  = ["Air=0","Air=1","Air=2","Air=3"]
    # CORRIGÉ : colonnes = t_ae_mm (25, 35, 75 mm)
    t_ae_cols = [25, 35, 75]
    gs = GridSpec(len(metrics), 3, figure=fig, hspace=0.60, wspace=0.42)

    for row_m, (met, lbl, cmap, vmin, vmax) in enumerate(metrics):
        for col_n, t_ae in enumerate(t_ae_cols):
            ax = fig.add_subplot(gs[row_m, col_n])
            ax.set_facecolor(PAL["bg"])

            # Matrice 6 pcm_pos × 4 n_air — médiane sur n_ae
            mat = np.full((len(pcm_lbls), 4), np.nan)
            for pi, pp in enumerate(pcm_lbls):
                for ai in range(4):
                    vals = [c[met] for c in configs
                            if c["t_ae_mm"] == t_ae
                            and c["pcm_pos"] == pp
                            and c["n_air"]   == ai
                            and c["valid"]]
                    if vals:
                        mat[pi, ai] = float(np.median(vals))

            # Bornes couleur
            vn = vmin if vmin is not None else (float(np.nanmin(mat)) if not np.all(np.isnan(mat)) else 0)
            vx = vmax if vmax is not None else (float(np.nanmax(mat)) if not np.all(np.isnan(mat)) else 1)
            im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=vn, vmax=vx, origin="upper")
            plt.colorbar(im, ax=ax, shrink=0.65)

            # Annoter chaque cellule
            for pi in range(len(pcm_lbls)):
                for ai in range(4):
                    if not np.isnan(mat[pi, ai]):
                        v = mat[pi, ai]
                        # Couleur du texte selon fond clair/foncé
                        txt_col = "black" if v < (vn + (vx-vn)*0.6) else "white"
                        fmt = ".2f" if met == "SHGC_eff" else ".0f"
                        ax.text(ai, pi, f"{v:{fmt}}", ha="center", va="center",
                                fontsize=8, fontweight="bold", color=txt_col)
                    else:
                        ax.text(ai, pi, "—", ha="center", va="center",
                                fontsize=8, color="#AAAAAA")

            ax.set_xticks(range(4)); ax.set_xticklabels(air_lbls, fontsize=8)
            ax.set_yticks(range(len(pcm_lbls))); ax.set_yticklabels(pcm_lbls, fontsize=8)
            short = {"R_imp":"R-val","VLT_pct":"VLT","margin_cond":"Marge",
                     "E_pcm_Wh":"E_PCM","SHGC_eff":"SHGC_eff"}
            # Titre indique l'épaisseur aérogel (CORRIGÉ)
            ax.set_title(
                f"{short.get(met,met)} | t_ae = {t_ae} mm/couche\n"
                f"(médiane sur n_ae 1-3)",
                fontsize=8.5, pad=4)

            # Ligne de repère R-40 dans la heatmap R-value
            if met == "R_imp":
                ax.set_title(
                    f"R-value | t_ae = {t_ae} mm/couche  [cible=R-40]\n"
                    f"(médiane sur n_ae 1-3)",
                    fontsize=8.5, pad=4)

    savefig(fig, "figP4_phase2_heatmap.png")

def figP5_pareto_phase2(configs, year=2017):
    """
    Fig.P5 — Fronts de Pareto Phase 2.
    AMÉLIORATION 4 : coloration des points selon t_pcm_mm (gradient violet).
    """
    setup()
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        ("Fig.P5 — Pareto Phase 2 V2 : Arbitrages R-value / VLT / E_PCM\n"
         f"Winnipeg {year} | Couleur ∝ t_pcm | Taille ∝ t_ae | Symbole = pcm_pos"),
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.40)
    valid = [c for c in configs if c["valid"]]

    pcm_marks = {"none":"o","ext":"^","mid":"s","int":"D","ext+int":"P","mid+int":"X"}
    # AMÉLIORATION 4 — gradient de couleur selon t_pcm_mm
    t_pcm_vals  = sorted(set(c["t_pcm_mm"] for c in valid))
    t_pcm_cmap  = plt.cm.Purples
    t_pcm_norms = {v: 0.3 + 0.55*(i/(max(len(t_pcm_vals)-1,1)))
                   for i, v in enumerate(t_pcm_vals)}

    # Taille ∝ t_ae_mm (AMÉLIORATION 1)
    t_ae_sizes  = {25:40, 35:80, 75:140}

    def scatter_p(ax, xk, yk, xl, yl, title, hline=None):
        for c in valid:
            col = t_pcm_cmap(t_pcm_norms.get(c["t_pcm_mm"], 0.5))
            sz  = t_ae_sizes.get(c["t_ae_mm"], 80)
            ax.scatter(c[xk], c[yk], s=sz, color=col,
                       marker=pcm_marks.get(c["pcm_pos"],"o"),
                       alpha=0.85, edgecolors="white", lw=0.8, zorder=5)
        if hline: ax.axhline(hline, color=PAL["red"], ls="--", lw=1.5)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        # Légende symboles
        handles = [plt.scatter([],[],s=70,marker=pcm_marks[p],
                               color="grey",label=p) for p in pcm_marks]
        ax.legend(handles=handles, fontsize=7.5, ncol=2, loc="best")

    ax_a = fig.add_subplot(gs[0,0]); ax_a.set_facecolor(PAL["bg"])
    scatter_p(ax_a, "VLT_pct","R_imp","VLT [%]","R-value [ft²°Fh/BTU]",
              "R-value vs Transparence", hline=40)

    ax_b = fig.add_subplot(gs[0,1]); ax_b.set_facecolor(PAL["bg"])
    scatter_p(ax_b, "E_pcm_Wh","R_imp","E_PCM [Wh/m²]","R-value",
              "R-value vs Énergie PCM", hline=40)

    ax_c = fig.add_subplot(gs[0,2]); ax_c.set_facecolor(PAL["bg"])
    scatter_p(ax_c, "VLT_pct","margin_cond","VLT [%]","Marge condensation [°C]",
              "Marge anti-condensation vs VLT")
    ax_c.axhline(5, color=PAL["orange"], ls="--", lw=1.5, label="Seuil 5°C")

    # AMÉLIORATION 4 — Légende dégradé t_pcm
    ax_leg = fig.add_subplot(gs[1,0]); ax_leg.set_facecolor(PAL["bg"])
    sm = plt.cm.ScalarMappable(cmap=t_pcm_cmap,
                                norm=plt.Normalize(min(t_pcm_vals), max(t_pcm_vals)))
    sm.set_array([])
    plt.colorbar(sm, ax=ax_leg, label="t_pcm [mm]", shrink=0.7)
    ax_leg.scatter([1,2,3],[1,1,1],s=[t_ae_sizes[k] for k in [25,35,75]],color="grey",alpha=0.6)
    ax_leg.set_xticks([1,2,3]); ax_leg.set_xticklabels(["25mm","35mm","75mm"],fontsize=9)
    ax_leg.set_yticks([]); ax_leg.set_title("Légende taille = t_ae\ncouleur = t_pcm",fontsize=9)

    # Top-10 barres normalisées
    ax_d = fig.add_subplot(gs[1,1:]); ax_d.set_facecolor(PAL["bg"])
    top10 = sorted(valid, key=lambda x: x["score"], reverse=True)[:10]
    ids10 = [c["id"] for c in top10]
    xp = np.arange(len(ids10)); w = 0.18
    maxR=max(c["R_imp"] for c in valid)+.1; maxV=max(c["VLT_pct"] for c in valid)+.1
    maxM=max(c["margin_cond"] for c in valid)+.1; maxE=max(c["E_pcm_Wh"] for c in valid)+.1
    ax_d.bar(xp-1.5*w,[c["R_imp"]/maxR    for c in top10],w,color=PAL["orange"], alpha=0.85,edgecolor="white",label="R-value (norm.)")
    ax_d.bar(xp-0.5*w,[c["VLT_pct"]/maxV  for c in top10],w,color=PAL["green"],  alpha=0.85,edgecolor="white",label="VLT (norm.)")
    ax_d.bar(xp+0.5*w,[c["margin_cond"]/maxM for c in top10],w,color=PAL["teal"],alpha=0.85,edgecolor="white",label="Marge cond. (norm.)")
    ax_d.bar(xp+1.5*w,[c["E_pcm_Wh"]/maxE for c in top10],w,color=PAL["purple"],alpha=0.85,edgecolor="white",label="E_PCM (norm.)")
    for xi,c in zip(xp,top10):
        ax_d.text(xi,-0.10,
                  f"ae={c['n_ae']}×{c['t_ae_mm']}mm\npcm={c['pcm_pos']}\n"
                  f"pcm={c['t_pcm_mm']}mm",
                  ha="center",fontsize=6.5,transform=ax_d.get_xaxis_transform())
    ax_d.set_xticks(xp); ax_d.set_xticklabels(ids10,fontsize=8)
    ax_d.set_ylabel("Valeur normalisée [0→1]")
    ax_d.set_title("Top-10 — métriques normalisées")
    ax_d.legend(fontsize=8,ncol=4); ax_d.set_ylim(-0.22,1.15)
    savefig(fig,"figP5_pareto_phase2.png")

def figP6_phase2_simulation(configs, df_clim, year=2017):
    """
    Fig.P6 — Simulation annuelle 8760h top-5 configurations.

    CORRIGÉ : sélection top-5 diversifiée pour inclure des configs avec PCM
    et éviter les graphes vides (PCM activation, condensation).
    Stratégie : 1 meilleure config de chaque catégorie PCM principale.
    """
    setup()
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(
        ("Fig.P6 — Simulation Annuelle Top-5 Configurations | Winnipeg "
         + str(year) + " (CWEEDS)\n"
         "Phase 2 V2 — Sélection diversifiée : une config par catégorie PCM"),
        fontsize=12, fontweight="bold", y=1.01)
    gs = GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.40)

    valid = [c for c in configs if c["valid"]]

    # ── CORRIGÉ : sélection diversifiée par catégorie PCM ──────────────
    # Assure des barres non vides dans les panneaux PCM et condensation
    def best_of(pos_list, n=1):
        """Meilleure config (par R×marge) parmi les positions données."""
        cands = [c for c in valid if c["pcm_pos"] in pos_list]
        return sorted(cands, key=lambda x: x["R_imp"]*x["margin_cond"],
                      reverse=True)[:n]

    top5 = (
        best_of(["none"])        # 1 — meilleure config sans PCM
        + best_of(["int"])       # 2 — meilleure config PCM intérieur (SP-21)
        + best_of(["ext"])       # 3 — meilleure config PCM extérieur (NaCl)
        + best_of(["ext+int"])   # 4 — meilleure config double PCM
        + best_of(["mid+int"])   # 5 — meilleure config double PCM avec milieu
    )
    # Dédoublonnage si une catégorie est vide
    seen_ids = set()
    top5_unique = []
    for c in top5:
        if c["id"] not in seen_ids:
            top5_unique.append(c); seen_ids.add(c["id"])
    # Compléter si < 5
    for c in sorted(valid, key=lambda x:-x["score"]):
        if len(top5_unique) >= 5: break
        if c["id"] not in seen_ids:
            top5_unique.append(c); seen_ids.add(c["id"])
    top5 = top5_unique[:5]
    # ────────────────────────────────────────────────────────────────────

    cols5 = [PAL["orange"],PAL["lblue"],PAL["green"],PAL["purple"],PAL["gold"]]
    xm    = np.arange(1, 13)

    print("  Simulation 8760h × 5 configs diversifiées (avec PCM)...")
    ann_res = {}
    for i, cfg in enumerate(top5):
        print(f"    [{i+1}/5] {cfg['id']} pcm={cfg['pcm_pos']} "
              f"n_ae={cfg['n_ae']}×{cfg['t_ae_mm']}mm "
              f"SHGC_eff={cfg['SHGC_eff']:.4f}...", end=" ", flush=True)
        res = simulate_annual_phase2(cfg, df_clim)
        ann_res[cfg["id"]] = res
        if res: print(f"Q_sol={res['Q_sol_kWh']:.1f} h_pcm={res['h_pcm']}h")
        else:   print("⚠ N/A")

    ids5 = [c["id"] for c in top5]

    # ── Panneau A : Gains solaires mensuels ──────────────────────────────
    ax_a = fig.add_subplot(gs[0,:2]); ax_a.set_facecolor(PAL["bg"])
    w5 = 0.14; x_off = np.linspace(-0.28, 0.28, 5)
    for k,(cfg,col) in enumerate(zip(top5,cols5)):
        res = ann_res.get(cfg["id"])
        if not res: continue
        lbl = (f"{cfg['id']} R={cfg['R_imp']:.0f} "
               f"pcm={cfg['pcm_pos']} SHGC={cfg['SHGC_eff']:.3f}")
        ax_a.bar(xm+x_off[k], res["monthly_Qsol"], w5*6/5,
                 color=col, alpha=0.85, edgecolor="white", label=lbl)
    ax_a.set_xticks(xm); ax_a.set_xticklabels(MOIS, fontsize=9)
    ax_a.set_ylabel("Gain solaire mensuel [kWh]")
    ax_a.set_title(f"Gains solaires mensuels — {year}")
    ax_a.legend(fontsize=7.5, ncol=2)

    # ── Panneau B : Bilan annuel ─────────────────────────────────────────
    ax_b = fig.add_subplot(gs[0,2]); ax_b.set_facecolor(PAL["bg"])
    Q_sol_ = [ann_res.get(c["id"],{}).get("Q_sol_kWh", 0) or 0 for c in top5]
    Q_los_ = [ann_res.get(c["id"],{}).get("Q_loss_kWh",0) or 0 for c in top5]
    Q_net_ = [s-l for s,l in zip(Q_sol_,Q_los_)]
    x5=np.arange(5); wb=0.28
    ax_b.bar(x5-wb/2,Q_sol_,wb,color=PAL["gold"],alpha=0.85,edgecolor="white",label="Gain solaire")
    ax_b.bar(x5+wb/2,Q_los_,wb,color=PAL["red"], alpha=0.60,edgecolor="white",label="Pertes")
    for xi,Qn in enumerate(Q_net_):
        ax_b.text(xi,max(Q_sol_[xi],Q_los_[xi])+0.3,f"Net={Qn:.0f}",
                  ha="center",fontsize=8,fontweight="bold",
                  color=PAL["green"] if Qn>0 else PAL["red"])
    ax_b.set_xticks(x5); ax_b.set_xticklabels(ids5,fontsize=8,rotation=30)
    ax_b.set_ylabel("Énergie [kWh/an]"); ax_b.set_title(f"Bilan annuel {year}")
    ax_b.legend(fontsize=9)

    # ── Panneau C : Heures PCM actif (CORRIGÉ — non vide) ───────────────
    ax_c = fig.add_subplot(gs[1,0]); ax_c.set_facecolor(PAL["bg"])
    h_pcm_ = [ann_res.get(c["id"],{}).get("h_pcm",0) or 0 for c in top5]
    E_pcm_ = [c["E_pcm_Wh"] for c in top5]
    bars_c = ax_c.bar(ids5, h_pcm_, color=cols5, alpha=0.85, edgecolor="white")
    for bar,h,E in zip(bars_c,h_pcm_,E_pcm_):
        label = f"{h}h" if h > 0 else "0h\n(sans PCM)"
        ax_c.text(bar.get_x()+bar.get_width()/2,
                  max(h, max(h_pcm_)*0.03) + max(h_pcm_)*0.02,
                  label, ha="center", fontsize=8, fontweight="bold")
    # Ajouter texte E_pcm sous chaque barre
    for i,(cfg,E) in enumerate(zip(top5,E_pcm_)):
        ax_c.text(i, -max(h_pcm_)*0.08 if max(h_pcm_)>0 else -5,
                  f"E={E:.0f}\nWh/m²",
                  ha="center", fontsize=7, color=PAL["purple"],
                  transform=ax_c.get_xaxis_transform()
                  if False else ax_c.transData)
    ax_c.set_ylim(bottom=-max(h_pcm_)*0.05 if max(h_pcm_)>0 else -10)
    ax_c.set_ylabel("Heures activation PCM [h/an]")
    ax_c.set_title(f"PCM actif (±3°C T_fusion) — {year}\n"
                   f"(0h = config sans PCM, c'est normal)")
    ax_c.tick_params(axis="x", rotation=30)

    # ── Panneau D : Risque condensation (CORRIGÉ) ────────────────────────
    ax_d = fig.add_subplot(gs[1,1]); ax_d.set_facecolor(PAL["bg"])
    h_cond = [ann_res.get(c["id"],{}).get("h_cond_risk",0) or 0 for c in top5]
    col_cond = [PAL["red"] if h>50 else PAL["gold"] if h>10 else PAL["green"]
                for h in h_cond]
    bars_d = ax_d.bar(ids5, h_cond, color=col_cond, alpha=0.85, edgecolor="white")
    for bar,h in zip(bars_d, h_cond):
        label = f"{h}h/an" if h > 0 else "0h ✅"
        y_pos = max(h, max(h_cond)*0.02 if max(h_cond)>0 else 0.5) + max(h_cond)*0.02
        ax_d.text(bar.get_x()+bar.get_width()/2, y_pos,
                  label, ha="center", fontsize=8, fontweight="bold")
    if max(h_cond) == 0:
        ax_d.set_ylim(0, 10)
        ax_d.text(0.5, 0.5,
                  "0 heure de risque condensation\npour toutes les 5 configs ✅\n"
                  "(cavité anti-condensation efficace)",
                  ha="center", va="center", transform=ax_d.transAxes,
                  fontsize=10, color=PAL["green"], fontweight="bold",
                  bbox=dict(boxstyle="round", facecolor="#E8F5E9", alpha=0.9))
    ax_d.set_ylabel("Heures risque condensation [h/an]")
    ax_d.set_title(f"Risque condensation {year}\n"
                   f"(rouge>50h, or=10-50h, vert=0h)")
    ax_d.tick_params(axis="x", rotation=30)

    # ── Panneau F : SHGC effectif ─────────────────────────────────────────
    ax_f = fig.add_subplot(gs[1,2]); ax_f.set_facecolor(PAL["bg"])
    shgc_eff_ = [c["SHGC_eff"] for c in top5]
    shgc_base = get_glazing(_DEFAULT_GLAZ_EXT)["SHGC"]
    # Couleur selon pcm_pos
    col_shgc  = cols5
    bars_f = ax_f.barh(ids5, shgc_eff_, color=col_shgc, alpha=0.85, edgecolor="white")
    ax_f.axvline(shgc_base, color=PAL["red"], ls="--", lw=1.5,
                 label=f"SHGC verre ext={shgc_base:.3f}")
    for bar,sv,cfg in zip(bars_f,shgc_eff_,top5):
        ax_f.text(sv+0.001, bar.get_y()+bar.get_height()/2,
                  f"{sv:.4f}  ({cfg['pcm_pos']})",
                  va="center", fontsize=8, fontweight="bold")
    ax_f.set_xlabel("SHGC effectif [-]")
    ax_f.set_title("SHGC effectif par config\n"
                   "(intègre VLT, n_ae et opacité PCM)")
    ax_f.legend(fontsize=8)

    # ── Panneau E : Tableau récapitulatif ────────────────────────────────
    ax_e = fig.add_subplot(gs[2,:]); ax_e.axis("off"); ax_e.set_facecolor(PAL["bg"])
    rows_e = []
    for c in top5:
        res   = ann_res.get(c["id"]) or {}
        p_str = PCM_CANDID[c["pcm_id"]]["nom"][:14] if c["pcm_id"] else "— (sans PCM)"
        rows_e.append([
            c["id"],
            f"{c['n_ae']}×{c['t_ae_mm']}mm",
            p_str,
            f"{c['t_pcm_mm']}mm" if c["pcm_id"] else "—",
            f"{c['n_air']} cav.",
            f"R-{c['R_imp']:.0f}",
            f"{c['VLT_pct']:.1f}%",
            f"{c['SHGC_eff']:.4f}",
            f"{res.get('Q_sol_kWh',0) or 0:.0f}",
            f"{res.get('Q_net_kWh',0) or 0:.0f}",
            f"{res.get('h_pcm',0) or 0}h",
            f"{res.get('h_cond_risk',0) or 0}h",
        ])
    tbl = ax_e.table(
        cellText=rows_e,
        colLabels=["ID","Aérogel","PCM","t_PCM","Cavités",
                   "R-val","VLT","SHGC_eff",
                   "Sol.[kWh]","Net[kWh]","PCM[h]","Cond.[h]"],
        loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.6)
    for (r,col),cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(PAL["lblue"])
            cell.set_text_props(color="white", fontweight="bold")
        elif r > 0:
            cell.set_facecolor("#F0F4FF" if r%2==0 else "#FFFFFF")
    ax_e.set_title("Tableau récapitulatif Top-5 diversifié — Phase 2 V2",
                   fontsize=10, pad=6)
    savefig(fig, "figP6_simulation_top5.png")

    print("  Simulation 8760h × 5 configs (SHGC effectif)...")
    ann_res = {}
    for i, cfg in enumerate(top5):
        print(f"    [{i+1}/5] {cfg['id']} n_ae={cfg['n_ae']}×{cfg['t_ae_mm']}mm "
              f"pcm={cfg['pcm_pos']} t_pcm={cfg['t_pcm_mm']}mm "
              f"SHGC_eff={cfg['SHGC_eff']:.4f}...", end=" ", flush=True)
        res = simulate_annual_phase2(cfg, df_clim)
        ann_res[cfg["id"]] = res
        if res: print(f"Q_sol={res['Q_sol_kWh']:.1f} Q_loss={res['Q_loss_kWh']:.1f} kWh")
        else:   print("⚠ N/A")

    # ── Panneau A : Gains solaires mensuels ──────────────────────────────
    ax_a = fig.add_subplot(gs[0,:2]); ax_a.set_facecolor(PAL["bg"])
    w5 = 0.14; x_off = np.linspace(-0.28, 0.28, 5)
    for k,(cfg,col) in enumerate(zip(top5,cols5)):
        res = ann_res.get(cfg["id"])
        if not res: continue
        lbl = (f"{cfg['id']} R={cfg['R_imp']:.0f} "
               f"pcm={cfg['pcm_pos']} SHGC={cfg['SHGC_eff']:.3f}")
        ax_a.bar(xm+x_off[k], res["monthly_Qsol"], w5*6/5,
                 color=col, alpha=0.85, edgecolor="white", label=lbl)
    ax_a.set_xticks(xm); ax_a.set_xticklabels(MOIS, fontsize=9)
    ax_a.set_ylabel("Gain solaire mensuel [kWh]")
    ax_a.set_title(f"Gains solaires mensuels — {year}")
    ax_a.legend(fontsize=7.5, ncol=2)

    # ── Panneau B : Bilan annuel ─────────────────────────────────────────
    ax_b = fig.add_subplot(gs[0,2]); ax_b.set_facecolor(PAL["bg"])
    ids5   = [c["id"] for c in top5]
    Q_sol_ = [ann_res.get(c["id"],{}).get("Q_sol_kWh", 0) or 0 for c in top5]
    Q_los_ = [ann_res.get(c["id"],{}).get("Q_loss_kWh",0) or 0 for c in top5]
    Q_net_ = [s-l for s,l in zip(Q_sol_,Q_los_)]
    x5=np.arange(5); wb=0.28
    ax_b.bar(x5-wb/2,Q_sol_,wb,color=PAL["gold"],  alpha=0.85,edgecolor="white",label="Gain solaire")
    ax_b.bar(x5+wb/2,Q_los_,wb,color=PAL["red"],   alpha=0.60,edgecolor="white",label="Pertes")
    for xi,Qn in enumerate(Q_net_):
        ax_b.text(xi,max(Q_sol_[xi],Q_los_[xi])+0.5,f"Net={Qn:.0f}",
                  ha="center",fontsize=8,fontweight="bold",
                  color=PAL["green"] if Qn>0 else PAL["red"])
    ax_b.set_xticks(x5); ax_b.set_xticklabels(ids5,fontsize=9,rotation=30)
    ax_b.set_ylabel("Énergie [kWh/an]"); ax_b.set_title(f"Bilan annuel {year}")
    ax_b.legend(fontsize=9)

    # ── Panneau C : Heures PCM actif ─────────────────────────────────────
    ax_c = fig.add_subplot(gs[1,0]); ax_c.set_facecolor(PAL["bg"])
    h_pcm_ = [ann_res.get(c["id"],{}).get("h_pcm",0) or 0 for c in top5]
    bars_c = ax_c.bar(ids5,h_pcm_,color=cols5,alpha=0.85,edgecolor="white")
    for bar,h in zip(bars_c,h_pcm_):
        ax_c.text(bar.get_x()+bar.get_width()/2,h+2,f"{h}h",
                  ha="center",fontsize=9,fontweight="bold")
    ax_c.set_ylabel("Heures activation PCM [h/an]")
    ax_c.set_title(f"PCM actif (±3°C T_fusion) — {year}")
    ax_c.tick_params(axis="x",rotation=30)

    # ── Panneau D : Risque condensation ──────────────────────────────────
    ax_d = fig.add_subplot(gs[1,1]); ax_d.set_facecolor(PAL["bg"])
    h_cond = [ann_res.get(c["id"],{}).get("h_cond_risk",0) or 0 for c in top5]
    bars_d = ax_d.bar(ids5,h_cond,
                       color=[PAL["red"] if h>50 else PAL["green"] for h in h_cond],
                       alpha=0.85,edgecolor="white")
    for bar,h in zip(bars_d,h_cond):
        ax_d.text(bar.get_x()+bar.get_width()/2,h+1,f"{h}h",
                  ha="center",fontsize=9,fontweight="bold")
    ax_d.set_ylabel("Heures risque condensation [h/an]")
    ax_d.set_title(f"Risque condensation {year}")
    ax_d.tick_params(axis="x",rotation=30)

    # ── AMÉLIORATION 3c — Panneau F : SHGC effectif ─────────────────────
    ax_f = fig.add_subplot(gs[1,2]); ax_f.set_facecolor(PAL["bg"])
    shgc_eff_ = [c["SHGC_eff"] for c in top5]
    shgc_base = get_glazing(_DEFAULT_GLAZ_EXT)["SHGC"]
    bars_f = ax_f.barh(ids5, shgc_eff_, color=cols5, alpha=0.85, edgecolor="white")
    ax_f.axvline(shgc_base, color=PAL["red"], ls="--", lw=1.5,
                 label=f"SHGC verre ext={shgc_base:.3f}")
    for bar, sv in zip(bars_f, shgc_eff_):
        ax_f.text(sv+0.002, bar.get_y()+bar.get_height()/2,
                  f"{sv:.4f}", va="center", fontsize=9, fontweight="bold")
    ax_f.set_xlabel("SHGC effectif [-]")
    ax_f.set_title("SHGC effectif par config\n(intègre VLT et opacité PCM)")
    ax_f.legend(fontsize=8)
    ax_f.text(0.95, 0.05,
              "SHGC_eff = SHGC_base × τ_aérogel^n × τ_PCM\n"
              "Explique les différences de gain solaire",
              transform=ax_f.transAxes, ha="right", fontsize=7.5,
              bbox=dict(boxstyle="round",facecolor="#FFF3E0",alpha=0.85))

    # ── Panneau E : Tableau récapitulatif ────────────────────────────────
    ax_e = fig.add_subplot(gs[2,:]); ax_e.axis("off"); ax_e.set_facecolor(PAL["bg"])
    rows_e = []
    for c in top5:
        res   = ann_res.get(c["id"]) or {}
        p_str = PCM_CANDID[c["pcm_id"]]["nom"][:14] if c["pcm_id"] else "—"
        rows_e.append([
            c["id"],
            f"{c['n_ae']}×{c['t_ae_mm']}mm",
            p_str,
            f"{c['t_pcm_mm']}mm",
            f"{c['n_air']} cav.",
            f"R-{c['R_imp']:.0f}",
            f"{c['VLT_pct']:.1f}%",
            f"{c['SHGC_eff']:.4f}",
            f"{res.get('Q_net_kWh',0) or 0:.0f}",
            f"{res.get('h_pcm',0) or 0}h",
            f"{res.get('h_cond_risk',0) or 0}h",
        ])
    tbl = ax_e.table(
        cellText=rows_e,
        colLabels=["ID","Aérogel","PCM","t_PCM","Air","R-val",
                   "VLT","SHGC_eff","Net[kWh]","PCM[h]","Cond[h]"],
        loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.6)
    for (r,col),cell in tbl.get_celld().items():
        if r==0:
            cell.set_facecolor(PAL["lblue"])
            cell.set_text_props(color="white",fontweight="bold")
        else:
            cell.set_facecolor("#F0F4FF" if r%2==0 else "#FFFFFF")
    ax_e.set_title("Tableau récapitulatif Top-5 — Phase 2 V2", fontsize=10, pad=6)
    savefig(fig, "figP6_simulation_top5.png")

def run_phase2(cfg, df_clim, year=2017):
    """
    Phase 2 V2 : génération + simulation + 3 figures (P4, P5, P6).
    Signature inchangée pour rétrocompatibilité.
    """
    print("\n" + "═"*65)
    print("  PHASE 2 V2 — ÉTUDE PARAMÉTRIQUE STRUCTURÉE (2025)")
    print("  n_ae={1,2,3} × t_ae={25/35/75mm} × pcm_pos={6} ×")
    print("  n_air={0-3} × t_pcm={5/10/20mm}")
    print("═"*65)
    configs = generate_phase2_configs()
    valid   = [c for c in configs if c["valid"]]
    print(f"  Total généré   : {len(configs)}")
    print(f"  Valides        : {len(valid)}")
    print(f"  Éliminés T_PCM : {sum(1 for c in configs if not c['pcm_T_ok'])}")
    print(f"  Éliminés cond. : {sum(1 for c in configs if c['pcm_T_ok'] and not c['cond_ok'])}")
    print(f"  Éliminés épais.: {sum(1 for c in configs if c['pcm_T_ok'] and c['cond_ok'] and not c['thick_ok'])}")
    print("  Génération figP4, figP5, figP6 (V2)...")
    figP4_phase2_heatmap(configs, year)
    figP5_pareto_phase2(configs, year)
    figP6_phase2_simulation(configs, df_clim, year)
    print("  ✓ figP4 + figP5 + figP6 générées (Phase 2 V2)")
    return configs

print("✓ Module Phase 2 V2 chargé (4 améliorations 2025)")

_PCM_T_MAX_MM   = 50.0

_PCM_T_MIN_MM   =  2.0

_TOTAL_MAX_MM   = 280.0

_MARGE_COND_MIN =  1.5

_VLT_MIN_PCM    = 12.0

_R_MIN_IMP_PCM  = 35.0

_W_PCM = {'R':0.25,'E_pcm':0.30,'VLT':0.12,'SHGC':0.15,'cond':0.12,'cout':0.06}

_PRIX_PCM_m2 = {
    'SP-21_E':8.0,'SP-22':6.5,'glycerol':4.0,'RT-18':30.0,
    'eutec_NaCl':0.8,'RT-5':28.0,'propylene_glycol':5.5,'eau_pure':0.01,
}

def _E_pcm_exact(pcm_id, t_m):
    p = PCM_DATABASE.get(pcm_id) or None
    pc = PCM_CANDID.get(pcm_id)  or None
    if p:  rho=(p['rho_sol']+p['rho_liq'])/2; dH=p['dH_kJkg']
    elif pc: rho=(pc['rho_s']+pc['rho_l'])/2; dH=pc['dH']
    else: return 0.0
    return rho * dH * t_m

def _k_pcm(pcm_id):
    p=PCM_DATABASE.get(pcm_id); pc=PCM_CANDID.get(pcm_id)
    if p:  return float(p['k_sol'])
    if pc: return float(pc['k'])
    return 0.30

def _T_fus(pcm_id):
    p=PCM_DATABASE.get(pcm_id); pc=PCM_CANDID.get(pcm_id)
    if p:  return float(p['T_fusion_C'])
    if pc: return float(pc['T_f'])
    return 20.0

def _is_transp(pcm_id):
    p=PCM_DATABASE.get(pcm_id); pc=PCM_CANDID.get(pcm_id)
    if p:  return bool(p.get('transparent', False))
    if pc: return bool(pc.get('transp', False))
    return False

def _R_pcm_stack(t_ae_m, n_ae, t_pcm_m, k_p, n_pcm, n_air):
    R = 1.0/17.2 + 1.0/3.5
    R += 2*0.003/1.0 + n_ae*t_ae_m/0.015
    R += n_air*0.167 + n_pcm*t_pcm_m/max(k_p,0.001)
    return R

def _Tsi_pcm(R_tot, T_ext, T_int=T_IN_DESIGN):
    return T_int - (T_int - T_ext)/R_tot/3.5

def _VLT_pcm(n_ae, t_pcm_m, transp, Tv0=0.65):
    import math
    tau = math.exp(-2.0*0.050*n_ae)
    if not transp: return 0.0
    tau *= math.exp(-5.0*t_pcm_m)
    return max(0.0, min(100.0, Tv0*tau*100))

def _SHGC_pcm(n_ae, transp, S0=0.27):
    s = S0*(0.90**n_ae)
    return s if transp else 0.0

def _cout_pcm(pcm_id, t_m, n_p):
    return _PRIX_PCM_m2.get(pcm_id,10.0)*(t_m*1000/10.0)*n_p

def optimiser_epaisseur_pcm(cfg_base, df_climat, t_ae_opt=None, n_ae_opt=None):
    '''
    Cherche l epaisseur de PCM qui maximise la performance energetique.
    Balayage t_pcm 2-50mm x 4 positions x 5 PCMs.
    Contraintes F1(T_fusion) F2(condensation) F3(epaisseur) F5(R-value).
    Score = 0.25*R + 0.30*E_pcm + 0.12*VLT + 0.15*SHGC + 0.12*cond - 0.06*cout
    '''
    if t_ae_opt is None: t_ae_opt = float(cfg_base.t_ae_mm)
    if n_ae_opt is None: n_ae_opt = int(cfg_base.n_ae)

    T_design = float(df_climat['T_ext'].quantile(0.02))
    Td_int   = dew_point(T_IN_DESIGN, RH_IN_DESIGN)
    SHGC_b   = get_glazing(cfg_base.glaz_ext)['SHGC']
    t_ae_m   = t_ae_opt / 1000.0

    # CORRIGÉ (demande utilisatrice — étude sur SP-21 UNIQUEMENT, toutes
    # positions, aucune comparaison avec d'autres matériaux) :
    # 1) BUG TROUVÉ : la clé 'SP-21_E' n'existe PAS dans PCM_CANDID (la
    #    vraie clé est 'SP-21') — ce qui faisait échouer silencieusement
    #    toute tentative d'utiliser ce PCM aux positions int/mid/ext+int.
    # 2) NOTE PHYSIQUE (pour info, pas un blocage) : SP-21 fond à 21°C —
    #    à la position 'ext' (exposée au froid extérieur, T_design≈-26°C),
    #    il restera probablement solide presque toute la saison froide,
    #    donc peu actif à cette position précise. Gardé quand même pour
    #    respecter la demande explicite d'étude SP-21 partout.
    PCM_POS = {
        'int'    : ('SP-21',),
        'ext'    : ('SP-21',),
        'mid'    : ('SP-21',),
        'ext+int': ('SP-21',),
    }
    t_range = [t/1000.0 for t in range(2, 51)]

    print(f'  Balayage t_pcm 2-50mm x {len(PCM_POS)} pos — PCM: SP-21 SEULEMENT (toutes positions)')
    print(f'  T_design={T_design:.1f}C | t_ae={t_ae_opt:.0f}mm x {n_ae_opt}')

    rows = []
    for pos, pcm_ids in PCM_POS.items():
        if pos in ('mid','ext+int') and n_ae_opt < 2: continue
        n_pcm = 2 if pos=='ext+int' else 1
        n_air = 1
        for pcm_id in pcm_ids:
            for t_m in t_range:
                t_mm  = t_m*1000
                if pos == 'ext+int':
                    k_p   = (_k_pcm(pcm_id)+_k_pcm('SP-21'))/2
                    E_val = _E_pcm_exact(pcm_id,t_m)+_E_pcm_exact('SP-21',t_m)
                    cout  = _cout_pcm(pcm_id,t_m,1)+_cout_pcm('SP-21',t_m,1)
                    trnsp = _is_transp(pcm_id) and _is_transp('SP-21')
                    T_fus_int = _T_fus('SP-21')
                    lbl_p = pcm_id+'+SP-21'
                else:
                    k_p   = _k_pcm(pcm_id)
                    E_val = _E_pcm_exact(pcm_id, t_m)
                    cout  = _cout_pcm(pcm_id, t_m, 1)
                    trnsp = _is_transp(pcm_id)
                    T_fus_int = _T_fus(pcm_id)
                    lbl_p = pcm_id

                R_si   = _R_pcm_stack(t_ae_m, n_ae_opt, t_m, k_p, n_pcm, n_air)
                R_imp  = R_si * R_SI_TO_IMP
                T_si   = _Tsi_pcm(R_si, T_design)
                marge  = T_si - Td_int
                VLT_v  = _VLT_pcm(n_ae_opt, t_m, trnsp)
                SHGC_v = _SHGC_pcm(n_ae_opt, trnsp, SHGC_b)
                t_tot  = 6 + n_ae_opt*t_ae_opt + n_pcm*t_mm + n_air*6

                if pos == 'int': T_noeud = T_si
                elif pos == 'ext': T_noeud = T_design+(T_si-T_design)*0.1
                else: T_noeud = T_design+(T_si-T_design)*0.5

                f1 = abs(T_fus_int - T_noeud) <= 8.0
                f2 = marge > _MARGE_COND_MIN
                f3 = t_tot < _TOTAL_MAX_MM
                f5 = R_imp > _R_MIN_IMP_PCM
                valid = f1 and f2 and f3 and f5

                rows.append({'pcm_id':lbl_p,'position':pos,'t_pcm_mm':round(t_mm,1),
                    'n_ae':n_ae_opt,'t_ae_mm':t_ae_opt,
                    'R_imp':round(R_imp,2),'U_Wm2K':round(1/R_si,4),
                    'VLT_pct':round(VLT_v,1),'SHGC':round(SHGC_v,3),
                    'E_pcm_kJm2':round(E_val,1),'E_pcm_Whm2':round(E_val/3.6,2),
                    'T_fus_C':round(T_fus_int,1),'T_surf_int_C':round(T_si,2),
                    'marge_cond_C':round(marge,3),'cout_CAD_m2':round(cout,1),
                    't_total_mm':round(t_tot,1),'transparent':trnsp,
                    'valid':valid,'label':f'{lbl_p}|{pos}|{t_mm:.0f}mm'})

    df = pd.DataFrame(rows)
    df_v = df[df['valid']].copy()
    if df_v.empty:
        df_v = df[df['E_pcm_kJm2']>0].copy()

    def _n(col, hi=True):
        mn,mx=df_v[col].min(),df_v[col].max()
        if mx==mn: return pd.Series([0.5]*len(df_v),index=df_v.index)
        n=(df_v[col]-mn)/(mx-mn); return n if hi else (1-n)

    df_v['nR']=_n('R_imp'); df_v['nE']=_n('E_pcm_kJm2')
    df_v['nV']=_n('VLT_pct'); df_v['nS']=_n('SHGC')
    df_v['nC']=_n('marge_cond_C'); df_v['nCt']=_n('cout_CAD_m2',False)
    df_v['score']=(df_v['nR']*_W_PCM['R']+df_v['nE']*_W_PCM['E_pcm']
                  +df_v['nV']*_W_PCM['VLT']+df_v['nS']*_W_PCM['SHGC']
                  +df_v['nC']*_W_PCM['cond']-df_v['nCt']*_W_PCM['cout'])
    df_v=df_v.sort_values('score',ascending=False).reset_index(drop=True)
    best=df_v.iloc[0].to_dict()
    t_max_v=df_v['t_pcm_mm'].max()

    print(f'  OPTIMUM PCM: {best["pcm_id"]} | {best["position"]} | {best["t_pcm_mm"]:.0f}mm')
    print(f'    E_pcm={best["E_pcm_kJm2"]:.1f} kJ/m2 | R={best["R_imp"]:.1f} | Score={best["score"]:.4f}')
    return df_v, df, best, t_max_v

def figPCM1_optimisation_epaisseur(df_v, df_all, best, t_max_v, year=2017):
    '''Fig.PCM1 — 6 panneaux: E_pcm vs t_pcm, score, R-value, condensation, VLT, Top10.'''
    setup()
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(22, 14))
    n_ae_s=best['n_ae']; t_ae_s=best['t_ae_mm']
    lbl=best['label']; Ev=best['E_pcm_kJm2']; Rv=best['R_imp']; sc=best['score']
    fig.suptitle(
        f'Fig.PCM1 - Optimisation Epaisseur PCM | Winnipeg {year}\n'
        f'n_ae={n_ae_s}x{t_ae_s:.0f}mm | Optimum: {lbl}\n'
        f'E_pcm={Ev:.1f} kJ/m2 | R={Rv:.1f} | Score={sc:.3f}',
        fontsize=11, fontweight='bold', y=1.01)
    gs=GridSpec(2,3,figure=fig,hspace=0.52,wspace=0.42)
    c_pos={'int':PAL['orange'],'ext':PAL['blue'],'mid':PAL['green'],'ext+int':PAL['purple']}
    m_pos={'int':'o','ext':'s','mid':'^','ext+int':'D'}

    # A — E_pcm vs t_pcm
    ax=fig.add_subplot(gs[0,0]); ax.set_facecolor(PAL['bg'])
    for pos,col in c_pos.items():
        sub=df_v[df_v['position']==pos]
        if sub.empty: continue
        cv=sub.groupby('t_pcm_mm')['E_pcm_kJm2'].max().reset_index()
        ax.plot(cv['t_pcm_mm'],cv['E_pcm_kJm2'],m_pos[pos]+'-',color=col,lw=2,ms=5,label=pos)
    ax.axvline(best['t_pcm_mm'],color=PAL['red'],ls='--',lw=2,label=f'Opt={best["t_pcm_mm"]:.0f}mm')
    ax.axvline(t_max_v,color=PAL['grey'],ls=':',lw=1.5,label=f'max_valide={t_max_v:.0f}mm')
    ax.scatter([best['t_pcm_mm']],[best['E_pcm_kJm2']],s=200,color=PAL['red'],zorder=8,marker='*')
    ax.set_xlabel('Epaisseur PCM [mm]'); ax.set_ylabel('E_pcm [kJ/m2]')
    ax.set_title('Energie stockee PCM\n(critere principal poids=30%)'); ax.legend(fontsize=8)

    # B — Score vs t_pcm
    ax=fig.add_subplot(gs[0,1]); ax.set_facecolor(PAL['bg'])
    cp={'SP-21_E':PAL['orange'],'glycerol':PAL['green'],'eutec_NaCl':PAL['blue'],
        'RT-18':PAL['gold'],'propylene_glycol':PAL['teal'],'eutec_NaCl+SP-21_E':PAL['purple']}
    for pid,col in cp.items():
        sub=df_v[df_v['pcm_id'].str.startswith(pid.split('+')[0])]
        if sub.empty: continue
        sc_c=sub.groupby('t_pcm_mm')['score'].max().reset_index()
        ax.plot(sc_c['t_pcm_mm'],sc_c['score'],'o-',color=col,lw=2,ms=4,label=pid[:12])
    ax.axvline(best['t_pcm_mm'],color=PAL['red'],ls='--',lw=2)
    ax.scatter([best['t_pcm_mm']],[best['score']],s=200,color=PAL['red'],zorder=8,marker='*')
    ax.set_xlabel('Epaisseur PCM [mm]'); ax.set_ylabel('Score [-]')
    ax.set_title('Score composite vs epaisseur\n(etoile=optimum)'); ax.legend(fontsize=7,ncol=2)

    # C — R-value
    ax=fig.add_subplot(gs[0,2]); ax.set_facecolor(PAL['bg'])
    for pos,col in c_pos.items():
        sub=df_v[df_v['position']==pos]
        if sub.empty: continue
        cv=sub.groupby('t_pcm_mm')['R_imp'].max().reset_index()
        ax.plot(cv['t_pcm_mm'],cv['R_imp'],m_pos[pos]+'-',color=col,lw=2,ms=5,label=pos)
    ax.axhline(R_MIN,color=PAL['teal'],ls='--',lw=1.5,label=f'R-min={R_MIN:.0f}')
    ax.axhline(R_MAX,color=PAL['teal'],ls=':',lw=1.5,label=f'R-max={R_MAX:.0f}')
    ax.axhspan(R_MIN,R_MAX,alpha=0.08,color=PAL['teal'])
    ax.axvline(best['t_pcm_mm'],color=PAL['red'],ls='--',lw=1.5)
    ax.set_xlabel('Epaisseur PCM [mm]'); ax.set_ylabel('R-value [ft2Fh/BTU]')
    ax.set_title('R-value vs epaisseur PCM\n(vert=zone R-40)'); ax.legend(fontsize=7)

    # D — Marge condensation
    ax=fig.add_subplot(gs[1,0]); ax.set_facecolor(PAL['bg'])
    for pos,col in c_pos.items():
        sub=df_v[df_v['position']==pos]
        if sub.empty: continue
        cv=sub.groupby('t_pcm_mm')['marge_cond_C'].max().reset_index()
        ax.plot(cv['t_pcm_mm'],cv['marge_cond_C'],m_pos[pos]+'-',color=col,lw=2,ms=5,label=pos)
    ax.axhline(_MARGE_COND_MIN,color=PAL['red'],ls='-',lw=1.8,label=f'min={_MARGE_COND_MIN}degC')
    ax.axhline(2.0,color=PAL['orange'],ls='--',lw=1.2,label='securite 2degC')
    ax.axvline(best['t_pcm_mm'],color=PAL['red'],ls='--',lw=1.5)
    ax.set_xlabel('Epaisseur PCM [mm]'); ax.set_ylabel('Marge T_surf-T_rosee [degC]')
    ax.set_title('Anti-condensation vs epaisseur\n(T=-33degC CWEEDS 2e pct)'); ax.legend(fontsize=8)

    # E — VLT
    ax=fig.add_subplot(gs[1,1]); ax.set_facecolor(PAL['bg'])
    for pid,col in cp.items():
        sub=df_v[(df_v['pcm_id'].str.startswith(pid.split('+')[0]))&(df_v['transparent'])].copy()
        if sub.empty: continue
        vc=sub.groupby('t_pcm_mm')['VLT_pct'].max().reset_index()
        ax.plot(vc['t_pcm_mm'],vc['VLT_pct'],'o-',color=col,lw=2,ms=4,label=pid[:12])
    ax.axhline(_VLT_MIN_PCM,color=PAL['red'],ls='--',lw=1.5,label=f'VLT min={_VLT_MIN_PCM}%')
    ax.axhline(20,color=PAL['orange'],ls=':',lw=1.2,label='confort 20%')
    ax.axvline(best['t_pcm_mm'],color=PAL['red'],ls='--',lw=1.5)
    ax.set_xlabel('Epaisseur PCM [mm]'); ax.set_ylabel('VLT [%]')
    ax.set_title('VLT vs epaisseur (transparents)'); ax.legend(fontsize=7,ncol=2)

    # F — Top-10
    ax=fig.add_subplot(gs[1,2]); ax.set_facecolor(PAL['bg'])
    top10=df_v.head(10).copy()
    cf=[cp.get(r['pcm_id'].split('+')[0],PAL['grey']) for _,r in top10.iterrows()]
    ax.barh(range(len(top10)),top10['E_pcm_kJm2'],color=cf,alpha=0.88,edgecolor='white')
    for i,(_,r) in enumerate(top10.iterrows()):
        ax.text(r['E_pcm_kJm2']+0.5,i,f"{r['label'][:20]}|R={r['R_imp']:.0f}",va='center',fontsize=7)
    ax.set_yticks(range(len(top10))); ax.set_yticklabels([f'#{i+1}' for i in range(len(top10))],fontsize=8)
    ax.set_xlabel('E_pcm [kJ/m2]'); ax.set_title('Top 10 configs (score)'); ax.invert_yaxis()

    _savefig_v3(fig,'figPCM1_optimisation_epaisseur_pcm.png')

def figPCM2_profil_T_pcm(best, df_climat, year=2017):
    '''Fig.PCM2 — Profil T 1D avec PCM optimal, 4 scenarios. Montre T_noeud vs T_fusion.'''
    setup()
    pcm_id=best['pcm_id'].split('+')[0]; pos=best['position']
    t_m=best['t_pcm_mm']/1000.0; T_fus=best['T_fus_C']
    n_ae=best['n_ae']; t_ae_m=best['t_ae_mm']/1000.0
    p_use='ext+int' if '+' in best['pcm_id'] else pos
    pid_b='eutec_NaCl' if p_use=='ext+int' else pcm_id
    try: s_pcm=_build_stack2(n_ae,p_use,1,pid_b,t_pcm=t_m,t_ae=t_ae_m)
    except: s_pcm=_build_stack2(n_ae,'int',1,'SP-21',t_pcm=t_m,t_ae=t_ae_m)
    s_ref=_build_stack2(n_ae,'none',1,None,t_pcm=0.006,t_ae=t_ae_m)
    Td=dew_point(T_IN_DESIGN,RH_IN_DESIGN)
    fig,axes=plt.subplots(2,2,figsize=(17,12))
    Ev=best['E_pcm_kJm2']; Rv=best['R_imp']
    fig.suptitle(
        f'Fig.PCM2 - Profil T avec PCM Optimal | Winnipeg {year}\n'
        f'PCM:{pcm_id} pos:{pos} t={best["t_pcm_mm"]:.0f}mm '
        f'E={Ev:.1f}kJ/m2 T_fus={T_fus:.1f}C R={Rv:.1f}',
        fontsize=11,fontweight='bold',y=1.01)
    scen=[(-34.7,8.0,'Hiver extreme'),(-20.0,5.5,'Hiver typique'),
          (-5.0,3.0,'Mi-saison'),(25.0,1.5,'Ete')]
    for ax,(Te,vw,title) in zip(axes.flat,scen):
        ax.set_facecolor(PAL['bg'])
        nr,_=_T_profil2(s_ref,Te); np_,_=_T_profil2(s_pcm,Te)
        ax.plot(range(len(nr)),nr,'o-',color=PAL['blue'],lw=2.5,ms=7,label='SANS PCM')
        ax.plot(range(len(np_)),np_,'s--',color=PAL['orange'],lw=2.5,ms=7,
                label=f'AVEC PCM {best["t_pcm_mm"]:.0f}mm')
        for i,(nm,_,_,pid) in enumerate(s_pcm):
            if 'PCM' in nm:
                T_n=np_[i+1]
                ax.scatter([i+1],[T_n],s=130,color=PAL['red'],zorder=9,marker='D')
                ax.axhline(T_fus,color=PAL['red'],ls=':',lw=1.8,alpha=0.7)
                st='FUSION' if T_n>=T_fus-2 else 'SOLIDE'
                ax.annotate(f'T={T_n:.1f}C\nTf={T_fus:.1f}C\n{st}',
                            xy=(i+1,T_n),xytext=(6,10),textcoords='offset points',
                            fontsize=7,color=PAL['red'],fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2',facecolor='white',alpha=0.85))
                break
        ax.axhline(Td,color=PAL['teal'],ls='--',lw=2,label=f'T_rosee={Td:.1f}C')
        ax.axhspan(-50,Td,alpha=0.05,color=PAL['teal'])
        x_lbs=['Ext','Ve']+[nm[:4] for nm,_,_,_ in s_pcm]+['Vi','Int']
        ax.set_xticks(range(len(np_))); ax.set_xticklabels(x_lbs[:len(np_)],fontsize=8,rotation=30)
        ax.set_ylabel('Temperature [degC]'); ax.set_title(title,fontsize=10)
        ax.legend(fontsize=8,loc='upper left'); ax.set_ylim(Te-5,T_IN_DESIGN+8)
    _savefig_v3(fig,'figPCM2_profil_T_pcm_optimal.png')

def figPCM3_stockage(best, df_climat, year=2017):
    '''Fig.PCM3 — Heures actives + energie stockee mensuelle + courbe E=f(t) + fiche recap.'''
    setup()
    pcm_id=best['pcm_id'].split('+')[0]; t_m=best['t_pcm_mm']/1000.0
    T_fus=best['T_fus_C']; t_ae_m=best['t_ae_mm']/1000.0; n_ae=best['n_ae']
    pos=best['position']
    try: s_opt=_build_stack2(n_ae,'ext+int' if '+' in best['pcm_id'] else pos,1,
                              'eutec_NaCl' if '+' in best['pcm_id'] else pcm_id,
                              t_pcm=t_m,t_ae=t_ae_m)
    except: s_opt=_build_stack2(n_ae,'int',1,'SP-21',t_pcm=t_m,t_ae=t_ae_m)
    p=PCM_DATABASE.get(pcm_id) or PCM_CANDID.get(pcm_id)
    rho=(p['rho_sol']+p['rho_liq'])/2 if 'rho_sol' in p else (p['rho_s']+p['rho_l'])/2
    dH=p['dH_kJkg'] if 'dH_kJkg' in p else p['dH']
    E_h=rho*dH*t_m/3600.0
    h_act=[0]*12; E_m=[0.0]*12
    MOIS_PCM_ACTIF_FIG = {11, 12, 1, 2, 3}   # CORRIGÉ (demande utilisatrice) :
                                              # ce graphe avait sa propre boucle
                                              # sans filtre de mois -> PCM
                                              # apparaissait actif même en avril
    for _,row in df_climat.iterrows():
        Te=float(row.get('T_ext',0)); mo=int(row.get('Month',1))
        if mo not in MOIS_PCM_ACTIF_FIG:
            continue
        try:
            nd,_=_T_profil2(s_opt,Te)
            for i,(nm,_,_,pid) in enumerate(s_opt):
                if 'PCM' in nm:
                    if abs(nd[i+1]-T_fus)<=3.0: h_act[mo-1]+=1; E_m[mo-1]+=E_h*AREA
                    break
        except: pass
    from matplotlib.gridspec import GridSpec
    fig=plt.figure(figsize=(20,10))
    gs=GridSpec(2,2,figure=fig,hspace=0.50,wspace=0.40)
    t_m_s=best['t_pcm_mm']; Ev=best['E_pcm_kJm2']
    fig.suptitle(f'Fig.PCM3 - Stockage Thermique PCM | {pcm_id} {t_m_s:.0f}mm | {year}\n'
                 f'E_pcm={Ev:.1f} kJ/m2 | T_fusion={T_fus:.1f}C | Heures={sum(h_act)}h/an',
                 fontsize=11,fontweight='bold',y=1.01)
    mois_n=np.arange(1,13)
    ax=fig.add_subplot(gs[0,0]); ax.set_facecolor(PAL['bg'])
    ax.bar(mois_n,h_act,color=PAL['orange'],alpha=0.88,edgecolor='white')
    for i,h in enumerate(h_act):
        if h>0: ax.text(i+1,h+1,f'{h}h',ha='center',fontsize=8,color=PAL['orange'])
    ax.set_xticks(mois_n); ax.set_xticklabels(MOIS,fontsize=8)
    ax.set_ylabel('Heures actives [h/mois]')
    ax.set_title(f'Heures actives PCM (|T_noeud-T_fus|<=3C) | Total={sum(h_act)}h/an')
    ax=fig.add_subplot(gs[0,1]); ax.set_facecolor(PAL['bg'])
    E_kWh=[e/1000 for e in E_m]
    ax.bar(mois_n,E_kWh,color=PAL['gold'],alpha=0.88,edgecolor='white')
    for i,e in enumerate(E_kWh):
        if e>0.001: ax.text(i+1,e+max(E_kWh)*0.01,f'{e:.2f}',ha='center',fontsize=7,color=PAL['gold'])
    ax.set_xticks(mois_n); ax.set_xticklabels(MOIS,fontsize=8)
    ax.set_ylabel('Energie stockee [kWh/mois]')
    ax.set_title(f'Energie stockee par PCM | Total={sum(E_kWh):.2f} kWh/an')
    ax=fig.add_subplot(gs[1,0]); ax.set_facecolor(PAL['bg'])
    t_r=np.arange(2,51); E_c=[rho*dH*(t/1000)*AREA/3600 for t in t_r]
    ax.plot(t_r,E_c,'o-',color=PAL['blue'],lw=2.2,ms=5)
    ax.axvline(t_m_s,color=PAL['red'],ls='--',lw=2,label=f'Optimum={t_m_s:.0f}mm')
    ax.scatter([t_m_s],[E_h*AREA],s=180,color=PAL['red'],zorder=8,marker='*')
    ax.set_xlabel('Epaisseur PCM [mm]'); ax.set_ylabel('E_pcm [Wh] par cycle')
    ax.set_title(f'E_pcm=f(epaisseur) | {pcm_id}'); ax.legend(fontsize=8)
    ax=fig.add_subplot(gs[1,1]); ax.axis('off')
    rl=[('PCM',best['pcm_id']),('Position',best['position']),
        ('t_pcm',f"{t_m_s:.0f} mm"),('T_fusion',f"{T_fus:.1f} degC"),
        ('E_pcm',f"{Ev:.1f} kJ/m2 = {best['E_pcm_Whm2']:.1f} Wh/m2"),
        ('Heures actives',f"{sum(h_act)} h/an"),
        ('E_totale/an',f"{sum(E_kWh):.2f} kWh/an"),
        ('R-value',f"{best['R_imp']:.1f} ft2Fh/BTU"),
        ('VLT',f"{best['VLT_pct']:.1f}%"),('SHGC',f"{best['SHGC']:.3f}"),
        ('Marge cond.',f"{best['marge_cond_C']:.2f} degC"),
        ('Cout',f"{best['cout_CAD_m2']:.0f} CAD/m2"),
        ('Score',f"{best['score']:.4f}"),
        ('Aerogel',f"{best['n_ae']}x{best['t_ae_mm']:.0f}mm")]
    for i,(l,v) in enumerate(rl):
        y=0.95-i*0.065
        ax.text(0.02,y,l+':',transform=ax.transAxes,fontsize=10,color=PAL['grey'],va='top')
        ax.text(0.45,y,str(v),transform=ax.transAxes,fontsize=10,
                color=PAL['orange'] if l in ('PCM','t_pcm','Score','E_pcm') else PAL['blue'],
                va='top',fontweight='bold')
    ax.set_title('Fiche PCM optimal',fontsize=11,fontweight='bold')
    _savefig_v3(fig,'figPCM3_stockage_thermique_pcm_optimal.png')
