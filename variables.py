#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
variables.py — PARAMÈTRES DE CONCEPTION (source unique de vérité)
================================================================================
Reprend la cellule « VARIABLES » du notebook. Modifier UNIQUEMENT ce fichier
pour changer la conception étudiée : aucune autre partie du code ne re-déclare
ces paramètres en dur.

Dépend de : common.py (T_IN_DESIGN, T_OUT_DESIGN, pour affichage)
================================================================================
"""
from common import T_IN_DESIGN, T_OUT_DESIGN

# ══════════════════════════════════════════════════════════════════════════
# TEMPÉRATURES DE CONCEPTION (déjà définies dans common.py, affichées ici
# pour référence — modifier T_IN_DESIGN directement dans la cellule
# "common.py" ci-dessus si besoin, PAS ici, pour rester la source unique)
# ══════════════════════════════════════════════════════════════════════════
print(f"T_IN_DESIGN (intérieur)  : {T_IN_DESIGN} °C")
print(f"T_OUT_DESIGN (extérieur) : {T_OUT_DESIGN} °C")

# ══════════════════════════════════════════════════════════════════════════
# FENÊTRE — configuration canonique étudiée dans tout le notebook
# ══════════════════════════════════════════════════════════════════════════
N_AE_CANONIQUE      = 2          # nombre de couches d'aérogel
T_AE_MM_CANONIQUE   = 50.0       # épaisseur par couche [mm]

# ══════════════════════════════════════════════════════════════════════════
# PCM — matériau retenu pour toute l'étude (voir justification section PCM)
# ══════════════════════════════════════════════════════════════════════════
PCM_ID_CANONIQUE = "SP-21"   # CHANGE : Rubitherm SP-21, T_fusion=21°C (sel hydrate transparent)
T_PCM_MM_CANONIQUE = 30.0   # CHANGE : 30mm (meilleur compromis croisements/energie pour SP-21)
PCM_POS_CANONIQUE = "int"

# ══════════════════════════════════════════════════════════════════════════
# RÉFLECTEUR — produit et position canoniques (fixe, position optimisée
# une fois pour toutes) + cible de redirection (géométrie miroir-fenêtre)
# ══════════════════════════════════════════════════════════════════════════
REFL_ID_CANONIQUE      = "3M-VM2000-RADIANT-MIRROR"   # cle correcte avec la VRAIE base Reflecteurs_Miroir_vs_Smart.xlsx
TILT_CANONIQUE         = 25.0
AZIM_CANONIQUE         = 80.0
ALT_TARGET_CANONIQUE   = 50.9    # cible de redirection (élévation, °)
AZIM_TARGET_CANONIQUE  = 0.0     # cible de redirection (azimut, °)

# ══════════════════════════════════════════════════════════════════════════
# PARAMÈTRES D'EXÉCUTION — échantillonnage climat pour les tests rapides
# ══════════════════════════════════════════════════════════════════════════
ECHANTILLON_RAPIDE = 10   # 1 heure sur 10 (climat complet = 1)

print()
print(f"Fenêtre    : aérogel {N_AE_CANONIQUE}×{T_AE_MM_CANONIQUE:.0f}mm")
print(f"PCM        : {PCM_ID_CANONIQUE} ({PCM_POS_CANONIQUE}, {T_PCM_MM_CANONIQUE:.0f}mm)")
print(f"Réflecteur : {REFL_ID_CANONIQUE} (tilt={TILT_CANONIQUE}°, azim={AZIM_CANONIQUE}°)")

# ══════════════════════════════════════════════════════════════════════════
# PROPAGATION VERS main.py — reproduit le comportement du notebook
# ══════════════════════════════════════════════════════════════════════════
# Dans le notebook, toutes les cellules partageaient un espace de noms unique :
# la cellule VARIABLES (exécutée APRÈS la cellule `main`) écrasait donc les
# constantes canoniques déclarées dans `main`. Avec de vrais modules, chaque
# fichier a son propre espace de noms ; ces 4 lignes rétablissent l'écrasement
# pour que `variables.py` reste la seule source de vérité, y compris pour
# run_reflecteur_v3(), etude_tracking_vs_fixe() et bilan_reflecteur_fixe_optimal().
#
# Les valeurs sont AUJOURD'HUI identiques à celles de main.py : ce bloc ne
# change donc AUCUN résultat numérique. Il n'a d'effet que si vous modifiez
# ci-dessus le réflecteur ou sa position.
import main as _main

_main.REFL_ID_CANONIQUE    = REFL_ID_CANONIQUE
_main.TILT_CANONIQUE       = TILT_CANONIQUE
_main.AZIM_CANONIQUE       = AZIM_CANONIQUE
_main.ALT_TARGET_CANONIQUE = ALT_TARGET_CANONIQUE
