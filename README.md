# Fenêtre intelligente — vitrage aérogel + PCM + réflecteur solaire (Winnipeg)

MITACS Globalink 2026 — Projet 50327 · Pr. Eric Bibeau, Université du Manitoba
Stagiaire : Sirine Brahem (ENIM)

Version modulaire du notebook `notebook_SP21_22_5C_FINAL__1___1_.ipynb`.
**Aucune équation, constante, hypothèse physique ou méthode de calcul n'a été
modifiée** : seul le découpage en fichiers et la structuration ont changé.

---

## 1. Structure et ordre de dépendance

```
common.py                             ← noyau : constantes, air, DB vitrage/cadre/climat, palette
   └── thermal_analysis.py            ← solveur 1D, optique, condensation, figures fig01..figV2E
          ├── frame_glazing.py        ← épaisseur aérogel (figEP1, figEP2)
          └── pcm_analysis.py         ← PCM Phase 1 & 2 (figP1..figP6, figPCM1..3)
                 └── solar_reflector.py       ← réflecteur mono/multi, tracking (figR1..R10, figMR1..3)
                        └── main.py           ← orchestrateur : run_reflecteur_v3(), tracking vs fixe
                               └── optimisation_configuration_optimale.py  ← optimiseur global (F1..F5)
                                      └── variables.py   ← PARAMÈTRES DE CONCEPTION
                                             └── analyses.py  ← POINT D'ENTRÉE (à exécuter)
```

| Fichier | Rôle |
|---|---|
| `common.py` | Constantes physiques/ISO/ASHRAE, propriétés de l'air, chargeurs de bases (vitrage, cadre, climat CWEEDS), palette et `setup()` / `savefig()` / `_savefig_v3()` |
| `thermal_analysis.py` | Conduction/convection/rayonnement, `WinCfg`, `solve()`, `transparency()`, condensation, 8 figures |
| `frame_glazing.py` | `optimiser_epaisseur_aerogel()` + 2 figures |
| `pcm_analysis.py` | Base PCM, Phase 1 & Phase 2, `optimiser_epaisseur_pcm()`, 9 figures |
| `solar_reflector.py` | Base réflecteurs, géométrie solaire, bilans additifs mono/multi, héliostat, 13 figures |
| `main.py` | `run_reflecteur_v3()`, `etude_tracking_vs_fixe()`, `bilan_reflecteur_fixe_optimal()` |
| `optimisation_configuration_optimale.py` | Score composite J, recherche combinatoire, `optimiser()`, figures F1..F5 et tableaux |
| `variables.py` | **Tous les paramètres de conception** — le seul fichier à modifier pour changer l'étude |
| `analyses.py` | Script d'exécution : les 9 analyses du notebook + `if __name__ == "__main__"` |

---

## 2. Installation et exécution

```bash
pip install numpy pandas matplotlib openpyxl
python3 analyses.py
```

Les fichiers de données doivent être **dans le même dossier** que les modules :

| Fichier | Statut | Sans lui |
|---|---|---|
| `CAN_MB_WINNIPEG_INTL_A_CWEEDS2011_corrected.csv` | **obligatoire** | `FileNotFoundError` |
| `Reflecteurs_Miroir_vs_Smart.xlsx` | **obligatoire** | `KeyError: '3M-VM2000-RADIANT-MIRROR'` (la base de secours interne n'a pas cette clé) |
| `verre_database_NETTOYEE_5374_produits.csv` | optionnel | base interne de 13 vitrages (vitrage par défaut `CARD-366`/`SPEC-MONO` au lieu de `V19578`) |
| `fram.txt` | optionnel | 4 cadres de référence + Duxton FiberWall |
| `pcm_database_CORRIGE.csv` | optionnel | 5 PCM de référence |

Sorties : `resultats_PFE_V3/` (28 figures) et `resultats_optimisation_globale/`
(15 figures), soit 43 PNG.

**Durée** : avec `ECHANTILLON_RAPIDE = 10` (valeur du notebook), comptez
plusieurs heures. Pour un essai rapide, mettez `ECHANTILLON_RAPIDE = 400`
dans `variables.py` (~1 min 30 pour le pipeline complet).

### Exécuter une seule analyse

```python
import analyses as a
df, yr = a.analyse_donnees_communes()
cfg, r_h, refl_opt, sim = a.analyse_thermique(df, yr)
a.analyse_reflecteur(cfg, r_h, refl_opt, sim, df, yr)
```

---

## 3. Points d'attention

- **`OUT_DIR` est défini deux fois** (dans `common`, puis dans
  `optimisation_configuration_optimale`). Dans le notebook, la seconde
  définition écrasait la première : les figures passant par `savefig()`
  (figP1…figP6) allaient donc dans `resultats_optimisation_globale/`.
  Ce comportement est **reproduit à l'identique** par la ligne
  `_common.OUT_DIR = OUT_DIR` dans `optimisation_configuration_optimale.py`.
  Commentez-la si vous préférez que les figures PCM aillent dans
  `resultats_PFE_V3/`.
- **`variables.py` propage ses valeurs vers `main.py`** (4 lignes en fin de
  fichier) pour reproduire l'écrasement du notebook. Les valeurs étant
  aujourd'hui identiques des deux côtés, cela ne change aucun résultat.
- `warnings.filterwarnings('ignore')` (hérité du notebook) est conservé dans
  `common.py` : les avertissements pandas/numpy restent masqués.
- Backend matplotlib `Agg` (non interactif) fixé dans `common.py`, avant
  l'import de `pyplot` comme matplotlib l'exige. C'était déjà le backend actif
  au moment où le notebook traçait ses figures.
