import os
import sys
import time
import tomllib
import hashlib
import textwrap
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ----------------------------------------------------------------------
# General model setting
# ----------------------------------------------------------------------

# Code versioning for display and files
VERSION_CODE = "V0.2.11"

# Chrono global (V0.1.26) : bilan temporel par phase en fin de CLI.
_T0 = time.perf_counter()

# ======================================================================
# CONFIG LOADER (chantier REFAC_CONFIG, V0.1.28)
# ======================================================================
# Toute la configuration d'un run vit dans un fichier TOML externe,
# config COMPLETE (~55 lignes autodescriptives : deux runs se
# comparent en entier, diff compris). Ce bloc ne fait que lire,
# valider STRICTEMENT puis affecter : les ~1900 lignes en aval
# lisent exactement les memes noms de variables, avec les memes
# valeurs -> physique inchangee bit a bit (batterie de non-regression
# : defaut gaussian + paddle amp 0.4, cf. journal).
# Lancement : python st-venant_1D_fifth_guess.py runs/<run>.toml
# Nom du run = cle 'name' du TOML (sinon nom du fichier sans
# extension). Le fichier est COPIE dans le repertoire de sortie et
# resume dans OUTPUT PRODUCTS ([CFG] : nom + sha256 court) -> chaque
# output est rejouable a l'identique (provenance).
class ConfigError(Exception):
    """Erreur de configuration : fichier TOML invalide."""

_SCHEMA = {
    "physics":    {"g": float, "n": float},
    "domain":     {"L": float, "dx": float, "dt": float, "T": float},
    # (V0.2.6) width : LARGEUR TRANSVERSALE DU DOMAINE (m, optionnelle,
    # defaut 1.0). Le modele 1D vit par metre de largeur (volumes en
    # m², flux en m²/s) ; width ne change RIEN a la physique : elle
    # sert UNIQUEMENT a convertir les cles/configs exprimees en
    # VOLUME TOTAL m³ (v_tank) vers les unites internes par metre.
    # Meme physique = meme sha : absente ou = 1.0 -> sha inchange.
    "bed":        {"name": str, "params": dict},
    "conditions": {"IC": str, "left": str, "right": str},
    "wavemaker":  {"type": str, "t0": float, "tend": float,
                   "mode": str},
    "numerics":   {"solver": str, "limiter": str, "h_dry": float,
                   "h_thin": float, "h_wet": float, "u_flash": float},
    "trackers":   {"thr_fraction": float, "h_shore": float,
                   "n_exclude": int, "w_speed": int},
    "runup":      {"runup_pct": float, "c_shore_critic": float,
                   "swing_bins": int, "swing_quantile": float,
                   "teleport_cells": float},
    "outputs":    {"static_summary": bool, "png_summary": bool,
                   "movie_summary": bool, "static_shoreline": bool,
                   "png_shoreline": bool, "movie_shoreline": bool,
                   "log_notifications": bool, "info_h_slope": bool,
                   "info_h_dry": bool, "info_h_wet": bool,
                   "info_h_thin": bool},
}

# (V0.1.37) Cles OPTIONNELLES par section (complement de _SCHEMA) :
# non requises ; types verifies quand presentes. eta_rest = still
# water level : ALTITUDE (cote z) de la surface libre au repos.
# Absente -> comportement HISTORIQUE de chaque CI au repos
# (uniform_depth : h = 1 ; lake_at_rest : eta = 1.0) -> zero
# regression. C'est un DATUM : on le fixe une fois (en general
# 0.0) et c'est le FOND qui porte l'epaisseur d'eau (base =
# SWL - h0 sur fond plat).
_OPTIONAL_KEYS = {
    # (V0.2.6) largeur transversale du domaine, cf. _SCHEMA.
    "domain": {"width": float},
    "conditions": {"eta_rest": float,
                   # (V0.1.45) IC dambreak : reservoir pose sur la
                   # surface de repos (eta_rest) ; mur de hauteur
                   # dam_height, front tanh a dam_x0 (demi-largeur
                   # dam_w), reservoir entre le bord gauche et dam_x0.
                   "dam_height": float, "dam_x0": float, "dam_w": float},
    # (V0.1.39) Films : movie_format ("gif"|"mp4") et movie_stride
    # (int >= 1, 1 frame filmee sur N). Ces cles vivent dans [outputs]
    # -> elles PARTICIPENT au sha quand presentes (absentes =
    # comportement historique GIF pleine cadence, sha inchange).
    "outputs": {"movie_format": str, "movie_stride": int,
                "movie_fps": int,
    # (V0.2.9) OPTIONS DE TRACE (defauts = comportement V0.2.8) :
    # vel_arrows      : fleches horizontales u de surface (defaut true)
    # seep_w_arrows   : fleches verticales w sur le fond (defaut true)
    # seep_w_dilate   : dilatation visuelle des fleches verticales,
    #                   facteur > 0 (defaut 1.0 ; 5.0 = 5x plus longues)
    # seep_w_panel    : courbe w(x) dans le GRAPHE BAS du film, axe
    #                   Y droit supplementaire (defaut false)
    # gw_show         : tout l'affichage groundwater : carte psi +
    #                   vecteurs Darcy + reserve d'axe sous le fond
    #                   (defaut true ; false = l'aquifere n'est plus
    #                   trace du tout, calcul inchange)
    # gw_arrows       : vecteurs Darcy blancs seuls (defaut true ;
    #                   la carte psi reste si gw_show = true)
    # gw_arrow_cols   : nombre CIBLE de colonnes flechees dans
    #                   l'aquifere, >= 1 (defaut 15 = V0.2.8) ;
    #                   40 = densite x2.7
                "vel_arrows": bool, "seep_w_arrows": bool,
                "seep_w_dilate": float, "seep_w_panel": bool,
                "gw_show": bool, "gw_arrows": bool,
                "gw_arrow_cols": int},
    # (V0.2.8) type "jonswap-original" : parametres EXPLICITES par
    # type (RIEN de surcharge). hs = hauteur significative (m),
    # tp = periode de pic (s), gamma = facteur de pic (defaut 3.3),
    # n_comp = nombre de composantes harmoniques (defaut 50),
    # seed = graine des phases (defaut 0, DETERMINISTE : meme
    # graine = meme mer). amp/period/sigma restent les parametres
    # de sin/gauss/off : leur presence est EXIGEE pour ces types et
    # REFUSEE pour jonswap-original (checks par type ci-dessous).
    "wavemaker": {"amp": float, "period": float, "sigma": float,
                  "hs": float, "tp": float,
                  "gamma": float, "n_comp": int, "seed": int},
}

# Registre des fonds (meme pattern que CI/CL/FE/solveurs/limiteurs) :
# chaque profil nomme declare SES parametres requis. "compose" est
# l'element special du mini-langage de formes : SOMME d'elements
# nommes, chacun avec ses parametres (barre sur pente, marche,
# banc...). "points" importe une bathymetrie CSV (colonnes x,z,
# en-tete, separateur virgule), interpolee lineairement.
_BED_PARAMS = {
    "flat":      ["base"],
    "slope":     ["base", "slope"],
    "points":    ["file", "format"],
    "piecewise": ["breakpoints"],
}

def _check(cond, msg):
    if not cond:
        raise ConfigError(msg)

def _type_ok(value, typ):
    if typ is bool:
        return isinstance(value, bool)
    if typ is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if typ is float:
        return (isinstance(value, (int, float))
                and not isinstance(value, bool))
    return isinstance(value, typ)

def _validate_bed(spec):
    """Validation d'un element de fond (racine ou element de compose).
    Retourne le dict params (inline pour les elements de compose)."""
    _check(isinstance(spec, dict) and "name" in spec,
           "[bed] element invalide : cle 'name' requise")
    name = spec["name"]
    params = spec.get("params",
                     {k: v for k, v in spec.items() if k != "name"})
    if name == "compose":
        els = spec.get("elements")
        _check(isinstance(els, list) and els,
               "[bed] compose : liste 'elements' requise, non vide")
        for el in els:
            _validate_bed(el)
        return params
    _check(name in _BED_PARAMS,
           f"[bed] profil inconnu : {name!r} "
           f"(registre : {sorted(_BED_PARAMS) + ['compose']})")
    req = _BED_PARAMS[name]
    absent = [k for k in req if k not in params]
    _check(not absent,
           f"[bed.params] profil {name!r} : requis {req}, "
           f"absents {absent}")
    if name == "points":
        _check(os.path.isfile(params["file"]),
               f"[bed.params] file introuvable : {params['file']!r}")
    return params

# ---- Lecteurs de bathymetrie (x, z) : registre BED_READERS (V0.1.29) -
# UNITES IMPOSEES : metres pour x ET z (aucune conversion ; si le
# fichier est dans une autre unite, le convertir AVANT). Le domaine
# [0, L] est dans la meme unite : le modele n'utilise QUE la partie
# du fichier couvrant [0, L] (points hors domaine signales par un
# WARNING, pas une erreur) ; si [0, L] n'est pas couvert par le
# fichier -> ERREUR explicite. Formats reconnus, choisis par la cle
# 'format' du TOML ; "auto" renifle le separateur (; tabulation ,
# espace) et tolere en-tetes textuels et lignes commentees (# % !).
def _read_xy_lines(path, sep):
    xs, zs = [], []
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith(("#", "%", "!")):
                continue
            parts = (line.split(sep) if sep is not None else line.split())
            parts = [q.strip() for q in parts if q.strip()]
            if len(parts) < 2:
                continue                    # ligne texte (en-tete)
            try:
                xv, zv = parts[0], parts[1]
                if sep != ",":              # virgule decimale tolerate
                    xv = xv.replace(",", ".")   # (format fr : ; et tab)
                    zv = zv.replace(",", ".")
                xs.append(float(xv))
                zs.append(float(zv))
            except ValueError:
                continue                    # en-tete / texte non numerique
    _check(len(xs) >= 2,
           f"[bed] {path} : moins de 2 points (x, z) numeriques lus")
    return np.asarray(xs), np.asarray(zs)

def _reader_auto(path):
    """Renifle le separateur sur la premiere ligne utile, puis delegue."""
    line = ""
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if s and not s.startswith(("#", "%", "!")):
                line = s
                break
    _check(bool(line), f"[bed] {path} : aucune ligne de donnees")
    if ";" in line:
        return BED_READERS["csv_semicolon"](path)
    if "\t" in line or len(line.split()) == 2 and len(line.split()[0].split(",")) > 1:
        return BED_READERS["csv_tab"](path)
    if "," in line:
        return BED_READERS["csv_comma"](path)
    return BED_READERS["txt_space"](path)

BED_READERS = {
    "auto":          _reader_auto,
    "csv_comma":     lambda p: _read_xy_lines(p, ","),
    "csv_semicolon": lambda p: _read_xy_lines(p, ";"),
    "csv_tab":       lambda p: _read_xy_lines(p, "\t"),
    "txt_space":     lambda p: _read_xy_lines(p, None),
}

def _bed_from_file(x, params):
    """Fond depuis un fichier (x, z) : lecture, validation, couverture
    [0, L] et interpolation lineaire sur la grille du modele."""
    path = params["file"]
    fmt = params["format"]
    _check(fmt in BED_READERS,
           f"[bed.params] format inconnu : {fmt!r} "
           f"(lecteurs : {sorted(BED_READERS)})")
    xs, zs = BED_READERS[fmt](path)
    _check(np.all(np.isfinite(xs)) and np.all(np.isfinite(zs)),
           f"[bed] {path} : valeurs non numeriques detectees")
    if not np.all(np.diff(xs) > 0.0):
        order = np.argsort(xs)
        xs, zs = xs[order], zs[order]
        print(f"[BED] {path} : x non croissants -> points tries")
    _check(np.all(np.diff(xs) > 0.0),
           f"[bed] {path} : x dupliques interdits "
           "(strictement croissants requis apres tri)")
    L_dom = float(x[-1])
    _check(xs[0] <= 0.0 and xs[-1] >= L_dom,
           f"[bed] {path} : le domaine [0, {L_dom:g}] m depasse la "
           f"plage couverte par le fichier [{xs[0]:g}, {xs[-1]:g}] m")
    n_out = int(np.sum((xs < 0.0) | (xs > L_dom)))
    if n_out:
        print(f"[BED] {path} : {n_out} point(s) hors [0, {L_dom:g}] m "
              f"-> ignores par le modele (unites : metres)")
    return np.interp(x, xs, zs)

def build_bed(x, spec):
    """Construction du fond : profil nomme, ou somme d'elements
    (compose). Numeriquement IDENTIQUE aux definitions historiques :
    slope -> base + slope*x, flat -> base*ones (bit a bit)."""
    name = spec["name"]
    params = _validate_bed(spec)
    if name == "compose":
        z = np.zeros_like(x)
        for el in spec["elements"]:
            z = z + build_bed(x, el)
        return z
    if name == "flat":
        return params["base"] * np.ones_like(x)
    if name == "slope":
        return params["base"] + params["slope"] * x
    if name == "points":
        return _bed_from_file(x, params)
    if name == "piecewise":
        bp = np.asarray(params["breakpoints"], dtype=float)
        return np.interp(x, bp[:, 0], bp[:, 1])
    raise ConfigError(f"[bed] profil non implemente : {name!r}")

# ======================================================================
# (V0.1.43) SEEPAGE DE FOND : registre des lois porales
# ======================================================================
# Chaque loi decrit le PASSAGE de l'interface (le bottom proprement
# dit), pas ce qui se passe dessous. Fonctions PURES, vectorisees,
# a flux SIGNE : w > 0 = sortie du domaine superieur, w < 0 = entree
# (sens double prevu, tests en sortie seule a ce stade). Signature
# fixe : w = law(h, k, phi, e, cd, hb) en m/s ; g est le module-global. Une
# nouvelle tentative = une nouvelle entree, le coeur n'est pas touche.
# (V0.1.47) HB : charge hydraulique imposee SOUS l'interface (head
# aval), portee PAR SEGMENT via la cle optionnelle h_below (defaut
# 0.0 = drainage libre). h < hb -> l'eau ENTRE dans le domaine
# superieur (sens double, enfin actif).

def law_none(h, k, phi, e, cd, hb):
    """Impermeable : w = 0 (comportement historique, bit a bit)."""
    return np.zeros_like(h)

def _orifice_submerge(h, cd, hb):
    """Orifice submerge, reversible :
    w = cd sqrt(2 g |h - hb|) sign(h - hb)   (cd = 1 = torricelli)
    h > hb : sortie torricellienne ; h < hb : ENTREE depuis dessous ;
    h = hb : equilibre, w = 0. hb = 0 et h > 0 (cellule mouillee) :
    se reduit a l'expression historique, bit a bit."""
    _dh = h - hb
    return cd * np.sqrt(2.0 * g * np.abs(_dh)) * np.sign(_dh)

def law_torricelli(h, k, phi, e, cd, hb):
    """Open (pas de fond), chute LIBRE (ou submergee si hb > 0) :
    w = sqrt(2 g |h - hb|) sign(h - hb) ; hb = 0 -> w = sqrt(2 g h).
    Autolimitee : h -> hb => w -> 0. k, phi, e, cd ignores (pas de
    materiau)."""
    return _orifice_submerge(h, 1.0, hb)

def law_torricelli_weisbach(h, k, phi, e, cd, hb):
    """Open avec FRICTION DE PAROI au passage : Torricelli borne par
    la perte de charge de Darcy-Weisbach, w = cd sqrt(2 g h) (hb=0).
    Bilan de charge quasi-stationnaire u^2/2 (1 + c_f) = g h, donc
    cd = 1/sqrt(1 + c_f) : coefficient de DEBIT adimensionnel.
    cd = 1 -> torricelli pur (bit a bit) ; friction forte -> cd -> 0,
    l'eau passe lentement. La borne physique reste la chute libre.
    hb > 0 : orifice submerge reversible (cf. _orifice_submerge).
    k, phi, e ignores."""
    return _orifice_submerge(h, cd, hb)

def law_torricelli_bouchette(h, k, phi, e, cd, hb):
    """(V0.2.2) Open, FENTE PROPRE, segment-aware : le cd n'est PAS
    une propriete distribuee par unite de surface (ca, c'est un
    materiau resistif : darcy/forchheimer), c'est un effet de BORD
    (vena contracta + friction des deux faces d'extremite du
    passage). La rasterisation lui passe le cd EFFECTIF par noeud :

        cd_i = 1 - (1 - cd_seg) * g_i,
        g_i  = exp(-max(0, delta_i - l_fric) / l_fric),
        delta_i = min(x_i - x0, x1 - x_i)  (bord le plus proche),
        l_fric  = longueur d'influence des bords (defaut dx).

    Cahier des charges Frederic (26-27/11/2026) :
    (c) cd = 1  -> Torricelli pur partout, L sans aucun effet ;
    (d) trou d'UNE maille -> loi classique exacte (g = 1, le cd
        du segment s'applique tel quel) ;
    (e) L grand -> le milieu est propre (g -> 0, cd_i -> 1), le cd
        INTEGRE a l'echelle du trou tend vers 1 : la fente elargie
        dissipe relativement moins, ses pertes vivent aux 2 bords.
    k, phi, e ignores ; hb = charge aval (orifice submerge
    reversible, cf. _orifice_submerge)."""
    return _orifice_submerge(h, cd, hb)

def law_darcy(h, k, phi, e, cd, hb):
    """Porous : Darcy a travers l'interface d'epaisseur e,
    w = (k / e) (h - hb). Le rapport k/e [1/s] est une
    CONDUCTANCE : plus e est grand, plus l'interface resiste.
    phi est PORTE mais inutilise ici : au passage d'interface pur,
    c'est le flux volumique (vitesse de Darcy) qui compte, pas la
    vitesse interstitielle ; phi servira des qu'on attache un
    stockage sous l'interface. hb = charge aval ; h < hb -> ENTREE.
    cd ignore."""
    return (k / e) * (h - hb)

PORAL_LAWS = {
    "none":               law_none,
    "torricelli":         law_torricelli,
    "torricelli_weisbach": law_torricelli_weisbach,
    "torricelli_bouchette": law_torricelli_bouchette,
    "darcy":              law_darcy,
}

# Segments valides + resolus (x0, x1, state, law, k, phi, e, cd, hb) remplis
# par load_config si la section [bottom_seepage] est presente.
SEEPAGE_RAW = {"segments": None, "l_fric": [], "v_tank": []}

# (V0.2.0) SECTION [subsurface] OPTIONNELLE : aquifere Darcy 2D (x, z)
# sous le fond, epaisseur b, sature, QUASI-STATIQUE (elliptique
# ∇·(K∇ψ)=0 resolue a chaque pas). Inconnue : charge hydraulique ψ.
# Couplage avec Saint-Venant UNIQUEMENT par les segments porous de
# [bottom_seepage] : soit DIRICHLET (ψ impose = η a l'interface,
# le flux emerge du solveur), soit ROBIN (w = C(η - ψ), C = k/e du
# segment : generalise la loi darcy V0.1.43, Redevient la loi
# discrete quand l'aquifere est court-circuite, cf. ancre (ii)).
# Segments open (torricelli_weisbach...) : le flux du compartiment
# superieur est IGNORE par l'aquifere (Neumann nul dessous, "tuyau
# isole"), il sort du domaine comme avant. Impermeable : Neumann.
# Bords lateraux : Dirichlet controle par la pression hydrostatique
# de la colonne d'eau de surface (variable sur la hauteur), au-dessus
# de la ligne d'eau : ψ = z (pression nulle). Option psi_left/psi_right
# : charge IMPOSEE constante (tests / ances de regression).
# Fond bas : "closed" (Neumann nul) ou "open" (Dirichlet ψ = z_b - b
# + h_deep, h_deep = charge en pression a la base).
# Justification QUASI-STATIQUE : temps de diffusion τ = S_s b²/K ;
# avec S_s ~ 1e-5 1/m, b ~ 1 m, K ~ 1e-3 m/s, τ ~ 1e-2 s << dt. Le
# transitoire (stockage S_s reel) reste un dev futur ; phi et S_s
# ne sont donc PAS des cles de cette version.
SUBSURFACE_RAW = {"active": False}

def _seepage_csv_segments(path, defaults):
    """CSV : une ligne par segment, colonnes x0,x1,state,law,k,phi,e
    (+ cd, h_below OPTIONNELLES, defauts 1.0 / 0.0). law vide =
    defaut de l'etat.
    Segments tries, non chevauchants."""
    law_porous, law_open = defaults
    segs = []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    for ln, s in enumerate(lines, 1):
        s = s.strip()
        if not s:
            continue
        p = [c.strip() for c in s.split(",")]
        if ln == 1 and p[0].lower() == "x0":
            continue
        _check(len(p) in (7, 8, 9),
               f"[bottom_seepage] CSV ligne {ln} : 7, 8 ou 9 colonnes "
               "attendues (x0,x1,state,law,k,phi,e[,cd][,h_below])")
        try:
            x0, x1, kk, ph, ee = (float(p[0]), float(p[1]),
                                  float(p[4]), float(p[5]), float(p[6]))
            cd_ = float(p[7]) if len(p) >= 8 else 1.0
            hb_ = float(p[8]) if len(p) == 9 else 0.0
        except ValueError:
            _check(False, f"[bottom_seepage] CSV ligne {ln} : "
                   "x0,x1,k,phi,e,cd,h_below doivent etre numeriques")
        st, lw = p[2], p[3]
        _check(st in ("impermeable", "porous", "open"),
               f"[bottom_seepage] CSV ligne {ln} : state {st!r} invalide")
        _check(lw == "" or lw in PORAL_LAWS,
               f"[bottom_seepage] CSV ligne {ln} : law {lw!r} "
               f"hors registre {sorted(PORAL_LAWS)}")
        if segs:
            _check(x0 >= segs[-1][1],
                   f"[bottom_seepage] CSV ligne {ln} : segments "
                   "non tries ou chevauchants")
        segs.append((x0, x1, st, lw, kk, ph, ee, cd_, hb_))
    return _seepage_resolve(segs, law_porous, law_open)

def _seepage_resolve(raw, law_porous, law_open):
    """Validation physique + resolution des lois par segment :
    '' -> defaut de l'etat ; impermeable -> 'none' force."""
    out = []
    for i, (x0, x1, st, lw, kk, ph, ee, cd_, hb_) in enumerate(raw):
        _check(x0 < x1, f"[bottom_seepage] segment {i} : x0 < x1 requis")
        if st == "impermeable":
            _check(lw == "", f"[bottom_seepage] segment {i} : impermeable "
                   "n'accepte pas de law")
            lw = "none"
        else:
            _check(lw != "none", f"[bottom_seepage] segment {i} : law "
                   "'none' = impermeable ; utilisez l'etat impermeable")
            if lw == "":
                lw = law_porous if st == "porous" else law_open
        if st == "porous":
            _check(kk > 0, f"[bottom_seepage] segment {i} (porous) : "
                   "k > 0 requis")
            _check(ee > 0, f"[bottom_seepage] segment {i} (porous) : "
                   "e > 0 requis")
        _check(cd_ >= 0, f"[bottom_seepage] segment {i} : cd >= 0 requis")
        _check(hb_ >= 0, f"[bottom_seepage] segment {i} : "
               "h_below >= 0 requis (charge sous l'interface)")
        if lw in ("torricelli_weisbach", "torricelli_bouchette"):
            _check(cd_ > 0, f"[bottom_seepage] segment {i} "
                   f"({lw}) : cd > 0 requis")
        out.append((x0, x1, st, lw, kk, ph, ee, cd_, hb_))
    return out

def _validate_seepage(cfg):
    """Section OPTIONNELLE [bottom_seepage]. Absente = impermeable
    partout, comportement historique bit a bit. Presente : soit
    file (CSV), soit states + x_bounds (listes par segment)."""
    sp = cfg["bottom_seepage"]
    _check(isinstance(sp, dict), "[bottom_seepage] : table attendue")
    _ALLOWED = ("file", "states", "x_bounds", "k", "phi", "e", "cd",
                "h_below", "l_fric", "v_tank", "law", "law_porous",
                "law_open")
    extra = [kk for kk in sp if kk not in _ALLOWED]
    _check(not extra, f"[bottom_seepage] cles inconnues : {extra} "
           f"(autorisees : {sorted(_ALLOWED)})")
    law_porous = sp.get("law_porous", "darcy")
    law_open = sp.get("law_open", "torricelli")
    for kk in ("law_porous", "law_open"):
        _check(isinstance(sp.get(kk, ""), str),
               f"[bottom_seepage] {kk} : str attendu")
        _check(sp.get(kk, "darcy" if kk == "law_porous" else "torricelli")
               in PORAL_LAWS and sp.get(kk) != "none",
               f"[bottom_seepage] {kk} : loi hors registre "
               f"(autorisees : {sorted(k2 for k2 in PORAL_LAWS if k2 != 'none')})")
    if "file" in sp:
        _check(isinstance(sp["file"], str) and bool(sp["file"].strip()),
               "[bottom_seepage] file : chemin non vide attendu")
        _check("states" not in sp and "x_bounds" not in sp,
               "[bottom_seepage] file et states/x_bounds sont exclusifs")
        _check(os.path.isfile(sp["file"]),
               f"[bottom_seepage] fichier introuvable : {sp['file']!r}")
        SEEPAGE_RAW["segments"] = _seepage_csv_segments(
            sp["file"], (law_porous, law_open))
        # (V0.2.2) pas de colonne l_fric en CSV : defaut dx au moment
        # de la rasterisation pour tout segment torricelli_bouchette.
        SEEPAGE_RAW["l_fric"] = [0.0] * len(SEEPAGE_RAW["segments"])
        return
    _check("states" in sp and "x_bounds" in sp,
           "[bottom_seepage] states + x_bounds requis (ou file)")
    states, xb = sp["states"], sp["x_bounds"]
    _check(isinstance(states, list)
           and all(isinstance(s, str) for s in states),
           "[bottom_seepage] states : liste de str attendue")
    _check(isinstance(xb, list) and len(xb) >= 2
           and all(_type_ok(v, float) for v in xb),
           "[bottom_seepage] x_bounds : liste de floats attendue")
    _check(len(states) == len(xb) - 1,
           f"[bottom_seepage] states ({len(states)}) doit avoir "
           f"len(x_bounds) - 1 = {len(xb) - 1} elements")
    _check(all(xb[i] < xb[i + 1] for i in range(len(xb) - 1)),
           "[bottom_seepage] x_bounds strictement croissantes requis")
    nseg = len(states)
    def _arr(key, default):
        v = sp.get(key, None)
        if v is None:
            return [default] * nseg
        _check(isinstance(v, list) and len(v) == nseg,
               f"[bottom_seepage] {key} : liste de longueur {nseg} attendue")
        _check(all(_type_ok(f, float) and f >= 0 for f in v),
               f"[bottom_seepage] {key} : floats >= 0 attendus")
        return v
    kk_, ph_, ee_ = _arr("k", 0.0), _arr("phi", 0.0), _arr("e", 0.0)
    cd_ = _arr("cd", 1.0)
    hb_ = _arr("h_below", 0.0)
    lw_ = sp.get("law", None)
    if lw_ is None:
        lw_ = [""] * nseg
    else:
        _check(isinstance(lw_, list) and len(lw_) == nseg,
               f"[bottom_seepage] law : liste de longueur {nseg} attendue")
        _check(all(isinstance(v, str) and (v == "" or v in PORAL_LAWS)
                   for v in lw_),
               f"[bottom_seepage] law : '' ou nom du registre "
               f"{sorted(PORAL_LAWS)} attendu")
    raw = list(zip(xb[:-1], xb[1:], states, lw_, kk_, ph_, ee_, cd_, hb_))
    SEEPAGE_RAW["segments"] = _seepage_resolve(raw, law_porous, law_open)
    # (V0.2.2) l_fric PAR SEGMENT (torricelli_bouchette uniquement) :
    # 0.0 = defaut (dx, resolu au moment du sha). Une valeur > 0 sur
    # un segment non torricelli_bouchette est REFUSEE (strict) ; on
    # stocke la valeur RESOLUE pour le canon (meme physique = meme sha,
    # convention V0.1.44 : l_fric absent vs l_fric = dx -> meme sha).
    _lf_in = _arr("l_fric", 0.0)
    _dx_cfg = float(cfg["domain"]["dx"])
    _lf_res = []
    for _i, (_seg, _lfv) in enumerate(zip(SEEPAGE_RAW["segments"], _lf_in)):
        if _seg[3] == "torricelli_bouchette":
            _lf_res.append(_lfv if _lfv > 0.0 else _dx_cfg)
        else:
            _check(_lfv == 0.0,
                   f"[bottom_seepage] l_fric[{_i}] sans objet : seul un "
                   "segment torricelli_bouchette porte une l_fric")
            _lf_res.append(0.0)
    SEEPAGE_RAW["l_fric"] = _lf_res
    # (V0.2.3/V0.2.6) TANK PAR SEGMENT : v_tank = capacite de
    # stockage TOTALE du tank, en M³ (volume fixe, pas une unite par
    # metre). Le modele 1D vit par metre de largeur : la conversion
    # se fait par la LARGEUR TRANSVERSALE DU DOMAINE [domain] width
    # (m, defaut 1.0), capacite interne = v_tank / width. Le volume
    # passe par l'interface s'y accumule ; tank PLEIN -> fond RIGIDE
    # (w = 0 dans les deux sens, ni accepter ni restituer). La loi
    # de membrane (darcy / torricelli / torricelli_bouchette) tourne
    # en CHUTE LIBRE (hb = 0 : le niveau dans le tank ne compte pas,
    # l'orifice est au plafond - plein = submerge = ferme). Tous les
    # affichages (banner, notifications, SUMMARY) sont en m³.
    _vc_in = _arr("v_tank", 0.0)
    _vc_res = []
    for _i, (_seg, _vcv) in enumerate(zip(SEEPAGE_RAW["segments"], _vc_in)):
        if _vcv > 0.0:
            _check(_seg[2] == "open",
                   f"[bottom_seepage] v_tank[{_i}] > 0 exige un segment "
                   "open (le tank vit sous des mailles ouvertes)")
            _check(_seg[3] in PORAL_LAWS and _seg[3] != "none",
                   f"[bottom_seepage] v_tank[{_i}] exige une loi de "
                   f"membrane ({sorted(set(PORAL_LAWS) - {'none'})})")
            _check(_seg[8] == 0.0,
                   f"[bottom_seepage] v_tank[{_i}] et h_below[{_i}] "
                   "incompatibles : le tank EST le dessous (chute libre, "
                   "hb = 0 ; plein = ferme)")
        _vc_res.append(float(_vcv))
    SEEPAGE_RAW["v_tank"] = _vc_res

# (V0.2.0) VALIDATION [subsurface] : stricte, cles inconnues refusees.
# Appelee APRES _validate_seepage (les segments doivent etre resolus :
# le couplage est indique PAR SEGMENT et C_robin = k/e vient du TOML).
def _validate_subsurface(cfg):
    sb = cfg["subsurface"]
    _check(isinstance(sb, dict), "[subsurface] : table attendue")
    _allowed = {"b", "J", "K", "coupling", "psi_left", "psi_right",
                "psi_init", "bottom", "h_deep", "tol", "maxiter", "every",
    # (V0.2.11) NAPPE LIBRE (phase 1, statique) : wt_init = altitude
    # PLATE de la surface de nappe z_wt ; wt_profile = chemin CSV
    # (x_m, z_wt) PRIORITAIRE sur wt_init, interpole par colonne.
    # Cellules au-dessus de z_wt = zone vadose SECHE : exclues du
    # solveur, Dirichlet psi = z_wt a la face de nappe, colonnes
    # emergees DECOUPLEES du lit (fini l'artefact nappe a z_b).
                "wt_init", "wt_profile"}
    extra = [k for k in sb if k not in _allowed]
    _check(not extra, f"[subsurface] cles inconnues : {extra} "
           f"(autorisees : {sorted(_allowed)})")
    for _rk, _rt in (("b", float), ("J", int), ("K", float)):
        _check(_rk in sb, f"[subsurface] {_rk} requis")
        _check(_type_ok(sb[_rk], _rt),
               f"[subsurface] {_rk} : type attendu {_rt.__name__}")
        _check(sb[_rk] > 0, f"[subsurface] {_rk} > 0 requis")
    _check(SEEPAGE_RAW["segments"] is not None,
           "[subsurface] requiert la section [bottom_seepage]")
    _segs = SEEPAGE_RAW["segments"]
    _check(any(s[2] == "porous" for s in _segs),
           "[subsurface] requiert au moins un segment porous "
           "dans [bottom_seepage] (seuls ces segments sont couples)")
    nseg = len(_segs)
    _cou = sb.get("coupling", None)
    if _cou is None:
        _cou = ["robin"] * nseg
    else:
        _check(isinstance(_cou, list) and len(_cou) == nseg
               and all(isinstance(c, str)
                       and c in ("", "dirichlet", "robin") for c in _cou),
               f"[subsurface] coupling : liste de longueur {nseg}, "
               "valeurs '' | 'dirichlet' | 'robin' attendues")
        _cou = [c or "robin" for c in _cou]
    for _i, _s in enumerate(_segs):
        if _s[2] == "porous" and _cou[_i] == "robin":
            _check(_s[4] > 0 and _s[6] > 0,
                   f"[subsurface] coupling robin exige k > 0 et e > 0 "
                   f"sur le segment porous #{_i} (C = k/e)")
    _bottom = sb.get("bottom", "closed")
    _check(_bottom in ("closed", "open"),
           "[subsurface] bottom : 'closed' | 'open' attendu")
    _hdeep = sb.get("h_deep", None)
    if _bottom == "open":
        _check(_hdeep is not None and _type_ok(_hdeep, float) and _hdeep >= 0,
               "[subsurface] h_deep >= 0 requis quand bottom = 'open'")
        _hdeep = float(_hdeep)
    _pl = sb.get("psi_left", None)
    _pr = sb.get("psi_right", None)
    for _pn, _pv in (("psi_left", _pl), ("psi_right", _pr)):
        if _pv is not None:
            _check(_type_ok(_pv, float),
                   f"[subsurface] {_pn} : float (charge imposee) attendu")
    _pi = sb.get("psi_init", None)
    if _pi is not None:
        _check(_type_ok(_pi, float),
               "[subsurface] psi_init : float (charge initiale uniforme) "
               "attendu ; sinon defaut = surface (nappe affleurante)")
    _tol = sb.get("tol", 1e-8)
    _check(_type_ok(_tol, float) and _tol > 0,
           "[subsurface] tol > 0 attendu (relatif, CG)")
    _maxit = sb.get("maxiter", 20000)
    _check(_type_ok(_maxit, int) and _maxit > 0,
           "[subsurface] maxiter > 0 attendu")
    _every = sb.get("every", 1)
    _check(_type_ok(_every, int) and _every > 0,
           "[subsurface] every > 0 attendu (pas entre 2 solves)")
    _wti = sb.get("wt_init", None)
    if _wti is not None:
        _check(_type_ok(_wti, float),
               "[subsurface] wt_init : float attendu "
               "(altitude de la nappe [m])")
    _wtp = sb.get("wt_profile", None)
    _wt_file = None
    _wt_sha = None
    if _wtp is not None:
        _check(isinstance(_wtp, str) and len(_wtp) > 0,
               "[subsurface] wt_profile : chemin CSV (x, z_wt) attendu")
        _idd = str(cfg.get("general", {}).get("inputs_dir", "."))
        _wt_file = os.path.join(_idd, _wtp)
        _check(os.path.isfile(_wt_file),
               f"[subsurface] wt_profile introuvable : {_wt_file!r}")
        with open(_wt_file, "rb") as _fh:
            _wt_sha = hashlib.sha256(_fh.read()).hexdigest()
    # CANON SHA : meme physique = meme sha (convention V0.1.44).
    # maxiter exclu (critere d arret purement numerique) ; tol et
    # every INCLUS (ils changent la trajectoire resolue).
    SUBSURFACE_RAW.update({
        "active": True,
        "canon": {"b": float(sb["b"]), "J": int(sb["J"]),
                  "K": float(sb["K"]), "coupling": _cou,
                  "psi_left": None if _pl is None else float(_pl),
                  "psi_right": None if _pr is None else float(_pr),
                  "psi_init": None if _pi is None else float(_pi),
                  "bottom": _bottom, "h_deep": _hdeep,
                  "tol": float(_tol), "every": int(_every),
                  # (V0.2.11) nappe : wt_init PLATE ou wt_profile
                  # (le CSV entre au canon par le SHA DE SES OCTETS,
                  # pas par son chemin - convention bed/seepage).
                  # UNIQUESMENT SI PRESENTES : les configs sans nappe
                  # gardent leur canon (et leur sha) inchanges.
                  **({"wt_init": (None if _wti is None
                                  else float(_wti)),
                      "wt_profile_sha": _wt_sha}
                     if (_wti is not None or _wt_sha is not None)
                     else {})},
        "maxiter": int(_maxit),
        "wt_file": _wt_file})

def load_config(path):
    """Parse + validation STRICTE du TOML : aucune cle inconnue
    toleree, aucune section manquante acceptee, types verifies."""
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    missing = [s for s in _SCHEMA if s not in cfg]
    _check(not missing, f"sections manquantes : {missing}")
    # (V0.1.36) Convention SHA : seule la cle racine "name" (identite
    # du run) vit hors section ; la section OPTIONNELLE [general]
    # regroupe tout ce qui ne doit PAS modifier le sha (metadonnees
    # de presentation et de STOCKAGE). Rien d'autre n'est tolere au
    # niveau racine.
    _ROOT_KEYS = ("name",)
    unknown = [s for s in cfg if s not in _SCHEMA
               and s not in _ROOT_KEYS and s != "general"
               and s != "bottom_seepage" and s != "subsurface"]
    _check(not unknown,
           f"sections inconnues : {unknown} "
           f"(autorisees : {sorted(list(_SCHEMA) + list(_ROOT_KEYS))} "
           f"+ [general])")
    # [general] : hors SHA par convention. description (V0.1.34) y
    # demenage depuis la racine ; inputs_dir (V0.1.36) est la racine
    # des fichiers d'entree (fond, etc.) : Frédéric pointe son
    # stockage local, un autre utilisateur remappe le sien SANS que
    # la physique ni le sha ne bougent.
    _GENERAL_KEYS = {"description": str, "inputs_dir": str}
    if "general" in cfg:
        _check(isinstance(cfg["general"], dict),
               "[general] : table attendue")
        extra_g = [k for k in cfg["general"] if k not in _GENERAL_KEYS]
        _check(not extra_g,
               f"[general] cles inconnues : {extra_g} "
               f"(autorisees : {sorted(_GENERAL_KEYS)})")
        for _gk, _gtyp in _GENERAL_KEYS.items():
            if _gk in cfg["general"]:
                _check(_type_ok(cfg["general"][_gk], _gtyp),
                       f"[general] {_gk} : type attendu "
                       f"{_gtyp.__name__}, "
                       f"lu {type(cfg['general'][_gk]).__name__}")
    # Resolution des chemins d'entree : chaque "file" du fond est
    # rebase sur inputs_dir (defaut ".") AVANT la validation isfile
    # et AVANT tout usage ; un chemin absolu reste inchange
    # (os.path.join). La cle RESOLUE remplace l'originale dans cfg,
    # mais elle ne participe jamais au sha (voir bloc RUN_SHA).
    _inputs_dir = str(cfg.get("general", {}).get("inputs_dir", "."))
    def _resolve_bed_paths(spec):
        if not isinstance(spec, dict):
            return
        params = spec.get("params")
        if isinstance(params, dict) and "file" in params:
            params["file"] = os.path.join(_inputs_dir, params["file"])
        for el in spec.get("elements", None) or []:
            _resolve_bed_paths(el)
    _resolve_bed_paths(cfg["bed"])
    # (V0.1.43) chemin du CSV de seepage : meme regle que le fond
    # (rebase sur inputs_dir, hors sha).
    if isinstance(cfg.get("bottom_seepage"), dict) \
            and "file" in cfg["bottom_seepage"]:
        cfg["bottom_seepage"]["file"] = os.path.join(
            _inputs_dir, cfg["bottom_seepage"]["file"])
    for sect, keys in _SCHEMA.items():
        if sect == "bed" and cfg["bed"].get("name") == "compose":
            keys = {"name": str, "elements": list}   # mini-langage : somme
        opt = _OPTIONAL_KEYS.get(sect, {})
        extra = [k for k in cfg[sect] if k not in keys and k not in opt]
        _check(not extra,
               f"[{sect}] cles inconnues : {extra} "
               f"(autorisees : {sorted(list(keys) + list(opt))})")
        absent = [k for k in keys if k not in cfg[sect]]
        _check(not absent, f"[{sect}] cles manquantes : {absent}")
        for k, typ in dict(keys, **opt).items():
            if k in cfg[sect]:
                _check(_type_ok(cfg[sect][k], typ),
                       f"[{sect}] {k} : type attendu {typ.__name__}, "
                       f"lu {type(cfg[sect][k]).__name__}")
    # controles de coherence
    d = cfg["domain"]
    for k in ("L", "dx", "dt", "T"):
        _check(d[k] > 0, f"[domain] {k} doit etre > 0")
    # (V0.2.6) largeur transversale : positive si presente
    _check(d.get("width", 1.0) > 0, "[domain] width doit etre > 0")
    tr = cfg["trackers"]
    for k in ("n_exclude", "w_speed"):
        _check(tr[k] >= 1, f"[trackers] {k} doit etre >= 1")
    _check(cfg["runup"]["swing_bins"] >= 2,
           "[runup] swing_bins doit etre >= 2")
    wm = cfg["wavemaker"]
    _check(wm["type"] in ("sin", "gauss", "off", "jonswap-original"),
           f"[wavemaker] type invalide : {wm['type']!r} "
           "(sin | gauss | off | jonswap-original)")
    _check(wm["mode"] in ("sommerfeld", "paddle", "signal"),
           f"[wavemaker] mode invalide : {wm['mode']!r} "
           "(sommerfeld | paddle | signal)")
    _check(wm["tend"] > wm["t0"], "[wavemaker] tend doit etre > t0")
    # (V0.2.8) parametres EXPLICITES PAR TYPE : aucun nom surcharge.
    # sin/gauss/off exigent amp/period/sigma ; jonswap-original
    # exige hs/tp et REFUSE amp/period/sigma. Les cles hs/tp/gamma/
    # n_comp/seed sont refusees hors jonswap-original.
    if wm["type"] == "jonswap-original":
        for _pk, _lbl in (("hs", "hauteur significative"),
                          ("tp", "periode de pic")):
            _check(wm.get(_pk) is not None,
                   f"[wavemaker] {_pk} requis quand type = "
                   f"jonswap-original ({_lbl}, m ou s)")
            _check(_type_ok(wm[_pk], float) and wm[_pk] > 0,
                   f"[wavemaker] {_pk} > 0 attendu ({_lbl})")
        for _fk in ("amp", "period", "sigma"):
            _check(wm.get(_fk) is None,
                   f"[wavemaker] {_fk} refuse avec jonswap-original : "
                   "le spectre se parametre par hs/tp "
                   "(gamma/n_comp/seed optionnels)")
        _gam = wm.get("gamma", 3.3)
        _nc = wm.get("n_comp", 50)
        _sd = wm.get("seed", 0)
        _check(_type_ok(_gam, float) and _gam > 1.0,
               "[wavemaker] gamma > 1 attendu (facteur de pic JONSWAP)")
        _check(_type_ok(_nc, int) and _nc >= 2,
               "[wavemaker] n_comp >= 2 attendu (composantes harmoniques)")
        _check(_type_ok(_sd, int) and _sd >= 0,
               "[wavemaker] seed >= 0 attendu (graine des phases)")
    else:
        for _rk in ("amp", "period", "sigma"):
            _check(wm.get(_rk) is not None,
                   f"[wavemaker] {_rk} requis quand type = {wm['type']!r}")
        _check(_type_ok(wm["amp"], float) and wm["amp"] > 0,
               "[wavemaker] amp doit etre > 0")
        _check(_type_ok(wm["period"], float) and wm["period"] > 0,
               "[wavemaker] period doit etre > 0")
        for _fk in ("hs", "tp", "gamma", "n_comp", "seed"):
            _check(wm.get(_fk) is None,
                   f"[wavemaker] {_fk} refuse avec type {wm['type']!r} "
                   "(reserve a jonswap-original)")
    # (V0.1.45) IC dambreak : ses trois cles sont requises (le
    # caracterere optionnel vise les AUTRES IC, eta_rest style).
    if cfg["conditions"]["IC"] == "dambreak":
        for _dk in ("dam_height", "dam_x0", "dam_w"):
            _dv = cfg["conditions"].get(_dk)
            _check(_dv is not None and _dv > 0,
                   f"[conditions] {_dk} > 0 requis quand IC = dambreak")
        _check(cfg["conditions"].get("eta_rest") is not None,
               "[conditions] eta_rest requis quand IC = dambreak "
               "(surface de repos sur laquelle le reservoir est pose)")
    _validate_bed(cfg["bed"])
    # (V0.1.43) section optionnelle : presente -> validee + segments resolus
    if "bottom_seepage" in cfg:
        _validate_seepage(cfg)
    # (V0.2.0) section optionnelle : aquifere Darcy couple, APRES le
    # seepage (le couplage reference les segments resolus ci-dessus)
    if "subsurface" in cfg:
        _validate_subsurface(cfg)
    # nom du run : cle 'name', sinon nom du fichier sans extension
    name = cfg.get("name")
    if name is None:
        name = os.path.splitext(os.path.basename(path))[0]
    else:
        _check(isinstance(name, str) and bool(name.strip()),
               "[name] doit etre une chaine non vide "
               "(sinon supprimez la cle : nom du fichier)")
    return cfg, str(name)

if len(sys.argv) < 2:
    _avail = ""
    if os.path.isdir("runs"):
        _files = sorted(f for f in os.listdir("runs")
                        if f.endswith(".toml"))
        if _files:
            _avail = "\nruns disponibles :\n  " + "\n  ".join(_files)
    raise SystemExit("usage : python st-venant_1D_fifth_guess.py "
                     "runs/<run>.toml" + _avail)
CONFIG_PATH = sys.argv[1]
if not os.path.isfile(CONFIG_PATH):
    raise SystemExit(f"[CONFIG] fichier introuvable : {CONFIG_PATH}")
try:
    cfg, RUN_NAME = load_config(CONFIG_PATH)
except tomllib.TOMLDecodeError as exc:
    raise SystemExit(f"[CONFIG] {CONFIG_PATH} : erreur de syntaxe "
                     f"TOML : {exc}")
except ConfigError as exc:
    raise SystemExit(f"[CONFIG] {CONFIG_PATH} : {exc}")

# (V0.1.34, deplacee en [general] en V0.1.36) Description du run :
# OPTIONNELLE, plus verbeuse que le titre. Les retours a la ligne
# saisis dans le TOML ne sont PAS significatifs : tous les blancs
# (y compris les retours forces de l'editeur) deviennent un seul
# espace ; le rendu re-coupe ensuite a 80 colonnes. Hors SHA
# (convention [general]).
RUN_DESCRIPTION = " ".join(str(cfg.get("general", {})
                               .get("description", "")).split())
# (V0.1.35/V0.1.36) sha "PHYSIQUE", plus un sha de fichier.
# AVANT : sha256 des octets du TOML -> la moindre retouche de la
# description (ou du chemin du fichier de fond) changeait l'empreinte,
# alors que le contenu du fond, lui, n'etait PAS couvert (fausse
# similarite possible). MAINTENANT : empreinte = sections normalisees
# (cles triees), SANS la cle racine name, SANS TOUTE la section
# [general] (convention : presentation + stockage, hors sha) et
# SANS AUCUN chemin de fichier de fond (points ou compose - seul le
# CONTENU compte) + octets de tous les fichiers de fond. Deux runs
# ont le meme sha ssi meme physique, quel que soit le texte de la
# description ou l'emplacement des inputs.
def _bed_files_in(spec):
    """Chemins de tous les fichiers de fond (points + compose)."""
    _fpaths = []
    _params = spec.get("params", {}) if isinstance(spec, dict) else {}
    if isinstance(_params, dict) and "file" in _params:
        _fpaths.append(_params["file"])
    for _el in (spec.get("elements", None) or []) if isinstance(spec, dict) else []:
        _fpaths.extend(_bed_files_in(_el))
    return _fpaths

def _bed_spec_nopath(spec):
    """Copie du fond SANS aucune cle "file" (chemins hors sha)."""
    if isinstance(spec, dict):
        return {k: _bed_spec_nopath(v) for k, v in spec.items()
                if k != "file"}
    if isinstance(spec, list):
        return [_bed_spec_nopath(v) for v in spec]
    return spec

_cfg_phys = {k: v for k, v in cfg.items()
             if k not in ("name", "general")}
# (V0.2.6) CONVENTION SHA WIDTH : meme physique = meme sha — la
# largeur transversale ne change AUCUNE trajectoire (le modele vit
# par metre) ; elle quitte le canon tant qu'elle vaut le defaut 1.0
# et n'y revient (canon explicite) que si elle differe.
_cfg_phys_dom_w = None
if isinstance(_cfg_phys.get("domain"), dict):
    # COPIE defensive : le dict de section est PARTAGE avec cfg ;
    # un pop direct muterait cfg["domain"] et WIDTH (lu plus bas,
    # apres le sha) ne verrait jamais la valeur.
    _dom_copy = dict(_cfg_phys["domain"])
    _cfg_phys_dom_w = _dom_copy.pop("width", 1.0)
    _cfg_phys["domain"] = _dom_copy
if _cfg_phys_dom_w is not None and float(_cfg_phys_dom_w) != 1.0:
    pass  # (inutile : le canon width est ecrit plus bas, au bon endroit)
if isinstance(_cfg_phys.get("bed"), dict):
    _cfg_phys["bed"] = _bed_spec_nopath(_cfg_phys["bed"])
# (V0.1.44) CONVENTION SHA SEEPAGE : la section n'y participe PAS
# telle quelle ; le sha porte sur les SEGMENTS CANONIQUES resolus
# (x0, x1, state, law, k, phi, e, cd apres resolution des defauts).
# Meme physique = meme sha, quel que soit le canal (listes TOML ou
# CSV), le formattage (1.0 vs 1.00), ou l'entete du CSV.
_cfg_phys.pop("bottom_seepage", None)
_sha_h = hashlib.sha256()
_sha_h.update(json.dumps(_cfg_phys, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8"))
for _bf in _bed_files_in(cfg.get("bed", {})):
    with open(_bf, "rb") as _fh:
        _sha_h.update(_fh.read())
# (V0.1.44) octets du CSV remplaces par le sha canonique ci-dessus.
if SEEPAGE_RAW["segments"]:
    _sha_h.update(json.dumps(
        [[s[0], s[1], s[2], s[3],
          float(s[4]), float(s[5]), float(s[6]), float(s[7]), float(s[8])]
         for s in SEEPAGE_RAW["segments"]],
        separators=(",", ":"), default=str).encode("utf-8"))
# (V0.2.2) CANON TORRICELLI-BOUCHETTE : l_fric participe au sha
# UNIQUEMENT si au moins un segment porte la loi (liste RESOLUE,
# 0.0 = segment hors tb) -> shas des configs sans tb INCHANGES.
if SEEPAGE_RAW["segments"] is not None and any(
        s[3] == "torricelli_bouchette" for s in SEEPAGE_RAW["segments"]):
    _sha_h.update(json.dumps(SEEPAGE_RAW["l_fric"],
                             separators=(",", ":")).encode("utf-8"))
# (V0.2.3/V0.2.6) CANON TANK : v_tank (m³ TOTAUX) participe au sha
# UNIQUEMENT si au moins un tank est declare -> shas des configs sans
# tank INCHANGES (convention V0.1.44).
if SEEPAGE_RAW["segments"] is not None and any(
        _v > 0.0 for _v in SEEPAGE_RAW["v_tank"]):
    _sha_h.update(json.dumps(SEEPAGE_RAW["v_tank"],
                             separators=(",", ":")).encode("utf-8"))
# (V0.2.6) ... et la largeur transversale ne revient dans le canon
# QUE si elle differe du defaut 1.0 (capacite interne = v_tank/width :
# un width non standard change la physique DES le moment qu'un tank
# existe ; sans tank, elle ne change rien a rien).
if _cfg_phys_dom_w is not None and float(_cfg_phys_dom_w) != 1.0:
    _sha_h.update(json.dumps({"width": float(_cfg_phys_dom_w)},
                             separators=(",", ":")).encode("utf-8"))
# (V0.2.0) CANON SUBSURFACE : la section [subsurface] ne participe au
# sha QUE via son canon RESOLU (defauts appliques), et seulement si
# active : les configs sans aquifere gardent leur sha V0.1.x intact.
_cfg_phys.pop("subsurface", None)
if SUBSURFACE_RAW["active"]:
    _sha_h.update(json.dumps(SUBSURFACE_RAW["canon"],
                             sort_keys=True, separators=(",", ":"),
                             default=str).encode("utf-8"))
RUN_SHA = _sha_h.hexdigest()[:8]

# Model output directory : un sous-repertoire PAR RUN
def _norm_outdir(path):
    p = path.strip()
    while p.startswith("./"):
        p = p[2:]
    p = p.strip("/").strip()
    return p if p else "."

OUTPUT_PATH = _norm_outdir("./output-" + VERSION_CODE + "/" + RUN_NAME)
os.makedirs(OUTPUT_PATH, exist_ok=True)
shutil.copyfile(CONFIG_PATH,
               os.path.join(OUTPUT_PATH, os.path.basename(CONFIG_PATH)))

# JOURNAL "_review" (V0.1.27, semantique V0.1.31) : RAPPORT FINAL PROPRE.
# La console affiche des lignes de progression ([RUN], [FIG], [autosize],
# [MOV]) qui ne doivent PAS polluer le review : elles ecrivent
# directement dans sys.stdout._stream (contourne le tee). Le review
# garde : banniere + MODEL FEATURES (affiches au demarrage), synthese
# flash, SUMMARY, SHORE DYNAMICS, OUTPUT PRODUCTS, TIMING.
# Implémentation : stdout redirigé via un "tee" (chaque print va sur la
# console ET dans le fichier). Flush à chaque écriture : si le run crashe en cours de
# route (p.ex. exception CFL), le fichier contient tout ce qui a été
# affiché jusque-là — c'est justement le plus utile pour un post-mortem.
_REVIEW_PATH = os.path.join(OUTPUT_PATH,
                            f"SW_1D_SOLO_{VERSION_CODE}_review.log")
_REVIEW_FILE = open(_REVIEW_PATH, "w", encoding="utf-8")

class _Tee:
    """Tee : écrit sur le flux console d'origine ET dans le review."""
    def __init__(self, stream):
        self._stream = stream
    def write(self, data):
        self._stream.write(data)
        _REVIEW_FILE.write(data)
        _REVIEW_FILE.flush()
        return len(data)
    def flush(self):
        self._stream.flush()
        _REVIEW_FILE.flush()
    def __getattr__(self, name):        # isatty(), encoding, etc.
        return getattr(self._stream, name)

sys.stdout = _Tee(sys.stdout)

# ---- Affectation des variables globales (noms inchangés en aval) -----
# La physique, le post-traitement et les figures lisent ci-dessous les
# MEMES noms de variables qu'avant le refactoring : seules les valeurs
# d'origine changent (TOML au lieu du bloc de config en dur).
g = cfg["physics"]["g"]
n = cfg["physics"]["n"]
L = cfg["domain"]["L"]
# (V0.2.6) largeur transversale (m, defaut 1.0) : conversion des cles
# en VOLUME TOTAL (v_tank, m³) vers les unites internes par metre.
WIDTH = float(cfg["domain"].get("width", 1.0))
dx = cfg["domain"]["dx"]
dt = cfg["domain"]["dt"]
T = cfg["domain"]["T"]
Nx = int(L / dx) + 1
Nt = int(T / dt) + 1
x = np.linspace(0, L, Nx)
t = np.linspace(0, T, Nt)
try:
    z_b = build_bed(x, cfg["bed"])
except ConfigError as exc:
    raise SystemExit(f"[CONFIG] {CONFIG_PATH} : {exc}")

IC_NAME       = cfg["conditions"]["IC"]
# (V0.1.37) Still water level : cote z de la surface libre au
# repos. CLE OPTIONNELLE ; absente -> None -> chaque CI retombe
# sur son comportement historique. Les CI au repos le lisent :
# uniform_depth -> h = max(eta_rest - z_b, 0) ; lake_at_rest ->
# eta_const = eta_rest (ligne de rivage la ou z_b = eta_rest).
ETA_REST      = cfg["conditions"].get("eta_rest", None)
# (V0.1.45) parametres de l'IC dambreak (cles optionnelles)
DAM_HEIGHT    = cfg["conditions"].get("dam_height", None)
DAM_X0        = cfg["conditions"].get("dam_x0", None)
DAM_W         = cfg["conditions"].get("dam_w", None)
BC_LEFT_NAME  = cfg["conditions"]["left"]
BC_RIGHT_NAME = cfg["conditions"]["right"]

# Wave-maker : section [wavemaker] TOUJOURS presente (config complete),
# UTILISEE seulement si left = "wavemaker".
WAVEMAKER_TYPE   = cfg["wavemaker"]["type"]
# (V0.2.8) amp/period/sigma : parametres de sin/gauss/off UNIQUEMENT
# (None avec jonswap-original, qui vit sur hs/tp/gamma/n_comp/seed).
WAVEMAKER_AMP    = cfg["wavemaker"].get("amp", None)
WAVEMAKER_PERIOD = cfg["wavemaker"].get("period", None)
WAVEMAKER_SIGMA  = cfg["wavemaker"].get("sigma", None)
WAVEMAKER_T0     = cfg["wavemaker"]["t0"]
WAVEMAKER_TEND   = cfg["wavemaker"]["tend"]
WAVEMAKER_MODE   = cfg["wavemaker"]["mode"]

# (V0.2.8) type "jonswap-original" : discretisation DETERMINISTE du
# spectre JONSWAP original (Hasselmann et al. 1973) en n_comp
# harmoniques. Semantique EXPLICITE (pas de surcharge) : hs =
# hauteur significative (m), tp = periode de pic (s), gamma =
# facteur de pic (defaut 3.3), sigma_a/sigma_b = 0.07/0.09
# (fixes, papier original).
# Bande [fp/3, 3*fp] : > 99 % de l'energie (queue f^-5). Phases
# uniformes sur [0, 2*pi) via numpy Generator(seed) : meme graine =
# meme mer, bit a bit (reproductibilite = convention sha).
# NORMALISATION : alpha ajuste pour que m0 = (Hs/4)^2 (convention
# Hs = 4*sqrt(m0)), PUIS les amplitudes discretes a_i sont
# renormalisees pour que 0.5*sum(a_i^2) = m0 EXACTEMENT -> le Hs
# effectivement injecte vaut hs, independamment de n_comp.
JONSWAP_COMPONENTS = None
if WAVEMAKER_TYPE == "jonswap-original":
    _js_gamma = cfg["wavemaker"].get("gamma", 3.3)
    _js_ncomp = int(cfg["wavemaker"].get("n_comp", 50))
    _js_seed = int(cfg["wavemaker"].get("seed", 0))
    _js_fp = 1.0 / cfg["wavemaker"]["tp"]
    _f_lo, _f_hi = _js_fp / 3.0, 3.0 * _js_fp
    _f = np.linspace(_f_lo, _f_hi, _js_ncomp)
    _df = _f[1] - _f[0]
    _sigma_f = np.where(_f <= _js_fp, 0.07, 0.09)
    _r = np.exp(-((_f - _js_fp) ** 2)
                / (2.0 * (_sigma_f * _js_fp) ** 2))
    # spectre a alpha = 1 : S(f) = g^2 (2pi)^-4 f^-5 e^(-1.25 (fp/f)^4) gamma^r
    _S1 = (g ** 2) * ((2.0 * np.pi) ** -4) * (_f ** -5) \
        * np.exp(-1.25 * (_js_fp / _f) ** 4) * (_js_gamma ** _r)
    _m0_1 = float(np.sum(_S1) * _df)
    _m0 = (cfg["wavemaker"]["hs"] / 4.0) ** 2
    _a = np.sqrt(2.0 * _S1 * _df) * np.sqrt(_m0 / max(_m0_1, 1e-30))
    _a *= np.sqrt(_m0 / max(0.5 * float(np.sum(_a ** 2)), 1e-30))
    _phi = np.random.default_rng(_js_seed).uniform(0.0, 2.0 * np.pi,
                                                   _js_ncomp)
    _w = 2.0 * np.pi * _f
    JONSWAP_COMPONENTS = (_a, _w, _phi)

SOLVER_NAME  = cfg["numerics"]["solver"]
LIMITER_NAME = cfg["numerics"]["limiter"]
H_DRY        = cfg["numerics"]["h_dry"]
H_THIN       = cfg["numerics"]["h_thin"]
H_WET        = cfg["numerics"]["h_wet"]
U_FLASH      = cfg["numerics"]["u_flash"]

THR_FRACTION = cfg["trackers"]["thr_fraction"]
H_SHORE      = cfg["trackers"]["h_shore"]
N_EXCLUDE    = cfg["trackers"]["n_exclude"]
W_SPEED      = cfg["trackers"]["w_speed"]

RUNUP_PCT      = cfg["runup"]["runup_pct"]
C_SHORE_CRITIC = cfg["runup"]["c_shore_critic"]
SWING_BINS     = cfg["runup"]["swing_bins"]
SWING_QUANTILE = cfg["runup"]["swing_quantile"]
TELEPORT_CELLS = cfg["runup"]["teleport_cells"]

PLOT_STATIC_SUMMARY       = cfg["outputs"]["static_summary"]
FLAG_PNG_EXPORT_SUMMARY   = cfg["outputs"]["png_summary"]
PLOT_MOVIE_SUMMARY        = cfg["outputs"]["movie_summary"]
PLOT_STATIC_SHORELINE     = cfg["outputs"]["static_shoreline"]
FLAG_PNG_EXPORT_SHORELINE = cfg["outputs"]["png_shoreline"]
PLOT_MOVIE_SHORELINE      = cfg["outputs"]["movie_shoreline"]
# (V0.1.39) Films : format et pas de sous-echantillonnage.
MOVIE_FORMAT = cfg["outputs"].get("movie_format", "gif")
MOVIE_STRIDE = cfg["outputs"].get("movie_stride", 1)
MOVIE_FPS    = cfg["outputs"].get("movie_fps", 20)
_check(MOVIE_FORMAT in ("gif", "mp4"),
       f"[outputs] movie_format : attendu 'gif' ou 'mp4', lu {MOVIE_FORMAT!r}")
_check(isinstance(MOVIE_STRIDE, int) and not isinstance(MOVIE_STRIDE, bool)
       and MOVIE_STRIDE >= 1,
       f"[outputs] movie_stride : entier >= 1 attendu, lu {MOVIE_STRIDE!r}")
_check(isinstance(MOVIE_FPS, int) and not isinstance(MOVIE_FPS, bool)
       and MOVIE_FPS >= 1,
       f"[outputs] movie_fps : entier >= 1 attendu, lu {MOVIE_FPS!r}")
# (V0.1.41) SEMANTIQUE : movie_stride regle l'ECHANTILLONNAGE (1 frame
# filmee sur N), movie_fps regle la VITESSE DE LECTURE (defaut 20) -
# les deux sont DECOUPLES (l'ancienne compensation fps = 20/stride
# rendait un film 15 minutes a stride 20 : fps 1, erreur de design).
# Duree du film = (Nt / stride) / fps ; facteur temps reel =
# dt * stride * fps (ex buckley : dt 0.005, stride 20, fps 20 ->
# film 2x plus rapide que le reel, 45 s pour 90 s de simulation).
MOVIE_FRAMES = (Nt + MOVIE_STRIDE - 1) // MOVIE_STRIDE
# (V0.2.9) OPTIONS DE TRACE : lectures avec defauts = comportement
# V0.2.8 (aucune trajectoire touchee, dessin seulement).
PLOT_VEL_ARROWS   = cfg["outputs"].get("vel_arrows", True)
PLOT_SEEP_W_ARROWS = cfg["outputs"].get("seep_w_arrows", True)
SEEP_W_DILATE     = cfg["outputs"].get("seep_w_dilate", 1.0)
PLOT_SEEP_W_PANEL = cfg["outputs"].get("seep_w_panel", False)
PLOT_GW_SHOW      = cfg["outputs"].get("gw_show", True)
PLOT_GW_ARROWS    = cfg["outputs"].get("gw_arrows", True)
PLOT_GW_ARROW_COLS = cfg["outputs"].get("gw_arrow_cols", 15)
_check(isinstance(PLOT_VEL_ARROWS, bool), "[outputs] vel_arrows : bool attendu")
_check(isinstance(PLOT_SEEP_W_ARROWS, bool),
       "[outputs] seep_w_arrows : bool attendu")
_check(_type_ok(SEEP_W_DILATE, float) and SEEP_W_DILATE > 0.0,
       "[outputs] seep_w_dilate : float > 0 attendu "
       "(facteur de dilatation visuelle des fleches w)")
_check(isinstance(PLOT_SEEP_W_PANEL, bool),
       "[outputs] seep_w_panel : bool attendu")
_check(isinstance(PLOT_GW_SHOW, bool), "[outputs] gw_show : bool attendu")
_check(isinstance(PLOT_GW_ARROWS, bool), "[outputs] gw_arrows : bool attendu")
_check(isinstance(PLOT_GW_ARROW_COLS, int)
       and not isinstance(PLOT_GW_ARROW_COLS, bool)
       and PLOT_GW_ARROW_COLS >= 1,
       f"[outputs] gw_arrow_cols : entier >= 1 attendu, "
       f"lu {PLOT_GW_ARROW_COLS!r}")
FLAG_LOG_EXPORT           = cfg["outputs"]["log_notifications"]
PLOT_INFO_H_SLOPE = cfg["outputs"]["info_h_slope"]
PLOT_INFO_H_DRY   = cfg["outputs"]["info_h_dry"]
PLOT_INFO_H_WET   = cfg["outputs"]["info_h_wet"]
PLOT_INFO_H_THIN  = cfg["outputs"]["info_h_thin"]

# Titre (CLI + figures) : version + nom du run
TITLE = f"SW_1D_SOLO -- {VERSION_CODE} -- {RUN_NAME}"

def _wet_segments(h_row):
    """Segments verticaux aux interfaces de passage ordre 2 <-> 1 :
    une cellule < H_WET, l'autre porte de l'eau (> H_DRY). Retourne
    (xs, ys) avec NaN de séparation, prêts pour set_data. Segment posé
    sur eta à l'interface (x_i + dx/2), amplitude +/- SEG_AMP."""
    SEG_AMP = 0.12   # demi-hauteur du segment vertical [m]
    xs, ys = [], []
    lo = (h_row[:-1] < H_WET) & (h_row[1:] > H_DRY)
    ro = (h_row[1:]  < H_WET) & (h_row[:-1] > H_DRY)
    for i in np.nonzero(lo | ro)[0]:
        xm = x[i] + 0.5 * dx
        eta_m = 0.5 * ((z_b[i] + h_row[i]) + (z_b[i + 1] + h_row[i + 1]))
        xs += [xm, xm, np.nan]
        ys += [eta_m - SEG_AMP, eta_m + SEG_AMP, np.nan]
    return xs, ys

def shoreline_x(h_row):
    """Position x de la ligne de rivage (criterion h = H_SHORE), ou None
    si le domaine intérieur est sec. Interpolation sous-cellule."""
    wet = h_row[1:-1] >= H_SHORE
    if not wet.any():
        return None
    i = np.nonzero(wet)[0][-1] + 1        # dernière cellule mouillée
    if i >= Nx - 2:                       # tout mouillé -> bord droit
        return x[Nx - 2]
    h_i, h_j = h_row[i], h_row[i + 1]     # h_j < H_SHORE par définition
    frac = (h_i - H_SHORE) / (h_i - h_j) if h_i > h_j else 0.0
    return x[i] + frac * dx

def dry_safe_u(q, h):
    """Vitesse dé-singularisée (DEV WET/DRY) : u = q/h si h > H_DRY,
    0.0 sur cellule sèche. Élément par élément, sans warning (la
    division n'est pas effectuée sur les cellules sèches)."""
    return np.divide(q, h, out=np.zeros_like(q), where=h > H_DRY)

# ---- Library of initial conditions -----------------------------------
# Every CI returns (h, q): the velocity field is part of the initial
# state, which is what a unidirectional wave will require later on.
def ic_bump_left_edge(x, z_b):
    """Current CI: water at rest + a steep one-cell bump in the left edge cell."""
    h = 1.0 + 0.5 * np.exp(x*(-L/4))
    # h = 1.0 + 0.5 * np.exp(-((x - L/4)**2) / 20.0)  # Gaussian bump (kept commented)
    # h = np.ones(Nx)                                  # uniform rest state
    q = np.zeros_like(h)    # q = h*u (conserved momentum variable)
    return h, q

def ic_uniform_depth(x, z_b):
    """Profondeur UNIFORME (V0.1.38 : renommee depuis uniform_rest) : h constant, q = 0.
    Comme bump_left_edge mais sans la bosse du bord, que le mur
    efface de toute facon au premier pas.
    (V0.1.37) eta_rest present -> h = max(eta_rest - z_b, 0) :
    epaisseur UNIFORME sur fond plat (base constant), h suit le
    fond sinon (meme lecture que lake_at_rest). Absent -> h = 1
    (comportement historique)."""
    if ETA_REST is not None:
        h = np.maximum(ETA_REST - z_b, 0.0)
    else:
        h = np.ones(Nx)
    q = np.zeros_like(h)
    return h, q

def ic_lake_at_rest(x, z_b):
    """Lac au repos (essai well-balanced): eta = constante, q = 0.
    (V0.1.37) eta_rest present -> eta_const = eta_rest (still water
    level ; ligne de rivage la ou z_b = eta_rest). Absent -> 1.0
    (comportement historique)."""
    eta_const = 1.0 if ETA_REST is None else ETA_REST   # surface libre horizontale
    h = np.maximum(eta_const - z_b, 0.0)     # h suit le fond, s'assèche si eta < z_b
    q = np.zeros_like(h)
    return h, q

def ic_gaussian_eta(x, z_b):
    """Gaussienne sur eta : bosse posee sur la surface d'equilibre
    eta_const, h = (eta_const - z_b) + bosse. Equilibre perturbe :
    aucun courant de vidage parasite sur fond pentu (contrairement a
    une bosse posee sur h). ATTENTION : eta_const fixe aussi la ligne
    de rivage (z_b = eta_const) ; les cellules seches (h = 0) sont
    gerees par DEV WET/DRY (H_DRY, u = 0, etat (h=0, q=0)). Avec
    slope = 0.035, eta_const = 1.0 garde tout le domaine
    mouille (h >= 0.5). Sur fond plat, eta_const ne fait que decaler
    la profondeur de base (eta_const = 1.0 -> h = 4)."""
    eta_const = 1.0
    h = np.maximum(eta_const - z_b, 0.0) + 0.5 * np.exp(-((x - L/4)**2) / 20.0)
    q = np.zeros_like(h)
    return h, q

# ---- FORCAGES_SW_GUESS03 (options A, B, D — chantier ouvert par
# Frédéric le 27 octobre 2026 ; C (wave-maker, CL active) viendra
# plus tard dans la bibliothèque CL) ----
# Clé commune : ces CI posent h ET q. Le champ de vitesse est
# indispensable pour l'unidirectionnalité : u = 0 partout -> toute
# bosse se scinde en deux ondes. u = c*(h - h0)/h est la relation
# de translation exacte (conservation de la masse dans le repère
# mobile : u*h = c*(h - h0)). Ces trois options sont conçues pour
# le FOND PLAT (décommenter la ligne z_b flat) : le soliton et le
# monoclinaire exacts n'existent que sur profondeur constante ;
# le soliton SV est d'ailleurs approximatif (l'équation est
# dispersive-free : il raidit légèrement en route, c'est attendu).
# Vigilances actées (octobre 2026) : a = 0,5 sur h0 = 1 =
# fortement non linéaire ; bord droit atteint vers t ~ 22 s
# (réduire T ou accepter la réflexion).
def ic_soliton_right(x, z_b):
    """FORCAGES option A : soliton sech^2 se propageant vers la
    droite (onde solitaire côtière de référence). c = sqrt(g(h0+a))
    = 3,84 m/s pour a = 0,5 sur h0 = 1 ; lambda = largeur
    caractéristique (3 m ici) ; x0 = position initiale (15 m).
    Relation de translation : u = c*(h - h0)/h -> q = c*(h - h0)."""
    h0, a, lam, x0 = 1.0, 0.5, 3.0, 15.0
    h = h0 + a / np.cosh((x - x0) / lam)**2
    c = np.sqrt(g * (h0 + a))
    q = c * (h - h0)
    return h, q

def ic_monoclinal_right(x, z_b):
    """FORCAGES option B : RUPTURE DE BARRAGE sur lit mouillé (dam
    break, réinterprétée après FO2 coarse/fin, 27 octobre 2026 —
    l'ancienne lecture « onde de translation monoclinaire » était
    fausse : la relation de translation u*h = c*(h-h0) ne peut pas
    s'appliquer à un step, un réservoir se vide). Réservoir h1 (x <
    x0) sur eau h0 au repos ; le réservoir se vide derrière une onde
    de RARÉFACTION qui remonte vers le mur gauche, et ce qui avance
    est un BORE DE STOKER sur lit mouillé, de célérité c =
    sqrt(g*h1*(h1+h0)/(2*h0)) = 4,29 m/s pour h1 = 1,5, h0 = 1
    (mesurée 4,26-4,28 aux deux résolutions, validation à 0,7 %).
    w = demi-largeur du profil tanh INITIAL (2 m) : simple gabarit ;
    le front s'ajuste vers une structure de choc quasi-stationnaire
    (~3 cellules), la friction n'ENTRETIENT PAS le monoclinaire du
    textbook (celui-ci nécessiterait pente + friction ; cf. registre
    FORCAGES, entrée B réécrite)."""
    h0, h1, w, x0 = 1.0, 1.5, 2.0, 15.0
    h = h0 + (h1 - h0) * 0.5 * (1.0 + np.tanh((x0 - x) / w))
    c = np.sqrt(g * h1 * (h1 + h0) / (2.0 * h0))
    q = c * (h - h0)
    return h, q

def ic_dambreak(x, z_b):
    """FORCAGES option B-bis (V0.1.45) : RUPTURE DE BARRAGE posee
    sur la SURFACE DE REPOS eta_rest (demande Frédéric : lame
    d'inondation longue sur fond plat). Reservoir de hauteur
    dam_height AU-DESSUS de h0 (eta_rest - z_b) entre le bord
    gauche et dam_x0, front tanh de demi-largeur dam_w. Derriere le
    front : BORE DE STOKER de celerite c = sqrt(g h1 (h1 + h0)
    / (2 h0)) avec h1 = h0 + dam_height, et champ q = c (h - h0)
    (unidirectionnalite : RARÉFACTION qui vide le reservoir remonte
    vers le mur gauche). h0 uniforme suppose (fond plat).
    Parametrisation ENTIEREMENT en config, contrairement a
    ic_monoclinal_right qui garde ses valeurs historiques 1/1,5/15
    (bit a bit avec la batterie existante)."""
    h0 = np.maximum(ETA_REST - z_b, 0.0)
    _h0 = float(h0[1])
    h1 = _h0 + DAM_HEIGHT
    h = h0 + DAM_HEIGHT * 0.5 * (1.0 + np.tanh((DAM_X0 - x) / DAM_W))
    c = np.sqrt(g * h1 * (h1 + _h0) / (2.0 * _h0))
    q = c * (h - h0)
    return h, q

def ic_bump_edge_trunc(x, z_b):
    """FORCAGES option D : bosse gaussienne tronquée près du bord
    gauche (x0 = 2,5 m, w = 1 m). CHAMP q = 0 : PAS de relation de
    translation -> la bosse se scinde en deux ondes (une qui sort
    par le mur gauche par réflexion, une qui part à droite). C'est
    l'essai de CONTRASTE avec A/B : délibérément approximatif."""
    a, x0, w = 0.5, 2.5, 1.0
    h = 1.0 + a * np.exp(-((x - x0) / w)**2)
    q = np.zeros_like(h)
    return h, q

# def ic_new_shape(x, z_b, ...):
#     """Gabarit de CI pour FORCAGES_SW_GUESS03 (options A, B ou D)."""
#     h = ...                 # shape of the water surface
#     q = ...                 # possibly non-zero velocity field
#     return h, q

INITIAL_CONDITIONS = {
    "bump_left_edge": ic_bump_left_edge,
    "uniform_depth": ic_uniform_depth,   # (V0.1.38) renommee depuis uniform_rest
    "lake_at_rest": ic_lake_at_rest,
    "gaussian_eta": ic_gaussian_eta,
    "dambreak":     ic_dambreak,   # (V0.1.45) lame d'inondation posee sur eta_rest
    # --- FORCAGES_SW_GUESS03 (essais FO à co-valider par Frédéric) :
    "soliton_right": ic_soliton_right,        # option A
    "monoclinal_right": ic_monoclinal_right,  # option B
    "bump_edge_trunc": ic_bump_edge_trunc,    # option D
    # "new_shape": ic_new_shape,
}

# ---- Library of boundary conditions ----------------------------------
# Called once per time step, at the START of the step, BEFORE the
# reconstruction and the flux computation: the edge state seen by the
# Riemann problems is exactly the one prescribed at time t_now (no
# one-step lag). A CL may overwrite the edge cells (e.g. inject h(t),
# q(t) of a prescribed wave — future option C of FORCAGES_SW_GUESS03).
# Chaque CL est écrite pour UNE cellule de bord (i, voisin j), puis
# instanciée côté gauche et côté droit. IMPORTANT (vérifié
# numériquement) : wall et outflow reflètent eta = z_b + h, PAS h —
# sur fond pentu un miroir de h penche le lac au repos (vitesses
# parasites ~0.16 m/s) ; le miroir de eta préserve le well-balanced
# (résidu ~1e-14). Wall et outflow ne diffèrent que sur q.
def bc_wall(h, q, t_now, i, j):
    h[i] = h[j] + z_b[j] - z_b[i]
    if h[i] > H_DRY:      # DEV WET/DRY : bord mouillé -> miroir de eta
        q[i] = -q[j]
    else:                 # DEV WET/DRY : bord sec -> état exact (0, 0)
        h[i] = 0.0
        q[i] = 0.0
    return h, q

def bc_outflow(h, q, t_now, i, j):
    """Outflow = condition de GRADIENT NUL (Neumann) : miroir de
    eta + copie de q. Elle laisse sortir ce qui arrive avec sa
    quantité de mouvement, mais N'EXERCE AUCUNE ASPIRATION : au
    repos (surface horizontale, q = 0) le fantôme est une copie
    exacte de l'intérieur -> Riemann à états identiques -> flux
    de masse nul -> la CL est TRANSPARENTE à l'équilibre (run
    test_rest_flat_outflow_LR : repos exact sur T = 90 s, aucune
    vidange). Pour vider un domaine au repos il faudrait une CL
    de niveau extérieur prescrit (candidat « inflow contrôlée »,
    journal). Ce n'est pas un trou dans le fond : c'est un bord
    ouvert neutre."""
    h[i] = h[j] + z_b[j] - z_b[i]
    if h[i] > H_DRY:      # DEV WET/DRY : bord mouillé -> miroir de eta
        q[i] = q[j]
    else:                 # DEV WET/DRY : bord sec -> état exact (0, 0)
        h[i] = 0.0
        q[i] = 0.0
    return h, q

def bc_frozen(h, q, t_now, i, j):
    """No-op : bord gelé historique, conservé POUR RÉGRESSION SEULEMENT
    (frozen/frozen reproduit les runs pré-CL bit à bit)."""
    return h, q

# ---- Option C : WAVE-MAKER (CL active, FORCAGES_SW_GUESS03) ---------
# Signal d'injection : onde longue vers la droite. u_sig par la
# relation lineaire u = eta' * sqrt(g/h0_b) (u*h = c*(h-h0_b) au bord,
# la meme cle d'unidirectionnalite que les options A/B/D). Fenetre
# [T0, TEND] avec rampes en (1-cos)/2 : un creneau au bord lancerait
# un choc parasite.
def _wm_ramp(tau, rise, fall_start):
    """0 avant 0 ; montee douce sur [0, rise] ; 1 ; descente douce sur
    [fall_start, fall_start+rise] ; 0 ensuite."""
    if tau < 0.0 or tau >= fall_start + rise:
        return 0.0
    r = 1.0
    if tau < rise:
        r = 0.5 * (1.0 - np.cos(np.pi * tau / rise))
    elif tau >= fall_start:
        r = 0.5 * (1.0 + np.cos(np.pi * (tau - fall_start) / rise))
    return r

def _wavemaker_signal(t_now, h0_b):
    """(h_sig, u_sig) : etat de la vague CIBLE au bord gauche.
    h_sig = h0_b + eta_s. u_sig = ONDE SIMPLE EXACTE vers la droite
    (issue du repos : u - 2c = -2c0 conserve -> u = 2(c - c0)) :
    redonne la loi lineaire u = eta_s*sqrt(g/h0_b) aux petites
    amplitudes et reduit l'asymetrie de vitesse a forte amplitude.
    NB (essai amp 0.4 de Frédéric) : le flux moyen <h*u> reste
    POSITIF a grande amplitude — c'est le TRANSPORT DE STOKES
    physique (<eta*u> != 0), pas un artefact ; un batteur a deplacement
    nul devrait le compenser par un courant de retour (a traiter si
    les essais a forte amplitude exigent un volume moyen constant)."""
    if WAVEMAKER_TYPE == "off":
        return h0_b, 0.0
    tau = t_now - WAVEMAKER_T0
    if WAVEMAKER_TYPE == "sin":
        rise = WAVEMAKER_PERIOD
        core = np.sin(2.0 * np.pi * tau / WAVEMAKER_PERIOD)
    elif WAVEMAKER_TYPE == "gauss":
        rise = 2.0 * WAVEMAKER_SIGMA
        core = np.exp(-0.5 * ((tau - 3.0 * WAVEMAKER_SIGMA)
                              / WAVEMAKER_SIGMA) ** 2)
    elif WAVEMAKER_TYPE == "jonswap-original":
        # (V0.2.8) mer JONSWAP : superposition DETERMINISTE des
        # n_comp harmoniques precalculees (alpha normalise -> Hs
        # effectif = hs). u_sig par la meme cle d'unidirectionnalite
        # onde longue (u = 2(c - c0)) que sin/gauss : chaque
        # composante est une onde longue, la superposition reste
        # une onde longue au 1er ordre.
        _a, _w, _phi = JONSWAP_COMPONENTS
        rise = 2.0 * cfg["wavemaker"]["tp"]
        core = float(np.sum(_a * np.sin(_w * tau + _phi)))
    else:
        raise ValueError(f"WAVEMAKER_TYPE inconnu : {WAVEMAKER_TYPE}")
    env = _wm_ramp(tau, rise, WAVEMAKER_TEND - WAVEMAKER_T0 - rise)
    if WAVEMAKER_TYPE == "jonswap-original":
        # core porte DEJA l'amplitude (somme des composantes, Hs = hs)
        eta_s = core * env
    else:
        eta_s = WAVEMAKER_AMP * core * env
    h_sig = max(h0_b, H_DRY) + eta_s
    c_sig = np.sqrt(g * h_sig)
    u_sig = 2.0 * (c_sig - np.sqrt(g * max(h0_b, H_DRY)))
    return h_sig, u_sig

def bc_wavemaker(h, q, t_now, i, j):
    """Option C : wave-maker, bord GAUCHE seulement (assert ci-dessous :
    les invariants sont specifiques au bord).
    On impose UNE ONDE ENTRANTE ; le sort de l'onde qui REVIENT (la
    reflechie par la plage ou un mur) depend de WAVEMAKER_MODE :
      "sommerfeld" = Sommerfeld + forcage : invariant ENTRANT (le
              long de u+c : u + 2c) = celui du SIGNAL -> injection ;
              invariant SORTANT (le long de u-c : u - 2c) HERITE de
              l'interieur -> l'onde revenue TRAVERSE et ressort.
              Reconstruction : u* = (K_in + K_out)/2,
              c* = (K_in - K_out)/4, h* = c*²/g. Exact au 1er ordre
              en lineaire longue ; residu attendu sur pente/amplitude
              finie (cf. audit d'energie).
      "paddle" = BATTEUR REFLECHISSANT (mur mobile) : miroir de eta
              (well-balanced, comme bc_wall) + u[0] = 2*U(t) - u_int
              (image du mur mobile ; U(t) = u_sig = vitesse paddle).
              L'onde revenue est TOTALEMENT reflechie ; U = 0 redonne
              bc_wall bit a bit ; l'amplitude generee en lineaire est
              eta = U*h0/c0, soit l'amplitude cible.
      "signal" = Dirichlet sur l'etat cible (h_sig, u_sig) : l'onde
              revenue est AVALee par l'ecrasement de la cellule de
              bord (ni reflexif, ni rigoureusement radiatif).
    Baseline h0_b GELEEE au premier appel (etat au repos au bord).
    """
    assert i == 0, ("bc_wavemaker : bord GAUCHE uniquement "
                   "(invariants specifiques au bord)")
    if bc_wavemaker._h0 is None:
        # baseline : eta de la cellule voisine MOINS le lit local
        bc_wavemaker._h0 = float(h[j] + z_b[j] - z_b[i])
    h0_b = bc_wavemaker._h0
    h_sig, u_sig = _wavemaker_signal(t_now, h0_b)
    if WAVEMAKER_MODE == "sommerfeld":
        h_int = float(h[j])
        u_int = float(dry_safe_u(q[j], h[j]))
        if h_int > H_DRY:
            k_out = u_int - 2.0 * np.sqrt(g * h_int)  # sortant (lambda1 < 0) :
        else:                       # invariant HERITE de l'interieur
            k_out = -2.0 * np.sqrt(g * max(h_sig, H_DRY))
        c_sig = np.sqrt(g * max(h_sig, H_DRY))
        k_in = u_sig + 2.0 * c_sig  # ENTRANT (lambda2 > 0) : invariant
        u_b = 0.5 * (k_out + k_in)  # du SIGNAL -> injection. NB signes :
        c_b = 0.25 * (k_in - k_out)  # le long de u+c voyage u+2c, le long
        h_b = (c_b * c_b) / g       # de u-c voyage u-2c (cf. test T1a du
        if h_b <= H_DRY or c_b <= 0.0:  # chantier C : la version inversee
            h[i], q[i] = 0.0, 0.0  # n'injectait RIEN, u-2c etant
        else:                       # inerte pour une onde allant a droite)
            h[i], q[i] = h_b, h_b * u_b
    elif WAVEMAKER_MODE == "paddle":
        # mur mobile : miroir eta (well-balanced comme bc_wall) +
        # image de vitesse u[0] = 2*U - u_int. U = 0 -> bc_wall.
        h[i] = h[j] + z_b[j] - z_b[i]
        if h[i] > H_DRY:
            u_int = float(dry_safe_u(q[j], h[j]))
            q[i] = h[i] * (2.0 * u_sig - u_int)
        else:
            h[i], q[i] = 0.0, 0.0
    else:                           # "signal" : Dirichlet sur la cible
        h[i] = max(h_sig, 0.0)
        q[i] = h[i] * u_sig if h[i] > H_DRY else 0.0
    return h, q
bc_wavemaker._h0 = None            # baseline gelée au premier appel

def bf_wavemaker(h, q, t_now, i, j):
    """Wave-maker : PAS d'override — l'état de bord construit par
    bc_wavemaker pilote le problème de Riemann (flux HLL cohérent,
    pression d'onde incluse). L'audit volume/énergie au bord est fait
    en post-traitement depuis les états stockés."""
    return None

BOUNDARY_CONDITIONS = {
    "wall": bc_wall,
    "outflow": bc_outflow,
    "frozen": bc_frozen,
    "wavemaker": bc_wavemaker,
}

# Validation des noms contre les registres (config externe : echec
# IMMEDIAT et explicite plutot qu'un KeyError anonyme plus bas).
def _check_name(name, registry, key):
    if name not in registry:
        raise SystemExit(f"[CONFIG] {CONFIG_PATH} : [{key}] nom "
                         f"inconnu : {name!r} "
                         f"(registre : {sorted(registry)})")
_check_name(IC_NAME, INITIAL_CONDITIONS, "conditions.IC")
_check_name(BC_LEFT_NAME, BOUNDARY_CONDITIONS, "conditions.left")
_check_name(BC_RIGHT_NAME, BOUNDARY_CONDITIONS, "conditions.right")
_check(BC_RIGHT_NAME != "wavemaker",
       "[conditions] wavemaker : bord GAUCHE uniquement")

bc_left  = BOUNDARY_CONDITIONS[BC_LEFT_NAME]
bc_right = BOUNDARY_CONDITIONS[BC_RIGHT_NAME]

# ---- Flux de bord exacts (FE, feu vert de Frédéric) --------------------
# Double mécanisme : (1) le ghost miroir reste la source de l'ÉTAT de
# bord pour le problème de Riemann — il porte le well-balanced et le
# flux de quantité de mouvement (pression d'onde incluse) ; (2) chaque
# CL peut en outre prendre le contrôle EXACT du flux de MASSE à
# l'interface de bord (override) — la bonne primitive pour le futur
# couplage Darcy (échange de volume imposé au bord).
# Mur : Fh = 0 EXACT, tout état — imperméabilité parfaite. Corrige en
# particulier le bord sec : le ghost (0,0) face à une cellule mouillée
# produisait un flux de type barrage NON NUL (fuite de masse à
# travers le mur). Sur bord mouillé, le miroir donnait déjà Fh = 0
# exact sur fond plat (bit à bit, par symétrie) et ~1e-17 sur fond
# pentu : l'override ne fait que retirer ce bruit.
# None = pas d'override : le flux HLL du ghost est conservé tel quel.
def bf_wall(h, q, t_now, i, j):
    """Mur : flux de masse exact = 0 (imperméable), tout état."""
    return 0.0

def bf_outflow(h, q, t_now, i, j):
    """Outflow : pas d'override — le ghost miroir rend déjà le flux
    exact (états identiques de part et d'autre -> flux physique)."""
    return None

def bf_frozen(h, q, t_now, i, j):
    """Frozen : pas d'override (CL de régression, pas de physique)."""
    return None

BOUNDARY_FLUXES = {
    "wall": bf_wall,
    "outflow": bf_outflow,
    "frozen": bf_frozen,
    "wavemaker": bf_wavemaker,   # option C : pas d'override (l'état pilote)
    # "darcy": bf_darcy,           # futur couplage : flux d'échange imposé
}

bf_left  = BOUNDARY_FLUXES[BC_LEFT_NAME]
bf_right = BOUNDARY_FLUXES[BC_RIGHT_NAME]

def apply_boundary_flux(h, q, t_now, Fh_int):
    """Point d'appel unique de la boucle : override des flux de masse
    exacts de bord dans Fh_int. None = flux HLL du ghost conservé."""
    f_left = bf_left(h, q, t_now, 0, 1)
    if f_left is not None:
        Fh_int[0] = f_left           # interface 0|1 : bord gauche
    f_right = bf_right(h, q, t_now, -1, -2)
    if f_right is not None:
        Fh_int[-1] = f_right          # interface -2|-1 : bord droit
    return Fh_int

# ======================================================================
# ORDRE 2 (chantier MUSCL) — cohabitation propre des deux schémas
# ======================================================================
# Chaque schéma expose un PAS COMPLET step(h, q, t_now) -> (h_new,
# q_new) contenant : CL -> flux -> FE -> update -> écrasement
# par état sec (wet/dry) -> friction.
# Tout ce qui est commun (CL, FE, écrasement par état sec, friction)
# est dans _euler_step, commun aux deux schémas ; seul le calcul des flux
# diffère. La boucle temporelle appelle step sans connaître le
# schéma — la comparaison de dissipation HLL1/MUSCL se fera sur E(t).

# ---- Limiteurs de pente (registre, même pattern que le reste) --------
def lim_minmod(a, b):
    """minmod : la plus petite pente, seulement si même signe."""
    return np.where(a * b > 0.0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

def lim_mc(a, b):
    """monotonized central : compromis précision/robustesse."""
    central = 0.5 * (a + b)
    return np.where(a * b > 0.0,
                    np.sign(central) * np.minimum(3.0 * np.abs(a),
                    np.minimum(2.0 * np.abs(central), 3.0 * np.abs(b))),
                    0.0)

def lim_superbee(a, b):
    """superbee : le moins diffusif, fronts très raides."""
    am, bm = np.abs(a), np.abs(b)
    return np.where(a * b > 0.0,
                    np.sign(a) * np.maximum(np.minimum(2*am, bm),
                    np.minimum(am, 2*bm)), 0.0)

LIMITERS = {
    "minmod": lim_minmod,
    "mc": lim_mc,
    "superbee": lim_superbee,
}
_check_name(LIMITER_NAME, LIMITERS, "numerics.limiter")
limiter = LIMITERS[LIMITER_NAME]

def _slopes(data):
    """Pentes limitées, nulles sur les cellules de bord (ghosts)."""
    s = np.zeros_like(data)
    s[1:-1] = limiter(data[1:-1] - data[:-2], data[2:] - data[1:-1])
    return s

# ---- Flux d'interface : un par schéma, même signature -----------------
def _fluxes_hll1(h, q):
    """Flux HLL1 ordre 1 (référence) : états de cellule + reconstruction
    hydrostatique Audusse + correction well-balanced. IDENTIQUE au code
    historique (STVENANT_AVANT_ORDRE2) opération par opération."""
    u = dry_safe_u(q, h)
    zstar = np.maximum(z_b[:-1], z_b[1:])
    hL = np.maximum(0.0, h[:-1] + z_b[:-1] - zstar)
    hR = np.maximum(0.0, h[1:]  + z_b[1:]  - zstar)
    Fh_int, Fq_int = hll_flux(hL, u[:-1], hR, u[1:])
    corrL = 0.5 * g * (h[:-1]**2 - hL**2)
    corrR = 0.5 * g * (h[1:]**2  - hR**2)
    return Fh_int, Fq_int + corrL, Fq_int + corrR

def _fluxes_muscl(h, q):
    """Flux MUSCL ordre 2 : reconstruction linéaire limitée sur (eta, q)
    — eta et PAS h, pour un well-balanced exact (lac au repos : pente de
    eta nulle -> eta extrapole constant -> hL = h_i exactement) — puis
    reconstruction hydrostatique Audusse sur les états extrapoles.
    eta-extrapolation : etaL = eta_i + s/2 (interface i+1/2, côté i),
    etaR = eta_{i+1} - s/2 ; qL, qR pareil. Sur cellule sèche eta=z_b."""
    eta = z_b + h
    se, sq = _slopes(eta), _slopes(q)
    # DÉGRADATION ORDRE 1 AUX INTERFACES WET/DRY (MU4, 6 octobre 2026) :
    # extrapolations MUSCL annulées sur toute interface dont l'une des
    # deux cellules fait moins de H_WET (1 cm : sous-maille à dx = 1 m).
    # Masque à 1e-4 d'abord (H_THIN) : flash 2,57 -> 1,39 m/s, trop
    # permissif ; la lame du sloshing fait ~1,7 cm (instrumenté), d'où
    # le seuil séparé H_WET. hll1, MU1/2/3 : inchangés (no-op en
    # domaine mouillé ; pentes nulles au lac au repos).
    wet = (h[:-1] >= H_WET) & (h[1:] >= H_WET)    # interface résolue
    etaL = eta[:-1] + 0.5 * se[:-1] * wet
    etaR = eta[1:]  - 0.5 * se[1:]  * wet
    qL = q[:-1] + 0.5 * sq[:-1] * wet
    qR = q[1:]  - 0.5 * sq[1:]  * wet
    # Reconstruction hydrostatique (Audusse) sur états extrapolés
    zstar = np.maximum(z_b[:-1], z_b[1:])
    hL = np.maximum(0.0, etaL - zstar)
    hR = np.maximum(0.0, etaR - zstar)
    # Profondeurs côté cellule (correction well-balanced) et vitesses
    hLc = np.maximum(0.0, etaL - z_b[:-1])
    hRc = np.maximum(0.0, etaR - z_b[1:])
    uL = dry_safe_u(qL, hLc)
    uR = dry_safe_u(qR, hRc)
    Fh_int, Fq_int = hll_flux(hL, uL, hR, uR)
    corrL = 0.5 * g * (hLc**2 - hL**2)
    corrR = 0.5 * g * (hRc**2 - hR**2)
    return Fh_int, Fq_int + corrL, Fq_int + corrR

# ---- Un sous-pas Euler dt : commun aux deux schémas -------------------
# SANS friction (correction du 25e retour) : la friction est un
# opérateur de splitting appliqué UNE FOIS par pas de temps, APRÈS le
# schéma — pas à chaque sous-pas. Avec la friction dans _euler_step,
# SSP-RK2 l'appliquait deux fois par pas (sur-dissipation physique qui
# masquait le gain de l'ordre 2 : MU2).
def _euler_step(h, q, t_now, fluxes):
    """Un pas Euler dt hyperbolique : CL -> flux -> FE -> update ->
écrasement par état sec. SANS friction (appliquée une fois par pas complet)."""
    h, q = apply_boundary_condition(h, q, t_now)
    Fh_int, Fm, Fp = fluxes(h, q)
    # Flux de bord exacts : override du flux de masse
    Fh_int = apply_boundary_flux(h, q, t_now, Fh_int)
    h_new = h.copy()
    q_new = q.copy()
    h_new[1:-1] = h[1:-1] - dt / dx * (Fh_int[1:] - Fh_int[:-1])
    q_new[1:-1] = q[1:-1] - dt / dx * (Fm[1:] - Fp[:-1])
    # DEV WET/DRY : pas de profondeur négative ; cellule sèche = (0, 0)
    np.maximum(h_new, 0.0, out=h_new)
    h_new[h_new <= H_DRY] = 0.0
    q_new[h_new <= H_DRY] = 0.0
    return h_new, q_new

# ---- Friction Manning semi-implicite : une fois par pas de temps -----
def _apply_friction(h_new, q_new):
    """Splitting : friction appliquée une seule fois par pas complet,
    après le schéma hyperbolique (hll1 : 1 Euler ; muscl : 2 Euler)."""
    u_star = q_new / np.maximum(h_new, 1e-10)
    friction_dt = dt * g * n**2 * np.abs(u_star) / np.maximum(h_new, 1e-10)**(4/3)
    u_after = u_star / (1.0 + friction_dt)
    q_new = np.maximum(h_new, 1e-10) * u_after
    return h_new, q_new

# ---- Pas complets : un par schéma, même signature ---------------------
def step_hll1(h, q, t_now):
    """Schéma ordre 1 (référence) : un sous-pas Euler + friction.
    Séquence historique exacte — bit à bit avec STVENANT_AVANT_ORDRE2."""
    h_new, q_new = _euler_step(h, q, t_now, _fluxes_hll1)
    return _apply_friction(h_new, q_new)

def step_muscl(h, q, t_now):
    """Schéma ordre 2 : SSP-RK2 (Heun) sur la partie hyperbolique.
    y1 = y + dt L(y) ; y2 = y1 + dt L(y1) ; y_new = 0.5 y + 0.5 y2.
    CL et FE appliquées à chaque sous-pas (ghost cohérent, mur Fh = 0
exact deux fois). Écrasement par état sec de sécurité puis friction UNE FOIS (dt)."""
    h1, q1 = _euler_step(h, q, t_now, _fluxes_muscl)
    h2, q2 = _euler_step(h1, q1, t_now + dt, _fluxes_muscl)
    h_new = 0.5 * h + 0.5 * h2
    q_new = 0.5 * q + 0.5 * q2
    np.maximum(h_new, 0.0, out=h_new)
    h_new[h_new <= H_DRY] = 0.0
    q_new[h_new <= H_DRY] = 0.0
    # FILM MINCE (option A, muscl uniquement) : q annulé dans les
    # cellules quasi sèches (h < H_THIN) pour éliminer le flash u = q/h
    # du désaccord entre sous-pas RK2 au front wet/dry. h est intouché.
    q_new[h_new < H_THIN] = 0.0
    return _apply_friction(h_new, q_new)

SOLVERS = {
    "hll1": step_hll1,
    "muscl": step_muscl,
}
_check_name(SOLVER_NAME, SOLVERS, "numerics.solver")
step = SOLVERS[SOLVER_NAME]

def apply_boundary_condition(h, q, t_now):
    """Single call point of the time loop: the active CL on both edges."""
    h, q = bc_left(h, q, t_now, 0, 1)        # left edge: cell 0 <- neighbour 1
    h, q = bc_right(h, q, t_now, -1, -2)    # right edge: cell Nx-1 <- cell Nx-2
    return h, q

apply_initial_condition = INITIAL_CONDITIONS[IC_NAME]

# ---- Apply the selected initial condition ----------------------------
h, q = apply_initial_condition(x, z_b)
eta = z_b + h

# CFL check (initial; re-checked inside the loop)
cfl = (np.abs(dry_safe_u(q, h)) + np.sqrt(g*h)).max() * dt / dx
assert cfl < 1.0, f"Unstable: CFL = {cfl:.2f} > 1. Reduce dt or dx."
# print(f"CFL (initial) = {cfl:.3f}")

# Storage
h_solution   = np.zeros((Nt, Nx))
u_solution   = np.zeros((Nt, Nx))
eta_solution = np.zeros((Nt, Nx))
h_solution[0, :]   = h
u_solution[0, :]   = dry_safe_u(q, h)
eta_solution[0, :] = eta

# ----------------------------------------------------------------------
# HLL flux for the 1D shallow water system
# ----------------------------------------------------------------------
def hll_flux(hL, uL, hR, uR):
    """HLL approximate Riemann solver flux at interfaces.
    hL, uL: left state (N-1,), hR, uR: right state (N-1,)."""
    cL = np.sqrt(g * hL)
    cR = np.sqrt(g * hR)
    # Einfeldt wave speed estimates
    sL = np.minimum(uL - cL, uR - cR)
    sR = np.maximum(uL + cL, uR + cR)

    # Physical fluxes of each state
    FhL, FhR = hL * uL, hR * uR
    FqL = hL * uL**2 + 0.5 * g * hL**2
    FqR = hR * uR**2 + 0.5 * g * hR**2

    # HLL flux (cases handled by np.where)
    denom = np.where(sR - sL > 1e-12, sR - sL, 1e-12)
    Fh = (sR * FhL - sL * FhR + sL * sR * (hR - hL)) / denom
    Fq = (sR * FqL - sL * FqR + sL * sR * (hR * uR - hL * uL)) / denom
    Fh = np.where(sL > 0, FhL, Fh)
    Fq = np.where(sL > 0, FqL, Fq)
    Fh = np.where(sR < 0, FhR, Fh)
    Fq = np.where(sR < 0, FqR, Fq)
    return Fh, Fq

# ----------------------------------------------------------------------
# Time loop: le pas complet est délégué au schéma actif (SOLVER_NAME) —
# hll1 = ordre 1 (référence bit à bit), muscl = ordre 2 (SSP-RK2).
# CL, FE, écrasement par état sec et friction sont DANS le pas (même place que
# dans STVENANT_AVANT_ORDRE2) ; ici ne restent que CFL et stockage.
# ----------------------------------------------------------------------

# U_FLASH (seuil d'instrumentation [FLASH]) vient du TOML.
# (V0.1.31) Les flashs individuels ne vont PAS sur la console : la
# collecte est MEMOIRE, les details partent dans le log NOTIFICATIONS
# en fin de run ; la REVIEW n'en garde qu'une ligne de synthese.
flash_events = []

# ---- (V0.1.31) Banniere + bloc MODEL FEATURES AU DEMARRAGE --------
# Retour de Frédéric : la console doit montrer d'abord la banniere
# ===== / TITRE / ===== puis le bloc de config (MODEL FEATURES),
# AVANT le moindre calcul. Ce bloc passe par le tee -> il va aussi
# dans le log review. Le bloc identique est reutilise en fin de run
# pour la figure bilan (txt), sans être re-imprime en console.
# ----------------------------------------------------------------------
# (V0.1.43) BOTTOM SEEPAGE : rasterisation des segments sur les cellules
# ----------------------------------------------------------------------
# Les cellules interieures (1..Nx-2) heritent l'etat du segment qui les
# couvre (au centre de cellule) ; decouvertes = impermeable. Les ghosts
# de bord ne seepent jamais. Compteur par etat du volume SORTI (m², x 1)
# et volume NET (signe) pour le bilan.
SEEP_ACTIVE = False
law_cell = np.array([], dtype="<U24")
state_cell = np.array([], dtype="<U12")
k_cell = np.zeros(0)
phi_cell = np.zeros(0)
e_cell = np.zeros(0)
SEEP_LAWS_USED = []
seep_net = 0.0
seep_out = {"porous": 0.0, "open": 0.0}
# (V0.2.3/V0.2.6) TANK : par segment open porteuse d'une v_tank > 0
# (m³ TOTAUX). Capacite INTERNE en m² PAR METRE = v_tank / WIDTH :
# le modele vit par metre de largeur, WIDTH = [domain] width
# (defaut 1.0) fait la conversion ; les affichages reconvertissent
# en m³ (S x WIDTH). Les tanks "voient" le meme cd_cell que les
# lois (tb inclus) : la membrane est la loi, le tank est le stockage.
TANK_SEGS = []          # [ (mask, vmax_m2_par_m) ]
TANK_S = []             # stockages (m²)
TANK_FULL = []          # drapeaux
tank_events = []        # notifications "tank pleine"
_tank_any = False
_seep_segments = SEEPAGE_RAW["segments"]
if _seep_segments:
    SEEP_ACTIVE = True
    _x0 = np.array([s[0] for s in _seep_segments])
    _x1 = np.array([s[1] for s in _seep_segments])
    _st = [s[2] for s in _seep_segments] + ["impermeable"]
    _lw = [s[3] for s in _seep_segments] + ["none"]
    _kk = [s[4] for s in _seep_segments] + [0.0]
    _ph = [s[5] for s in _seep_segments] + [0.0]
    _ee = [s[6] for s in _seep_segments] + [0.0]
    _cd = [s[7] for s in _seep_segments] + [1.0]
    _hb = [s[8] for s in _seep_segments] + [0.0]
    _xc = x[1:-1]
    _j = np.searchsorted(_x0, _xc, side="right") - 1
    # (V0.1.46) BUGFIX : la sentinelle impermeable ne peut etre
    # appliquee qu'APRES l'indexation de _x1 (une cellule a GAUCHE
    # du premier segment donne _j = -1 ; clampee trop tot elle
    # sortait des bornes). Se produisait des que le premier segment
    # ne commencait pas en x = 0 (jamais le cas de la batterie).
    _covered = _j >= 0
    _jok = np.where(_covered, _j, 0)
    _covered &= _xc < np.array(_x1)[_jok]
    _j = np.where(_covered, _jok, len(_seep_segments))  # sentinel
    state_cell = np.array([_st[i] for i in _j], dtype="<U12")
    law_cell = np.array([_lw[i] for i in _j], dtype="<U24")
    k_cell = np.array([_kk[i] for i in _j])
    phi_cell = np.array([_ph[i] for i in _j])
    e_cell = np.array([_ee[i] for i in _j])
    cd_cell = np.array([_cd[i] for i in _j])
    hb_cell = np.array([_hb[i] for i in _j])
    SEEP_LAWS_USED = sorted(set(law_cell.tolist()) - {"none"})
    # (V0.2.2) TORRICELLI-BOUCHETTE : le cd du segment est un effet
    # de BORD ; on remplace, sur les noeuds des segments tb, le cd
    # BRUT par le cd EFFECTIF cd_i = 1 - (1 - cd) g_i (voir la loi).
    # Les lois et l'affichage (fleches w recalculees via cd_cell)
    # utilisent ensuite ce cd effectif sans rien savoir.
    if "torricelli_bouchette" in SEEP_LAWS_USED:
        _lf_all = SEEPAGE_RAW["l_fric"]
        for _js, _sg in enumerate(_seep_segments):
            if _sg[3] != "torricelli_bouchette":
                continue
            _mm = (_j == _js) & (law_cell == "torricelli_bouchette")
            if not _mm.any():
                continue
            _lf = _lf_all[_js]
            _del = np.minimum(_xc - _sg[0], _sg[1] - _xc)
            _g = np.exp(-np.maximum(0.0, _del - _lf) / _lf)
            # g == 1 (noeud dans la zone d'influence complete) -> cd
            # BRUT tel quel : 1-(1-cd)*1.0 ne redonne pas cd au bit
            # pres (poussiere flottante), l'ancre (d) l'exige.
            _cd_eff = 1.0 - (1.0 - _sg[7]) * _g
            _cd_eff[_g >= 1.0] = _sg[7]
            cd_cell[_mm] = _cd_eff[_mm]
    # (V0.2.3) masques des segments tank (apres resolution des
    # tb : les cav voient le cd effectif, elles ne s'en soucient pas).
    for _js, _sg in enumerate(_seep_segments):
        _vcv = SEEPAGE_RAW["v_tank"][_js]
        if _vcv <= 0.0:
            continue
        _tank_any = True
        _mm = (_j == _js) & (state_cell == "open")
        # capacite interne en m²/m : v_tank (m³) / width (m)
        TANK_SEGS.append((_mm, float(_vcv) / WIDTH))
        TANK_S.append(0.0)
        TANK_FULL.append(False)
if SEEP_ACTIVE:
    _cov = {st: dx * int((state_cell == st).sum())
            for st in ("impermeable", "porous", "open")}
    _seep_txt = (f"active (impermeable {_cov['impermeable']:g} m, "
                 f"porous {_cov['porous']:g} m, "
                 f"open {_cov['open']:g} m | "
                 f"laws: {', '.join(SEEP_LAWS_USED)})")
    if _tank_any:
        _seep_txt += (f" | tank: {len(TANK_SEGS)} x ["
                      + ", ".join(
                          f"{_c[1] * WIDTH:g} m³" for _c in TANK_SEGS)
                      + "]")
else:
    _seep_txt = "off (impermeable everywhere)"

# (V0.2.0) AQUIFERE SUBSURFACE : grille VF (x, z) alignee sur les
# noeuds Saint-Venant, J niveaux REGULIERS par colonne, epaisseur b
# CONSTANTE sous le fond (le toit suit z_b, la base suit z_b - b).
# Inconnue : charge ψ sur les CENTRES de cellules ; equation
# elliptique quasi-statique ∇·(K ∇ψ) = 0, solveur gradient conjugue
# SANS stockage externe (operateur matriciel par tranches NumPy),
# warm-start sur le ψ du pas precedent (etape (k-1) % every == 0).
# Conductions (largeur unité) : verticled K dx/dz, horizontale
# K dz/dx, demi-cellule aux faces Dirichlet (facteur 2).
# Couplage top UNIQUEMENT aux noeuds interieurs des segments porous :
#   - dirichlet : ψ face = η, flux emerge du solveur ;
#   - robin     : w = C (η - ψ_topcell), C = k/e du segment.
# open / impermeable : Neumann nul (tuyau isole / mur).
# Bords x=0, x=L : Dirichlet hydrostatique depuis η de surface
# (profils recalcules a chaque solve, variables sur la hauteur),
# ou charge imposee constante psi_left / psi_right si fournie.
SUB_ACTIVE = SUBSURFACE_RAW["active"]
SB_psi = None
# (V0.2.5) historique du w APPLIQUE (post-limiteur) pour les fleches
# du film : avec l'aquifere, w ne peut pas etre recalcule par une loi
# locale a l'affichage (il depend du champ ψ 2D resolu) ; avec une
# TANK, le w applique s'annule quand elle est PLEINE (fond rigide),
# un recalcul par loi dessinerait des fleches qui n'existent plus.
# Memoire Nt x Nx x 8 octets (~3.6 Mo batterie) : alloue si aquifere
# OU tank ; None sinon (aucun chemin ne le lit alors).
w_solution = None
if SUB_ACTIVE or _tank_any:
    w_solution = np.zeros((Nt, Nx))
SUB_ACC_LAT = 0.0     # cumul net entre par l'aquifere [m²/s]·dt
SUB_ACC_BOT = 0.0     # cumul net par la base              [m²/s]·dt
SUB_ACC_TOP = 0.0     # cumul net via les segments couples (redondant
                      # avec seep_net : affiche pour controler le
                      # residu quasi-statique lat + bot + top ~ 0)
if SUB_ACTIVE:
    _sb = SUBSURFACE_RAW["canon"]
    SB_B = float(_sb["b"]); SB_J = int(_sb["J"])
    SB_K = float(_sb["K"]); SB_TOL = float(_sb["tol"])
    SB_EVERY = int(_sb["every"]); SB_MAXIT = int(SUBSURFACE_RAW["maxiter"])
    SB_dz = SB_B / SB_J
    SB_BOT_OPEN = (_sb["bottom"] == "open")
    _check("porous" in set(state_cell.tolist()),
           "[subsurface] aucun noeud interieur porous rasterise : "
           "verifier x_bounds de [bottom_seepage]")
    # rasterisation segment -> noeud (meme methode que _seep_segments)
    _x0s = np.array([s[0] for s in _seep_segments])
    _x1s = np.array([s[1] for s in _seep_segments])
    _xc = x[1:-1]
    _jn = np.searchsorted(_x0s, _xc, side="right") - 1
    _cvn = _jn >= 0
    _jn = np.where(_cvn, _jn, 0)
    _cvn &= _xc < _x1s[_jn]
    # mode de couplage par noeud interieur (porous seulement)
    SB_dir = np.zeros(Nx - 2, dtype=bool)   # interface Dirichlet
    SB_robC = np.zeros(Nx - 2)              # conductance robin [1/s]
    _por = state_cell == "porous"
    for _ii in range(Nx - 2):
        if not (_por[_ii] and _cvn[_ii]):
            continue
        if _sb["coupling"][_jn[_ii]] == "dirichlet":
            SB_dir[_ii] = True
        else:
            SB_robC[_ii] = k_cell[_ii] / e_cell[_ii]
    # conductions (largeur unité ; dz uniforme, x uniforme)
    SB_cv = SB_K * dx / SB_dz        # verticale entre niveaux
    SB_ch = SB_K * SB_dz / dx        # horizontale entre colonnes
    SB_ctopD = 2.0 * SB_K * dx / SB_dz   # face top dirichlet (demi-cell.)
    SB_cbot = 2.0 * SB_K * dx / SB_dz    # face base dirichlet ouverte
    SB_clat = 2.0 * SB_K * SB_dz / dx    # faces laterales (demi-cell.)
    SB_psibot = z_b - SB_B + (_sb["h_deep"] or 0.0) if SB_BOT_OPEN else None
    # centres des colonnes de bord (profils lateraux hydrostatiques)
    SB_ZL = z_b[0] - SB_B + (np.arange(SB_J) + 0.5) * SB_dz
    SB_ZR = z_b[-1] - SB_B + (np.arange(SB_J) + 0.5) * SB_dz
    # (V0.2.11) NAPPE LIBRE STATIQUE : wt_init (plate) ou wt_profile
    # (CSV prioritaire, interpole). Cellules dont le centre est
    # AU-DESSUS de z_wt = VADOSE SECHE. JTOP = niveau superieur
    # SATURE de la colonne (si >= 0) : la face de nappe y porte un
    # Dirichlet MOBILE psi = z_wt. Colonnes emergees : le couplage
    # au lit est desactive dynamiquement (surface seche -> pas de
    # Dirichlet psi = eta = z_b, fini l'artefact +15 m).
    SB_VAD = (_sb.get("wt_init") is not None
              or _sb.get("wt_profile_sha") is not None)
    SB_DRY = None
    SB_ZWT = None
    SB_JTOP = None
    SB_WETANY = None
    SB_HW = None
    SB_VW = None
    SB_DIR_B = np.zeros(Nx, dtype=bool)
    SB_DIR_B[1:-1] = SB_dir
    SB_ROB_B = np.zeros(Nx, dtype=bool)
    SB_ROB_B[1:-1] = (SB_robC > 0.0)
    SB_CUR_DIR = np.zeros(0, dtype=int)
    SB_CUR_ROB = np.zeros(0, dtype=int)
    SB_CUR_WTD = np.zeros(0, dtype=int)
    if SB_VAD:
        if SUBSURFACE_RAW.get("wt_file"):
            _xw, _zw = BED_READERS["auto"](SUBSURFACE_RAW["wt_file"])
            SB_ZWT = np.interp(x, _xw, _zw)
        else:
            SB_ZWT = np.full(Nx, float(_sb["wt_init"]))
        _zcen = (z_b[:, None] - SB_B) \
                + (np.arange(SB_J)[None, :] + 0.5) * SB_dz
        SB_DRY = _zcen > SB_ZWT[:, None]
        SB_WETANY = (~SB_DRY).any(axis=1)
        SB_JTOP = (SB_J - 1) \
            - np.argmax(~SB_DRY[:, ::-1], axis=1)
        SB_JTOP[~SB_WETANY] = 0
        SB_HW = (~SB_DRY[:-1, :]) & (~SB_DRY[1:, :])
        SB_VW = (~SB_DRY[:, :-1]) & (~SB_DRY[:, 1:])
    # condition initiale : charge imposee ou nappe affleurante
    if _sb["psi_init"] is not None:
        SB_psi = np.full((Nx, SB_J), float(_sb["psi_init"]))
    elif SB_VAD:
        # (V0.2.11) IC nappe : hydrostatique sous la surface libre
        # (psi = z_wt sous la nappe), 0 (inerte) dans les cellules
        # seches decouplees - plus de saturation artificielle sous
        # la plage emmergee.
        SB_psi = np.where(SB_DRY, 0.0, SB_ZWT[:, None])
    else:
        SB_psi = np.repeat(eta_solution[0, :, None], SB_J, axis=1)
    # (V0.2.1) historique du champ ψ pour la VISUALISATION porale
    # (carte de charge + vecteurs Darcy sous le fond, figure bilan
    # et film). Memoire : Nt x Nx x J x 8 octets (~58 Mo pour la
    # batterie dambreak J=8) — alloue UNIQUEMENT si aquifere actif.
    psi_solution = np.zeros((Nt, Nx, SB_J))

    def _sub_lateral_heads(eta_arr):
        """Profils de charge aux bords : hydrostatiques sous la ligne
        d'eau de surface (ψ = η), ψ = z au-dessus (p = 0) ; constants
        si psi_left / psi_right imposés."""
        _el, _er = eta_arr[1], eta_arr[-2]
        if _sb["psi_left"] is None:
            HL = np.where(SB_ZL <= _el, _el, SB_ZL)
        else:
            HL = np.full(SB_J, _sb["psi_left"])
        if _sb["psi_right"] is None:
            HR = np.where(SB_ZR <= _er, _er, SB_ZR)
        else:
            HR = np.full(SB_J, _sb["psi_right"])
        return HL, HR

    def _sub_matvec(p):
        """OPERATEUR LINEAIRE du CG (bilan sortant, SANS les termes
        constants des faces Dirichlet/robin : ceux-ci vivent dans le
        second membre f). SPD : Dirichlet lateral garanti, reaction
        robin/dirichlet top, reaction base ouverte."""
        out = np.zeros_like(p)
        if SB_VAD:
            # (V0.2.11) MODE NAPPE : conduction UNIQUEMENT entre
            # cellules saturees (masques SB_HW/SB_VW), IDENTITE sur
            # les cellules vadoses (decouplees, inerties), couplage
            # mer/robin au niveau SATURE superieur (SB_JTOP),
            # Dirichlet de nappe psi = z_wt sur la face des colonnes
            # vadoses (indices SB_CUR_*, rafraichis par _sub_solve).
            out[SB_DRY] += p[SB_DRY]
            out[:, :-1] += SB_cv * SB_VW * (p[:, :-1] - p[:, 1:])
            out[:, 1:] += SB_cv * SB_VW * (p[:, 1:] - p[:, :-1])
            out[:-1, :] += SB_ch * SB_HW * (p[:-1, :] - p[1:, :])
            out[1:, :] += SB_ch * SB_HW * (p[1:, :] - p[:-1, :])
            if SB_CUR_DIR.size:
                _jd = SB_JTOP[SB_CUR_DIR]
                out[SB_CUR_DIR, _jd] += SB_ctopD * p[SB_CUR_DIR, _jd]
            if SB_CUR_ROB.size:
                _jr = SB_JTOP[SB_CUR_ROB]
                out[SB_CUR_ROB, _jr] += (dx * SB_robC[SB_CUR_ROB - 1]
                                         * p[SB_CUR_ROB, _jr])
            if SB_CUR_WTD.size:
                _jw = SB_JTOP[SB_CUR_WTD]
                out[SB_CUR_WTD, _jw] += SB_ctopD * p[SB_CUR_WTD, _jw]
            if SB_BOT_OPEN:
                out[:, 0] += SB_cbot * (~SB_DRY[:, 0]) * p[:, 0]
            out[0, :] += SB_clat * (~SB_DRY[0, :]) * p[0, :]
            out[-1, :] += SB_clat * (~SB_DRY[-1, :]) * p[-1, :]
            return out
        if SB_J > 1:
            out[:, :-1] += SB_cv * (p[:, :-1] - p[:, 1:])
            out[:, 1:] += SB_cv * (p[:, 1:] - p[:, :-1])
        out[:-1, :] += SB_ch * (p[:-1, :] - p[1:, :])
        out[1:, :] += SB_ch * (p[1:, :] - p[:-1, :])
        if SB_dir.any():
            _if = np.nonzero(SB_dir)[0] + 1        # indices pleins
            out[_if, -1] += SB_ctopD * p[_if, -1]
        if (SB_robC > 0.0).any():
            _if = np.nonzero(SB_robC > 0.0)[0] + 1
            out[_if, -1] += dx * SB_robC[_if - 1] * p[_if, -1]
        if SB_BOT_OPEN:
            out[:, 0] += SB_cbot * p[:, 0]
        out[0, :] += SB_clat * p[0, :]
        out[-1, :] += SB_clat * p[-1, :]
        return out

    def _sub_solve(eta_arr):
        """Gradient conjugue sur ψ : A ψ = f, A lineaire SPD
        (_sub_matvec), second membre f = contributions des tetes
        IMPOSEES aux faces (η de surface via robin/dirichlet top,
        psibot a la base, HL/HR lateraux). Warm start SB_psi ;
        arret relatif a ||f||."""
        global SB_psi, SB_CUR_DIR, SB_CUR_ROB, SB_CUR_WTD
        # (V0.2.11) MODE NAPPE : caches dynamiques par pas — couplage
        # mer UNIQUEMENT si la colonne de surface est MOUILLEE a cet
        # instant (h > H_DRY) ; colonne emergee -> Dirichlet de nappe
        # psi = z_wt sur sa face de nappe, PAS de couplage au lit.
        if SB_VAD:
            _wetf = np.zeros(Nx, dtype=bool)
            _wetf[1:-1] = eta_arr[1:-1] > z_b[1:-1] + H_DRY
            _wetf[0] = _wetf[1]
            _wetf[-1] = _wetf[-2]
            SB_CUR_DIR = np.nonzero(SB_DIR_B & _wetf)[0]
            SB_CUR_ROB = np.nonzero(SB_ROB_B & _wetf)[0]
            SB_CUR_WTD = np.nonzero((SB_DIR_B | SB_ROB_B) & ~_wetf
                                    & SB_WETANY)[0]
        else:
            SB_CUR_DIR = np.nonzero(SB_DIR_B)[0]
            SB_CUR_ROB = np.nonzero(SB_ROB_B)[0]
            SB_CUR_WTD = np.zeros(0, dtype=int)
        HL, HR = _sub_lateral_heads(eta_arr)
        f = np.zeros_like(SB_psi)
        if SB_VAD:
            if SB_CUR_DIR.size:
                _jd = SB_JTOP[SB_CUR_DIR]
                f[SB_CUR_DIR, _jd] += SB_ctopD * eta_arr[SB_CUR_DIR]
            if SB_CUR_ROB.size:
                _jr = SB_JTOP[SB_CUR_ROB]
                f[SB_CUR_ROB, _jr] += (dx * SB_robC[SB_CUR_ROB - 1]
                                       * eta_arr[SB_CUR_ROB])
            if SB_CUR_WTD.size:
                _jw = SB_JTOP[SB_CUR_WTD]
                f[SB_CUR_WTD, _jw] += SB_ctopD * SB_ZWT[SB_CUR_WTD]
            if SB_BOT_OPEN:
                f[:, 0] += SB_cbot * (~SB_DRY[:, 0]) * SB_psibot
            f[0, :] += SB_clat * (~SB_DRY[0, :]) * HL
            f[-1, :] += SB_clat * (~SB_DRY[-1, :]) * HR
        else:
            if SB_dir.any():
                _if = np.nonzero(SB_dir)[0] + 1
                f[_if, -1] += SB_ctopD * eta_arr[_if]
            if (SB_robC > 0.0).any():
                _if = np.nonzero(SB_robC > 0.0)[0] + 1
                f[_if, -1] += dx * SB_robC[_if - 1] * eta_arr[_if]
            if SB_BOT_OPEN:
                f[:, 0] += SB_cbot * SB_psibot
            f[0, :] += SB_clat * HL
            f[-1, :] += SB_clat * HR
        psi = SB_psi
        r = f - _sub_matvec(psi)
        _f2 = float((f * f).sum())
        _eps = (SB_TOL ** 2) * (_f2 if _f2 > 0.0 else 1.0)
        _rs = float((r * r).sum())
        if _rs <= _eps:
            return
        pk = r.copy()
        for _it in range(SB_MAXIT):
            Ap = _sub_matvec(pk)
            _den = float((pk * Ap).sum())
            if _den <= 0.0:
                break
            _al = _rs / _den
            psi += _al * pk
            r -= _al * Ap
            _rs_new = float((r * r).sum())
            if _rs_new <= _eps:
                _rs = _rs_new
                break
            pk *= (_rs_new / _rs)
            pk += r
            _rs = _rs_new
        else:
            sys.stdout._stream.write(
                f"\n  [SUB] ATTENTION : CG non converge en "
                f"{SB_MAXIT} iterations (residu relatif "
                f"{np.sqrt(_rs / _eps) * SB_TOL:.1e})\n")
        SB_psi = psi

    def _sub_exchange(eta_arr):
        """w aux noeuds interieurs couples : POSITIF = SORTIE du
        compartiment Saint-Venant (drainage vers l'aquifere), meme
        convention que les lois porales. Dirichlet : K(η - ψ)/
        (dz/2) ; robin : C (η - ψ_topcell)."""
        _w = np.zeros(Nx - 2)
        if SB_VAD:
            # (V0.2.11) MODE NAPPE : echange UNIQUEMENT aux colonnes
            # couplees a la mer (surface mouillee) ; colonnes vadoses
            # -> w = 0 (la recharge vadose arrive en phase 2).
            if SB_CUR_DIR.size:
                _jd = SB_JTOP[SB_CUR_DIR]
                _w[SB_CUR_DIR - 1] = (SB_ctopD / dx) * (
                    eta_arr[SB_CUR_DIR] - SB_psi[SB_CUR_DIR, _jd])
            if SB_CUR_ROB.size:
                _jr = SB_JTOP[SB_CUR_ROB]
                _w[SB_CUR_ROB - 1] = SB_robC[SB_CUR_ROB - 1] * (
                    eta_arr[SB_CUR_ROB] - SB_psi[SB_CUR_ROB, _jr])
            return _w
        if SB_dir.any():
            _if = np.nonzero(SB_dir)[0] + 1
            _w[_if - 1] = (SB_ctopD / dx) * (eta_arr[_if]
                                             - SB_psi[_if, -1])
        if (SB_robC > 0.0).any():
            _ir = np.nonzero(SB_robC > 0.0)[0] + 1
            _w[_ir - 1] = SB_robC[_ir - 1] * (eta_arr[_ir]
                                              - SB_psi[_ir, -1])
        return _w

    def _sub_budget(eta_arr):
        """Flux nets instantanes de l'aquifere [m²/s] : (lateral,
        base, top). Quasi-statique : leur somme ~ 0."""
        HL, HR = _sub_lateral_heads(eta_arr)
        _lat = (float((SB_clat * (HL - SB_psi[0, :])).sum())
                + float((SB_clat * (HR - SB_psi[-1, :])).sum()))
        _bot = (float((SB_cbot * (SB_psibot - SB_psi[:, 0])).sum())
                if SB_BOT_OPEN else 0.0)
        _top = float(dx * _sub_exchange(eta_arr).sum())
        return _lat, _bot, _top
    _SUB_FUNCS = (_sub_solve, _sub_exchange, _sub_budget)
    _sub_txt = (f"on (b = {SB_B:g} m, J = {SB_J}, K = {SB_K:g} m/s, "
                + ("bottom open" if SB_BOT_OPEN else "bottom closed")
                + f", {int(SB_dir.sum())} dirichlet / "
                f"{int((SB_robC > 0).sum())} robin coupled nodes, "
                f"every = {SB_EVERY}"
                + (f", nappe libre statique : {int((~SB_WETANY).sum())}"
                   f"/{Nx} colonnes vadoses" if SB_VAD else "")
                + ")")
else:
    _sub_txt = "off (no coupled aquifer)"

# (V0.1.49) SURLIGNAGE SEEPAGE : bande coloree translucide, un peu
# epaisse, portee par le trait de fond (elle ENTOURE z_b), couleur
# selon la condition de chaque zone : porous = vert, open = rouge.
# Impermeable = PAS de surlignage (le fond reste nu, c'est le defaut).
# Trace les plateaux CONTIGUS de meme etat, exactement sur les noeuds
# qui portent cet etat dans le modele (le puits agit sur les noeuds
# interieurs : la bande couvre donc ces noeuds-la, pas plus).
_SEEP_BAND_COLORS = {"porous": "tab:green", "open": "tab:red"}
_SEEP_BAND_LW = 9.0      # un peu epais : la bande depasse visuellement
_SEEP_BAND_ALPHA = 0.30   # translucide : le trait de fond reste lisible

def _plot_seep_bands(ax, labeled=True):
    """Bande coloree translucide autour du trait de fond, par condition
    seepage. Une entree de legende PAR ETAT present (pas par plateau)."""
    if not SEEP_ACTIVE:
        return
    _state_node = np.full(len(x), "impermeable", dtype="<U12")
    _state_node[1:-1] = state_cell
    for _st, _col in _SEEP_BAND_COLORS.items():
        _m = _state_node == _st
        if not _m.any():
            continue
        _brk = np.where(_m[1:] != _m[:-1])[0] + 1
        _edges = np.r_[0, _brk, len(x)]
        _first = True
        for _a, _b in zip(_edges[:-1], _edges[1:]):
            if not _m[_a]:
                continue
            ax.plot(x[_a:_b], z_b[_a:_b], color=_col, lw=_SEEP_BAND_LW,
                    alpha=_SEEP_BAND_ALPHA, zorder=2.5,
                    solid_capstyle="butt",   # (V0.1.52) extremites TRANCHANTES : la bande s'arrete aux bornes exactes de la zone
                    label=(f"{_st} bed (seepage)"
                           if (_first and labeled) else None))
            _first = False

# (V0.1.50) VECTEURS VITESSE : fleches horizontales de la vitesse
# u (composante horizontale du vecteur de Saint-Venant, moyenne sur la
# verticale), regulierement reparties le long de x, posees a une hauteur
# fixee AU-DESSUS DU FOND, proportionnelle a la colonne d'eau (fraction
# de h : reste toujours DANS l'eau quelle que soit la hauteur locale,
# contrairement a une hauteur absolue qui sortirait de l'eau ou du fond).
_VEL_STRIDE = max(1, int(round(len(x) / 40.0)))   # ~40 fleches max
_VEL_YFRAC  = 0.5       # hauteur relative : z_b + 0.5 h (mi-colonne)
_VEL_COLOR  = "navy"
_VEL_ARWMAX = 0.08      # la plus longue fleche = 8 % de la portee en x
_VEL_SCALE  = None      # calcule au 1er APPEL (post-simulation, u la)

def _vel_data(k):
    """(x, y, u) des vecteurs a l'instant k : noeuds MOUILLES
    seulement, sous-echantillonnes au stride regulier."""
    _h, _u = h_solution[k], u_solution[k]
    _m = (_h > H_DRY) & (np.mod(np.arange(len(x)), _VEL_STRIDE) == 0)
    _m[0] = False; _m[-1] = False
    return x[_m], z_b[_m] + _VEL_YFRAC * _h[_m], _u[_m]

def _plot_vel_arrows(ax, k, labeled=True):
    """Champ de fleches u a l'instant k (angles='xy' : longueur en
    unitees de DONNEES, echelle fixe par run -> comparable entre
    images du film et entre runs). Retourne l'artist (ou None)."""
    if _vel_scale() is None or not PLOT_VEL_ARROWS:
        return None
    _xa, _ya, _ua = _vel_data(k)
    if _xa.size == 0:
        return None
    return ax.quiver(_xa, _ya, _ua, np.zeros_like(_ua),
                     color=_VEL_COLOR, pivot="mid",
                     angles="xy", scale_units="xy", scale=_vel_scale(),
                     width=0.004, headwidth=3.5, headlength=4.0,
                     zorder=4.5,
                     label=("velocity $\\vec{u}$ (vectors)"
                            if labeled else None))

# (V0.1.51) VECTEURS VITESSE SEEPAGE : fleches VERTICALES de la vitesse
# de fuite w au droit des trous / passages poreux, base posee SUR le
# fond, orientees dans le SENS de l'ecoulement (sortie w>0 -> vers le
# BAS, sous le fond ; entree w<0 -> vers le HAUT, dans la colonne
# d'eau), colorees par la COULEUR DE L'ETAT du fond (porous = vert,
# open = rouge, cf. _SEEP_BAND_COLORS). w est RECALCULE a l'affichage
# par la MEME loi porale que le solveur (registre PORAL_LAWS, meme
# limiteur w dt <= h sur la sortie) : la fleche montre le w APPLIQUE.
_SEEPV_STRIDE = 2   # espacement en x dans les zones de seepage
                    # (plus dense que les vecteurs u : les trous sont etroits)

def _vel_scale():
    """Echelle quiver partagee u/w (lazy : calculee post-simulation)."""
    global _VEL_SCALE
    if _VEL_SCALE is None:
        _umax = float(np.abs(u_solution).max())
        if _umax < 1e-12:
            return None
        _VEL_SCALE = _umax / (_VEL_ARWMAX * (x.max() - x.min()))
    return _VEL_SCALE

def _seep_vel_data(k):
    """(x_noeuds, w_applique, couleurs) des noeuds de seepage actifs a
    l'instant k, sous-echantillonnes au _SEEPV_STRIDE. None si seepage
    inactif ; vide si aucun noeud actif a cet instant."""
    if not SEEP_ACTIVE or not SEEP_LAWS_USED:
        return None
    _h_int = h_solution[k][1:-1]
    _wet = _h_int > H_DRY
    if SUB_ACTIVE or _tank_any:
        # (V0.2.0/V0.2.5) w depend du champ ψ resolu OU de l'etat des
        # tanks : on lit le w APPLIQUE stocke au pas k (post-limiteur
        # ET post-tank), pas de recalcul par loi.
        _w = w_solution[k][1:-1].copy()
    else:
        _w = np.zeros(len(_h_int))
        for _lname in SEEP_LAWS_USED:
            _mm = _wet & (law_cell == _lname)
            if not _mm.any():
                continue
            _w[_mm] = PORAL_LAWS[_lname](_h_int[_mm], k_cell[_mm],
                                         phi_cell[_mm], e_cell[_mm],
                                         cd_cell[_mm], hb_cell[_mm])
        # limiteur IDENTIQUE au solveur : sorties bornees par h/dt
        np.minimum(_w, _h_int / dt, out=_w)
    _sub = (_wet & (state_cell != "impermeable")
            & (np.mod(np.arange(len(_h_int)), _SEEPV_STRIDE) == 0))
    if not _sub.any():
        return None
    _st = state_cell[_sub]
    return (x[1:-1][_sub], _w[_sub],
            np.array([_SEEP_BAND_COLORS[_s] for _s in _st],
                     dtype=object))

def _seepw_depth():
    """Profondeur maximale sous le fond atteinte par une fleche de
    fuite (m, en unites d'elevation) : marge d'axe a reserver."""
    if (not SEEP_ACTIVE or not SEEP_LAWS_USED or _vel_scale() is None
            or not PLOT_SEEP_W_ARROWS):
        return 0.0
    _idx = np.nonzero(state_cell != "impermeable")[0]   # indices interieurs
    if SUB_ACTIVE or _tank_any:
        _ws = w_solution[:, _idx + 1]      # w applique, deja limite
        return SEEP_W_DILATE * float(np.abs(_ws).max()) / _vel_scale()
    _hs = h_solution[:, _idx + 1]
    _ws = np.zeros_like(_hs)
    for _lname in SEEP_LAWS_USED:
        _mm = law_cell[_idx] == _lname
        if not _mm.any():
            continue
        _ws[:, _mm] = PORAL_LAWS[_lname](_hs[:, _mm], k_cell[_idx][_mm],
                                         phi_cell[_idx][_mm],
                                         e_cell[_idx][_mm],
                                         cd_cell[_idx][_mm],
                                         hb_cell[_idx][_mm])
    np.minimum(_ws, _hs / dt, out=_ws)
    return SEEP_W_DILATE * float(np.abs(_ws).max()) / _vel_scale()

def _plot_seep_arrows(ax, k, labeled=True):
    """Fleches verticales w, base SUR le fond (pivot=tail), sens de
    l'ecoulement, couleur de l'etat du fond. Retourne l'artist ou None."""
    if _vel_scale() is None or not PLOT_SEEP_W_ARROWS:
        return None
    _vd = _seep_vel_data(k)
    if _vd is None:
        return None
    _xs, _ws, _cols = _vd
    if _xs.size == 0:
        return None
    # v vertical : sortie (w>0) -> DOWN, entree (w<0) -> UP
    # (V0.2.9) seep_w_dilate : dilatation VISUELLE (echelle quiver
    # divisee par le facteur -> fleches SEEP_W_DILATE fois plus
    # longues), la physique affichee est inchangee.
    return ax.quiver(_xs, z_b[_xs.astype(int)], np.zeros_like(_ws),
                     -_ws, color=list(_cols), pivot="tail",
                     angles="xy", scale_units="xy",
                     scale=_vel_scale() / SEEP_W_DILATE,
                     width=0.004, headwidth=3.0, headlength=3.5,
                     zorder=4.5,
                     label=("seepage flux $w$ (bed-state colored)"
                            if labeled else None))

# (V0.2.1) VISUALISATION DE L'AQUIFERE : documente l'ecoulement poral
# sous le fond. Carte de charge ψ (quadmesh sous z_b,Sur b metres,
# palette viridis, norme FIXE calculee sur tout l'historique pour que
# le film ne clignote pas) + vecteurs vitesse de Darcy q = -K grad(ψ)
# aux centres de cellules (blanc, sous-echantillonnes en x ET en z,
# echelle propre : fleche max = 8 % de la portee x, meme convention
# que les vecteurs u). Dessine UNIQUEMENT si l'aquifere est actif
# (section [subsurface]) : sans elle, aucune difference visuelle.
_SUBQ_XSTRIDE_MIN = 15   # nb cible de colonnes flechees (~15-20)
_SUB_PSI_NORM = None     # norme ψ cachee (calculee post-simulation)

def _sub_psi_norm():
    """Norme de couleur ψ, fixe pour tout le run (lazy)."""
    global _SUB_PSI_NORM
    if _SUB_PSI_NORM is None:
        _fin = psi_solution[np.isfinite(psi_solution)]
        if _fin.size == 0:
            return plt.Normalize(vmin=0.0, vmax=1.0)
        _SUB_PSI_NORM = plt.Normalize(vmin=float(_fin.min()),
                                      vmax=float(_fin.max()))
    return _SUB_PSI_NORM

_SUB_Q_SCALE = None      # echelle quiver Darcy cachee

def _sub_q_scale():
    """Echelle fleches q = -K grad(ψ) : max|q| (estime sur ~50
    instants repartis dans l'historique) -> 8 % de la portee x."""
    global _SUB_Q_SCALE
    if _SUB_Q_SCALE is None:
        _vmax = 0.0
        if psi_solution.size:
            for _kk in range(0, Nt, max(1, Nt // 50)):
                _vmax = max(_vmax,
                            _sub_darcy_field(_kk, want_max=True))
        _vmax = _vmax if _vmax > 0.0 else 1e-12
        _SUB_Q_SCALE = _vmax / (_SUBQ_ARWMAX * (x.max() - x.min()))
    return _SUB_Q_SCALE

_SUBQ_ARWMAX = 0.08

def _sub_darcy_field(k, want_max=False):
    """Champ de vitesse de Darcy aux centres de cellules a l'instant k.
    qx = -K dψ/dx (diff. centrees, decentrees aux bords), qz = -K dψ/dz.
    want_max -> renvoie max|q| sur l'instant (sinon le quad complet)."""
    _psi = psi_solution[k]
    _qx = np.zeros_like(_psi); _qz = np.zeros_like(_psi)
    if _psi.shape[0] > 2:
        _qx[1:-1, :] = -SB_K * (_psi[2:, :] - _psi[:-2, :]) / (2.0 * dx)
        _qx[0, :] = -SB_K * (_psi[1, :] - _psi[0, :]) / dx
        _qx[-1, :] = -SB_K * (_psi[-1, :] - _psi[-2, :]) / dx
    if SB_J > 1:
        _qz[:, 1:-1] = -SB_K * (_psi[:, 2:] - _psi[:, :-2]) / (2.0 * SB_dz)
        _qz[:, 0] = -SB_K * (_psi[:, 1] - _psi[:, 0]) / SB_dz
        _qz[:, -1] = -SB_K * (_psi[:, -1] - _psi[:, -2]) / SB_dz
    if SB_VAD:
        _qx[SB_DRY] = 0.0
        _qz[SB_DRY] = 0.0
    if want_max:
        return float(np.maximum((_qx ** 2 + _qz ** 2), 0.0).max() ** 0.5) \
            if _qx.size else 0.0
    return _qx, _qz

def _plot_subsurface(ax, k, labeled=True):
    """Carte ψ + vecteurs Darcy de l'aquifere sous le fond a l'instant
    k. Retourne (quadmesh, quiver) pour que le film puisse les
    retirer, ou None si aquifere inactif."""
    if not SUB_ACTIVE or not PLOT_GW_SHOW:
        return None
    _psi = psi_solution[k]
    # quadgrid : colonnes = noeuds centres, bords aux demi-mailles ;
    # Z suit z_b (toit = z_b, base = z_b - b), dz regulier.
    _xr = np.concatenate(([x[0] - 0.5 * dx],
                          0.5 * (x[:-1] + x[1:]),
                          [x[-1] + 0.5 * dx]))
    _zbr = np.concatenate(([z_b[0]],
                           0.5 * (z_b[:-1] + z_b[1:]),
                           [z_b[-1]]))
    _Xq, _Zq = np.meshgrid(_xr, np.arange(SB_J + 1) * SB_dz, indexing="ij")
    _Zq = (_zbr - SB_B)[:, None] + np.arange(SB_J + 1)[None, :] * SB_dz
    _cmap_psi = plt.get_cmap("viridis").copy()
    _cmap_psi.set_bad(color=(0.93, 0.93, 0.93))   # vadose sec = gris
    quad = ax.pcolormesh(_Xq, _Zq, _psi, shading="flat",
                         cmap=(_cmap_psi if SB_VAD else "viridis"),
                         norm=_sub_psi_norm(),
                         alpha=0.9, zorder=1.0,
                         label=(r"aquifer $\psi$ (Darcy) field"
                                if labeled else None))
    # vecteurs Darcy : sous-echantillonnage x ~ _SUBQ_XSTRIDE_MIN et
    # 3 rangees en z (bas, milieu, haut) pour rester lisible
    # (V0.2.9) gw_arrow_cols : nombre CIBLE de colonnes flechees
    # (defaut 15 = _SUBQ_XSTRIDE_MIN historique) ; gw_arrows = false
    # -> PAS de vecteurs Darcy (quiv = None), la carte psi reste.
    if PLOT_GW_ARROWS:
        _qx, _qz = _sub_darcy_field(k)
        _stx = max(1, Nx // max(1, PLOT_GW_ARROW_COLS))
        _ix = np.arange(_stx // 2, Nx, _stx)
        _jz = sorted(set(np.linspace(0, SB_J - 1,
                                     min(SB_J, 3)).astype(int).tolist()))
        _IX, _JZ = np.meshgrid(_ix, _jz, indexing="ij")
        _zc = (z_b[_IX] - SB_B) + (_JZ + 0.5) * SB_dz
        quiv = ax.quiver(x[_IX], _zc, _qx[_IX, _JZ], _qz[_IX, _JZ],
                         color="white", pivot="tail", angles="xy",
                         scale_units="xy", scale=_sub_q_scale(),
                         width=0.004, headwidth=3.0, headlength=3.5,
                         zorder=4.6,
                         label=("aquifer Darcy velocity $q=-K\\nabla\\psi$"
                                if labeled else None))
    else:
        quiv = None
    return quad, quiv

txt_features = (
    "MODEL FEATURES\n"
    "---------------\n"
    f"  g = {g:.2f} m/s²   n = {n}\n"
    f"  L = {L:g} m   dx = {dx:g} m   Nx = {Nx}   dt = {dt:g} s   T = {T:g} s   Nt = {Nt}\n"
    f"  IC : {IC_NAME}    BC : {BC_LEFT_NAME} / {BC_RIGHT_NAME}\n"
    f"  scheme : {SOLVER_NAME}"
    + (f" (limiter {LIMITER_NAME})" if SOLVER_NAME == "muscl" else "")
    + "\n"
    f"  bed : z_b min {z_b.min():.2f} m, max {z_b.max():.2f} m"
    f" (slope {(z_b[-1] - z_b[0]) / (x[-1] - x[0]):+.4f})\n"
    f"  seepage : {_seep_txt}\n"
  f"  subsurface : {_sub_txt}\n"
)
print("=" * 70)
print(TITLE)
if RUN_DESCRIPTION:
    # (V0.1.34) description entre les deux lignes ==== : une ligne
    # vide sous le titre, puis le texte re-coupe a 80 colonnes.
    print()
    print(textwrap.fill(RUN_DESCRIPTION, width=80))
print("=" * 70)
print()
print(txt_features, end="")

# ---- (V0.1.33) Section RUN MONITORING : meme convention que les ----
# autres sections CLI (ligne vide avant, titre, tirets). Imprimee
# AVANT la boucle temporelle ; les lignes de suivi ([RUN], [FIG],
# [MOV]) arrivent chronologiquement en dessous, et les sections de
# resultats (SUMMARY, SHORE DYNAMICS) ne s'affichent qu'une fois le
# monitoring termine.
print()
print("RUN MONITORING")
print("---------------")

_T_SIM0 = time.perf_counter()
# (V0.1.42) tag OUVERT au debut de l'action, solde a la completion :
# on voit l'action en cours pendant qu'elle tourne.
sys.stdout._stream.write("  [RUN] ")
sys.stdout._stream.flush()
for k in range(1, Nt):
    h, q = step(h, q, t[k-1])

    # ---- (V0.1.43) BOTTOM SEEPAGE : puits/source par l'interface de fond
    # MASSE SEULEMENT : q (donc hu) n'est JAMAIS touche (decision
    # Frederic) ; l'eau retiree n'emporte pas de momentum horizontal.
    # Splitting d'ordre 1, une fois par pas complet (apres le schema
    # hyperbolique ET la friction), le coeur reste intouchable :
    # seepage inactif => bit a bit historique.
    # Limiteur de conservation : la SORTIE est bornee par l'eau
    # disponible (w dt <= h, jamais de h negatif) ; l'ENTREE (w < 0)
    # n'est pas bornee a ce stade. Cellules seches inactives (h >
    # H_DRY), cellules decouvertes impermeables, ghosts jamais.
    if SEEP_ACTIVE:
        w = np.zeros(Nx - 2)
        h_int = h[1:-1]
        _wet = h_int > H_DRY
        if SUB_ACTIVE:
            # (V0.2.0) COUPLAGE AQUIFERE : l'elliptique est resolue
            # tous les SB_EVERY pas (warm start) ; entre deux solves,
            # l'echange reutilise le dernier ψ avec le η COURANT.
            # Les noeuds porous sont pilotés par l'aquifere (remplace
            # la loi darcy locale) ; les autres etats gardent leur loi.
            # L'ENTREE peut desormais remplir une cellule quasi seche
            # (limitation V0.1.47 levee) : le limiteur ne borne que
            # la SORTIE.
            _eta_arr = z_b + h
            if (k - 1) % SB_EVERY == 0:
                _SUB_FUNCS[0](_eta_arr)      # _sub_solve
            w += _SUB_FUNCS[1](_eta_arr)     # _sub_exchange
            for _lname in SEEP_LAWS_USED:
                m = _wet & (law_cell == _lname) \
                    & (state_cell != "porous")
                if m.any():
                    w[m] = PORAL_LAWS[_lname](h_int[m], k_cell[m],
                                              phi_cell[m], e_cell[m],
                                              cd_cell[m], hb_cell[m])
        else:
            for _lname in SEEP_LAWS_USED:
                m = _wet & (law_cell == _lname)
                if m.any():
                    w[m] = PORAL_LAWS[_lname](h_int[m], k_cell[m],
                                              phi_cell[m], e_cell[m],
                                              cd_cell[m], hb_cell[m])
        np.minimum(w, h_int / dt, out=w)
        # (V0.2.3) TANK-RESERVOIR : le volume OFFERT ce pas est
        # dt dx sum(w) ; on n'accepte que la place restante. Cave
        # PLEINE -> w = 0 sur ses noeuds (fond RIGIDE, ni accepter
        # ni restituer). Dernier pas partiel : w homothetiquement
        # reduit (la physique de membrane est inchangee, on borne
        # le volume). w >= 0 en chute libre, pas de puits inverse.
        for _ci, (_cmask, _vmax) in enumerate(TANK_SEGS):
            _free = _vmax - TANK_S[_ci]
            if _free <= 0.0:
                w[_cmask] = 0.0
                continue
            _dS = dt * dx * float(w[_cmask].sum())
            if _dS > _free:
                w[_cmask] *= _free / _dS
                _dS = _free
            if _dS > 0.0:
                TANK_S[_ci] += _dS
                if TANK_S[_ci] >= _vmax - 1e-12:
                    TANK_S[_ci] = _vmax
                    TANK_FULL[_ci] = True
                    tank_events.append(
                        f"[TANK] t = {t[k]:.1f} s  tank {_ci} PLEIN "
                        f"(stockage {_vmax * WIDTH:g} m³) -> fond rigide")
        h_int -= dt * w
        _dry = h_int <= H_DRY
        h_int[_dry] = 0.0
        q_int = q[1:-1]
        q_int[_dry] = 0.0
        seep_net += dt * dx * float(w.sum())
        _pos = w > 0.0
        for _st in ("porous", "open"):
            _ms = _pos & (state_cell == _st)
            if _ms.any():
                seep_out[_st] += dt * dx * float(w[_ms].sum())
        if SUB_ACTIVE or _tank_any:
            # bilan aquifere (quasi-statique : lat + bot + top ~ 0)
            if SUB_ACTIVE:
                _lat_now, _bot_now, _top_now = _SUB_FUNCS[2](_eta_arr)
                SUB_ACC_LAT += dt * _lat_now
                SUB_ACC_BOT += dt * _bot_now
                SUB_ACC_TOP += dt * _top_now
                psi_solution[k] = (np.where(SB_DRY, np.nan, SB_psi)
                                   if SB_VAD else SB_psi)
            # (V0.2.5) w applique stocke si aquifere OU tank
            w_solution[k, 1:-1] = w

    # ---- CFL check inside the loop (safety) ----
    cfl = (np.abs(dry_safe_u(q, h)) + np.sqrt(g * h)).max() * dt / dx
    if not (cfl < 1.0):   # NaN-safe (DEV WET/DRY) : un NaN ne passe plus
        raise RuntimeError(f"CFL = {cfl:.2f} at step {k}: reduce dt.")

    # ---- FLASH : instrumente les pics de vitesse (seuil U_FLASH) ----
    # (V0.1.31) collecte MEMOIRE uniquement : aucun affichage console
    # en direct ; les details individuels partent dans le log
    # notifications en fin de run.
    if U_FLASH > 0.0:
        u_now = np.abs(dry_safe_u(q, h))
        if u_now.max() > U_FLASH:
            i = int(np.argmax(u_now))
            _fl = (f"[FLASH] t = {t[k]:.1f} s  x = {x[i]:.0f} m  "
                   f"h = {h[i]:.2e} m  q = {q[i]:.2e}  "
                   f"u = {u_now[i]:.2f} m/s")
            flash_events.append(_fl)

    h_solution[k] = h
    u_solution[k] = dry_safe_u(q, h)
    eta_solution[k] = z_b + h





_T_SIM1 = time.perf_counter()
# (V0.1.42) solde du tag [RUN] ouvert au debut de la simulation.
sys.stdout._stream.write(f"simulation done ({_T_SIM1 - _T_SIM0:.1f} s)\n")
# Synthese FLASH pour la review (une ligne) : les details
# individuels vivent dans le log notifications (si export actif).
if flash_events:
    if FLAG_LOG_EXPORT:
        print(f"  [FLASH] {len(flash_events)} flash(s) u > {U_FLASH:g} m/s "
              f"-> individual details in the notifications log")
    else:
        print(f"  [FLASH] {len(flash_events)} flash(s) u > {U_FLASH:g} m/s "
              f"(log notifications desactive : details non conserves)")
# (V0.2.3/V0.2.6) tanks : etat final apres le run (en m³ TOTAUX).
if _tank_any:
    print(f"  [TANK] {sum(TANK_FULL)}/{len(TANK_SEGS)} tank(s) plein(s)"
          f" -> stocke {sum(TANK_S) * WIDTH:.3f} / "
          f"{sum(_c[1] for _c in TANK_SEGS) * WIDTH:.3f} m³"
          + (f" (details dans le log notifications)"
             if tank_events and FLAG_LOG_EXPORT else ""))
else:
    # (V0.1.40) ligne FLASH explicite meme a zero : les 4 lignes
    # RUN/FLASH/FIG/MOV sont toujours presentees et soldees.
    print(f"  [FLASH] 0 flash(s) u > {U_FLASH:g} m/s")

# ----------------------------------------------------------------------
# Front tracking: steepest-slope point of the propagating wave front
# ----------------------------------------------------------------------
# At each stored time step, the front is identified as the interior cell
# where the free surface eta = z_b + h has the steepest slope |d(eta)/dx|.
# The first N_EXCLUDE cells at each boundary are excluded from the
# search: they contain the frozen-edge reservoir, whose permanent slope
# artefact would otherwise always win. The front speed is a windowed
# finite difference of the front position over the last W_SPEED steps
# (SI units: x in m, t in s, so v is in m/s).
# N_EXCLUDE / W_SPEED viennent du TOML ([trackers]).
i_front = np.zeros(Nt, dtype=int)
x_front = np.zeros(Nt)
v_front = np.zeros(Nt)
for k in range(Nt):
    deta = np.abs(np.gradient(eta_solution[k], x))
    lo, hi = N_EXCLUDE, Nx - N_EXCLUDE
    i_front[k] = lo + int(np.argmax(deta[lo:hi]))
    x_front[k] = x[i_front[k]]

# Monotone filter (ratchet): the discrete argmax can vibrate by ±1 cell
# from step to step; keeping only the most advanced (rightmost) position
# suppresses this artificial horizontal vibration. NB: valid for a
# right-going front (the intended use here); a left-going or reflected
# wave would require a different filter.
x_front = np.maximum.accumulate(x_front)

for k in range(1, Nt):
    k0 = max(0, k - W_SPEED)
    v_front[k] = (x_front[k] - x_front[k0]) / (t[k] - t[k0])

# ----------------------------------------------------------------------
# SUITE DE TRACKING DES FRONTS (chantier TRACKER, V0.1.18) : trois
# définitions du « front », mesurées chacune pour ce qu'elle est —
# le tracker « pente max » seul avait deux artefacts documentés
# (FO1 : point de pente max qui recule relativement à la crête quand
# l'onde raidit ; FO2 : moyenne fenêtrée polluée par le transitoire
# initial et l'épinglage au bord après sortie, 3,40 mesuré vs 4,28
# réel). TOUT est post-run : la boucle est identique bit à bit.
#  * P (pente, inchangé) : argmax |d(eta)/dx| + ratchet — pensé pour
#    le front de run-up du banc MU, gardé pour continuité.
#  * C (crête) : max de eta avec raffinement sous-cellule PARABOLIQUE
#    (3 points) : pas de vibration cellulaire -> PAS de ratchet, suit
#    naturellement une réflexion (vitesse qui change de signe).
#  * S (seuil) : dernier franchissement (côté droit) du niveau
#    eta_level = baseline eta(0) + THR_FRACTION x amplitude eta(0)
#    (pied d'onde pour THR_FRACTION = 0.10), interpolé
#    sous-cellule — même famille que shoreline_x. Pour un bore, le
#    franchissement du niveau EST le front (mesure
#    4,26-4,28 sur FO2, cf. instrumentation du chantier FORCAGES).
#  * célérités : RÉGRESSION LINÉAIRE x(t) sur la fenêtre ACTIVE de
#    chaque trajectoire (le track a bougé d'au moins une cellule,
#    pas encore épinglé au bord droit) — remplace la moyenne des
#    vitesses fenêtrées sur tout le run.
# ----------------------------------------------------------------------
_wet0 = h_solution[0] > H_WET      # cellules mouillées (calibration)
x_crest_t = np.full(Nt, np.nan)
for k in range(Nt):
    row = eta_solution[k]
    lo, hi = N_EXCLUDE, Nx - N_EXCLUDE
    _wet = h_solution[k] > H_WET    # crête = max de eta SUR L'EAU :
    _cand = np.where(_wet[lo:hi], row[lo:hi], -np.inf)
    i = lo + int(np.argmax(_cand))
    if 0 < i < Nx - 1:
        y0, y1, y2 = row[i - 1], row[i], row[i + 1]
        den = y0 - 2.0 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0.0 else 0.0
        off = min(max(off, -0.5), 0.5)
        x_crest_t[k] = x[i] + off * dx
    else:
        x_crest_t[k] = x[i]

_lo, _hi = N_EXCLUDE, Nx - N_EXCLUDE
# Niveau calibré sur les cellules MOUILLÉES : sur la pente, eta = z_b
# des cellules sèches (jusqu'à +2 m) détruirait la calibration.
# Pied d'onde (THR_FRACTION = 0.10) : le track S vit tant que l'onde
# se tient un peu au-dessus de la baseline, même après scission.
# (V0.1.37) DEGENERESCENCE "domaine sous H_WET" (attrapee par le
# test repos 5, h = 0.02 m < H_WET partout) : si AUCUNE cellule
# n'est resolue au repos, le masque de calibration est VIDE ->
# .max() sur tableau vide = crash. Retombee propre : calibration
# sur l'interieur EXISTANT (> H_DRY). Au repos l'amplitude est
# nulle -> niveau = baseline (degenerescence deja gerree).
if not _wet0[_lo:_hi].any():
    _wet0 = np.zeros_like(h_solution[0], dtype=bool)
    _wet0[_lo:_hi] = h_solution[0][_lo:_hi] > H_DRY
    print("[TRACK] no cell above H_WET at rest "
          "-> S calibration on interior cells above H_DRY")
_e_wet0 = eta_solution[0][_lo:_hi][_wet0[_lo:_hi]]
# Niveau S = NIVEAU DE REPOS + THR_FRACTION x AMPLITUDE (mouillees).
# DEGENERESCENCE (retour amp 0.4 de Frédéric) : CI d'amplitude NULLE
# (uniform_depth, lac au repos) -> l'amplitude a t=0 est nulle ->
# niveau = baseline EXACTE -> franchissements bruites partout. Recalage
# sur l'amplitude DU RUN (post-traitement : l'information future est
# disponible). NB : on cale sur le DEPASSEMENT AU-DESSUS du niveau de
# repos (pas sur le range min..max du run, qui mettrait le niveau SOUS
# la baseline et ferait suivre les CREUX — cf. version intermediaire
# degeneree de V0.1.25, c_thr = bruit 1,4).
# (V0.2.0) BUGFIX : IC lit SEC (aucune cellule mouillee au repos,
# cas exfiltration subsurface) -> _e_wet0 vide et max() plantait.
# On calibre alors sur les cellules mouillees dues au RUN ; un run
# entierement sec retombe sur le niveau du fond.
if _e_wet0.size == 0:
    _wr = np.where(h_solution[:, _lo:_hi] > H_DRY,
                   eta_solution[:, _lo:_hi], np.nan)
    if bool(np.isfinite(_wr).any()):
        _e_wet0 = np.array([float(np.nanmin(_wr)),
                            float(np.nanmax(_wr))])
    else:
        _e_wet0 = np.array([float(z_b[_lo:_hi].min())])
if float(_e_wet0.max() - _e_wet0.min()) < 1e-3:
    # (V0.1.37) meme vigilance sur le RUN : si le run entier reste
    # sous H_WET (film), calibrer sur les cellules EXISTANTES
    # (> H_DRY) sinon _eta_wet_run serait tout-NaN.
    _h_ref = H_WET if (h_solution[:, _lo:_hi] > H_WET).any() else H_DRY
    _eta_wet_run = np.where(h_solution[:, _lo:_hi] > _h_ref,
                            eta_solution[:, _lo:_hi], np.nan)
    _e_amp = float(np.nanmax(_eta_wet_run) - _e_wet0.min())
else:
    _e_amp = float(_e_wet0.max() - _e_wet0.min())
eta_level = float(_e_wet0.min() + THR_FRACTION * _e_amp)

def _threshold_x(row, h_row, level):
    """Position interpolée du DERNIER franchissement (droite) du
    niveau eta = level sur l'intérieur MOUILLÉ, ou None."""
    row = np.where(h_row > H_WET, row, -np.inf)   # sec = sous le niveau
    above = row > level
    idx = np.nonzero(above[:-1] != above[1:])[0]
    idx = idx[(idx >= _lo - 1) & (idx < _hi - 1)]
    if idx.size == 0:
        return None
    i = int(idx[-1])
    e0, e1 = row[i], row[i + 1]
    if e0 == e1:
        return x[i] + 0.5 * dx
    return x[i] + (level - e0) / (e1 - e0) * dx

x_thr_t = np.full(Nt, np.nan)
for k in range(Nt):
    xs = _threshold_x(eta_solution[k], h_solution[k], eta_level)
    if xs is not None:
        x_thr_t[k] = xs

def _fit_speed(x_track):
    """(célérité, t_debut, t_fin) par régression linéaire de la
    trajectoire sur sa fenêtre ACTIVE : après le premier mouvement
    d'une cellule, avant l'épinglage au bord droit. NaN si trop peu
    de points."""
    xs = np.asarray(x_track)
    ks = np.nonzero(np.isfinite(xs))[0]
    if ks.size < 3:
        return np.nan, np.nan, np.nan
    x_start = xs[ks[0]]
    x_max_trackable = x[Nx - 1 - N_EXCLUDE]
    moved = ks[xs[ks] > x_start + 0.5 * dx]
    k1 = int(moved[0]) if moved.size else int(ks[0])
    not_pinned = ks[xs[ks] < x_max_trackable - 0.5 * dx]
    k2 = int(not_pinned[-1]) if not_pinned.size else int(ks[-1])
    # COUPURE au PREMIER ÉPINGLAGE au bord droit : une fois le track
    # arrivé à x_max_trackable, il ne bouge plus (sortie du domaine)
    # — tout ce qui suit (phase épinglée, puis téléportation vers un
    # résidu) n'est plus le front. Sans cette coupure, la phase
    # épinglée (p.ex. crête FO1 t 25-31 s) DILUE le fit (2,89 au
    # lieu de ~3,8). Une réflexion lente qui N'ATTEINT PAS le bord
    # n'est pas concernée (elle reste < x_max_trackable).
    _first_pin = ks[xs[ks] >= x_max_trackable - 0.5 * dx]
    if _first_pin.size:
        k2 = min(k2, int(_first_pin[0]))
    # COUPURE au premier saut ARRIÈRE > 2 cellules : à la sortie du
    # domaine, le track (seuil) se rabat sur le franchissement suivant
    # (p.ex. le bord de la raréfaction) — ce n'est plus le front, on
    # arrête le fit là. Une réflexion lente (< 2 cellules/pas, crête)
    # n'est PAS coupée : son recul est physique.
    _d = xs[ks[1:]] - xs[ks[:-1]]
    _back = np.nonzero(_d < -2.0 * dx)[0]
    if _back.size:
        k2 = min(k2, int(ks[_back[0]]))
        # si la coupure laisse une fenêtre vide, la série est AMBIGUE
        # (le track a téléporté dès son premier segment, p.ex. cas
        # gaussienne/fond pentu : le track saute entre l'onde gauche et
        # l'onde droite) -> PAS de célérité mesurable, pas de fallback
        # sur la série complète (qui donnerait un fit sans signification)
        if k2 <= k1 or (t[k2] - t[k1]) < 1.0:
            # fenêtre vide ou < 1 s de données : célérité non mesurable
            return np.nan, np.nan, np.nan
    if k2 <= k1:
        k1, k2 = int(ks[0]), int(ks[-1])
    # (V0.1.48) NaN-ROBUSTESSE : la fenetre peut contenir des NaN entre
    # deux points finis (front perdu au passage d'un trou seepage :
    # x = none -> NaN au milieu de la serie). OpenBLAS renvoie nan
    # silencieusement, mais MKL plante (DGELSD -> "SVD did not
    # converge"). On ne fit donc que les points FINIS de la fenetre.
    # Sans NaN dans la fenetre : comportement identique bit a bit.
    _fin = np.isfinite(xs[k1:k2 + 1])
    if _fin.sum() < 3 or (t[k1:k2 + 1][_fin][-1]
                          - t[k1:k2 + 1][_fin][0]) < 1.0:
        return np.nan, np.nan, np.nan
    c = float(np.polyfit(t[k1:k2 + 1][_fin], xs[k1:k2 + 1][_fin], 1.0)[0])
    return c, float(t[k1:k2 + 1][_fin][0]), float(t[k1:k2 + 1][_fin][-1])

c_crest, t_c1, t_c2 = _fit_speed(x_crest_t)
c_thr,   t_s1, t_s2 = _fit_speed(x_thr_t)
c_slope, t_p1, t_p2 = _fit_speed(x_front)

def _fit_msg(c, t1, t2):
    """Ligne de bilan d'un tracker : celerite + fenetre de fit, ou
    mention explicite quand la serie est ambigue (nan)."""
    if np.isfinite(c):
        return f"c = {c:.2f} m/s (fit t {t1:.0f}-{t2:.0f} s)"
    return "c = nan m/s (ambiguous/teleporting series)"
# affichage NaN-safe de la position finale du seuil : le dernier
# franchissement peut avoir disparu (réservoir vidé, domaine sorti)
_xs_thr_fin = x_thr_t[-1]
_xs_thr_msg = (f"x = {_xs_thr_fin:.1f} m"
               if np.isfinite(_xs_thr_fin) else "x = none at T")

# ----------------------------------------------------------------------
# Total fluid volume in the domain
# ----------------------------------------------------------------------
# The requested quantity is the bed -> free surface distance, i.e. the
# water depth h (NOT h + eta: eta = z_b + h is an absolute elevation).
# V(t) = integral of h dx ≈ dx * sum(h_i): the h_i are finite-volume
# cell averages, so the rectangle rule is exact for the discrete state.
# In 1D this is a volume per unit width (m²).
# Cellules de bord EXCLUES (correction du 16e retour de Frédéric) :
# les cellules 0 et -1 contiennent des états GHOST (miroir de la CL),
# pas de l'eau physique — les sommer gonflait le volume d'une colonne
# fantôme qui respire à chaque passage d'onde sur le mur (bosse de
# ~0,2 m² puis retour, oscillations ~0,01 : GE4). Avec FE, la masse
# des cellules INTÉRIEURES (1..-2) est conservée exactement en mur/mur
# (Fh = 0 de bord) : ce volume intérieur doit être constant au bruit
# machine (~1e-11 relatif) — c'est le diagnostic de conservation.
volume = dx * h_solution[:, 1:-1].sum(axis=1)   # shape (Nt,), SI: m²

# ---- AUDIT des bords (chantier C) : volume et énergie de vague
# traversant chaque bord, recalculés depuis les états stockés. Les
# cellules 0 et Nx-1 portent EXACTEMENT l'état imposé par la CL au
# temps t_k (le pas volume ne met à jour que l'intérieur) : le flux
# d'interface recalculé ici est celui du solveur. Convention de signe :
# Fh > 0 = vers la droite, donc INJECTION par la gauche si Fh_left > 0,
# SORTIE par la droite si Fh_right > 0.
# Énergie de vague (lit plat, forme conservative du SW horizontal) :
# P = u·(½hu² + gh²) = Fh·(u²/2 + g·h). Sur pente : DIAGNOSTIC
# seulement (terme source du lit non compté) — les essais de
# validation du wave-maker sont sur fond plat.
if "wavemaker" in (BC_LEFT_NAME, BC_RIGHT_NAME):
    def _mass_flux_edge(hs, us, il, ir):
        """Flux de masse HLL (reconstruction hydrostatique incluse)
        à l'interface il|ir, tous pas stockés. us = vitesses stockées."""
        ul = us[:, il]
        ur = us[:, ir]
        zst = max(z_b[il], z_b[ir])
        hl = np.maximum(0.0, hs[:, il] + z_b[il] - zst)
        hr = np.maximum(0.0, hs[:, ir] + z_b[ir] - zst)
        fhl, _ = hll_flux(hl, ul, hr, ur)
        return fhl                       # (Nt,), m²/s

    _Fh_left = _mass_flux_edge(h_solution, u_solution, 0, 1)
    _Fh_right = _mass_flux_edge(h_solution, u_solution, Nx - 2, Nx - 1)
    _dt_half = 0.5 * dt
    _dV_left = np.concatenate(
        ([0.0], _dt_half * (_Fh_left[1:] + _Fh_left[:-1])))
    _dV_right = np.concatenate(
        ([0.0], _dt_half * (_Fh_right[1:] + _Fh_right[:-1])))
    V_in_left = float(_dV_left[_dV_left > 0].sum())
    V_abs_left = float(-_dV_left[_dV_left < 0].sum())
    V_out_right = float(_dV_right[_dV_right > 0].sum())
    # énergie de vague au bord gauche
    _uL0 = u_solution[:, 0]
    _hL0 = h_solution[:, 0]
    _P_left = _Fh_left * (_uL0 ** 2 / 2.0 + g * _hL0)
    _dE_left = np.concatenate(
        ([0.0], _dt_half * (_P_left[1:] + _P_left[:-1])))
    E_inj_left = float(_dE_left[_dE_left > 0].sum())
    E_abs_left = float(-_dE_left[_dE_left < 0].sum())
    _wm_txt = (
        f"  WM  : {WAVEMAKER_TYPE}, "
        + (f"hs {cfg['wavemaker']['hs']:g} m, "
           f"tp {cfg['wavemaker']['tp']:g} s, "
           f"gamma {cfg['wavemaker'].get('gamma', 3.3):g}, "
           f"n_comp {int(cfg['wavemaker'].get('n_comp', 50))}, "
           f"seed {int(cfg['wavemaker'].get('seed', 0))}, "
           if WAVEMAKER_TYPE == "jonswap-original"
           else f"amp {WAVEMAKER_AMP:g} m, ")
        + f"T {WAVEMAKER_T0:g}-{WAVEMAKER_TEND:g} s, "
        f"mode {WAVEMAKER_MODE}\n"
        f"         left BC : V in {V_in_left:+.2f} m² | "
        f"V out {V_abs_left:.2f} m² | "
        f"net {V_in_left - V_abs_left:+.2f} m²"
        + ("   (out = absorbed waves)" if WAVEMAKER_MODE == "sommerfeld"
           else "   (out = paddle aspiration)" if WAVEMAKER_MODE == "paddle"
           else "") + "\n"
        f"         right BC : V out {V_out_right:.2f} m²\n"
        f"         wave energy : injected {E_inj_left:.1f} J/m | "
        f"out {E_abs_left:.1f} J/m | "
        f"net {E_inj_left - E_abs_left:+.1f} J/m (remaining in the domain)\n"
    )
else:
    _wm_txt = ""

# ----------------------------------------------------------------------
# FIGURE BILAN (refonte de la visualisation) — tous les états du run
# sur un seul graphe : géométrie + une grandeur par panneau + séries
# temporelles + bloc texte entrées/bilan.
# ----------------------------------------------------------------------
# Portée du refactoring : cette section UNIQUEMENT. La simulation et
# les diagnostics ci-dessus ne sont ni modifiés ni renommés, et tout
# ce qui suit se recalcule post-run depuis les arrays déjà stockés
# (h_solution, u_solution, eta_solution, volume, x_front, v_front) :
# la boucle temporelle reste identique bit à bit. Le film sera refondu
# plus tard avec la même palette et les mêmes conventions d'états.
#
# Palette (une couleur par grandeur, partagée avec le film à venir) :
#   fond z_b : noir | eta : bleu | h : orange | u : rouge | q : vert
#   V : teal | CFL : magenta | E : violet
# Conventions d'états (arrêtées puis ajustées avec Frédéric) :
#   état initial = pointillé couleur, état final = trait plein couleur ;
#   version épurée : aucun état intermédiaire, et PAS de barre de front
#   sur la figure bilan — le front est tracé dans le film uniquement ;
#   niveau y=0 en pointillé noir.

C_BED, C_ETA, C_H, C_U, C_Q = "black", "blue", "orange", "red", "green"
C_W = "magenta"      # (V0.2.9) flux seepage w, graphe bas du film
C_VOL, C_CFL, C_ENE = "teal", "magenta", "purple"

# SEUIL_ETENDUE RETIRÉ (renoncement de Frédéric, 4 octobre 2026) :
# plus aucun filtrage d'étendue ni remplacement par zéro — toutes les
# grandeurs (z_b, h, u, q) sont tracées à leur vraie valeur, échelles
# Y toujours visibles.

# ---- Grandeurs recalculées post-run (boucle intacte) ------------------
q_solution = h_solution * u_solution                      # débit q = h*u
cfl_t = (np.abs(u_solution) + np.sqrt(g * h_solution)).max(axis=1) * dt / dx
energy = dx * np.sum(0.5 * h_solution * u_solution**2
                     + 0.5 * g * eta_solution**2, axis=1)  # E(t), J/m

# ---- Trajectoire de la ligne de rivage (criterion h = H_SHORE) ----------
x_shore_t = np.full(Nt, np.nan)
eta_shore_t = np.full(Nt, np.nan)
u_shore_t = np.full(Nt, np.nan)
for k in range(Nt):
    xs = shoreline_x(h_solution[k])
    if xs is not None:
        x_shore_t[k] = xs
        eta_shore_t[k] = np.interp(xs, x, eta_solution[k])
        # u_shore_t : vitesse instantanée de l'EAU au point de rivage
        # (interpolation sous-cellule du champ u) — palliatif n°2 de la
        # téléportation : mesure PHYSIQUE, aucune position dérivée ->
        # immunisée contre les sauts du marqueur (à opposer à
        # C_shore_x_t, cinématique du point).
        u_shore_t[k] = np.interp(xs, x, u_solution[k])

# ----------------------------------------------------------------------
# CHANTIER CALCUL_FRONT_ET_RUN-UP (phase 2, Frédéric, 8 octobre 2026) :
# grandeurs de côte dérivées de la trajectoire du rivage. Toutes les
# séries sont stockées à la résolution du run (Nt, pas dt), SANS
# lissage. NaN partout où une grandeur n'a pas de sens.
#  * ALTITUDE du rivage = eta au point de rivage (référence verticale
#    du modèle ; = z_b(x_riv) + H_SHORE à la précision de
#    l'interpolation) — série temporelle eta_shore_t.
#  * run_up (statistique) : moyenne des RUNUP_PCT % altitudes les plus
#    hautes atteintes (standard côtier « R2% »).
#  * run_up_max : altitude maximale de la série.
#  * C_shore_x, C_shore_z : célérités horizontale et verticale
#    SIGNÉES du point de rivage (différences avant, pas de lissage) ;
#    la PREMIÈRE valeur est NaN (pas de point précédent). C_shore =
#    norme = sqrt(Cx² + Cz²). ATTENTION : c'est la vitesse du POINT
#    MARQUEUR (contour h = H_SHORE), PAS la vitesse de l'eau — une
#    célérité de contour : elle mesure la dynamique seulement si le
#    contour se déplace continûment ; si le profil h est non monotone
#    (trous sous H_SHORE), le marqueur peut « téléporter ».
#  * dC_shore : amplitudes |max - min| entre extrema locaux
#    SUCCESSIFS de C_shore (« swings » du marqueur) ; une oscillation
#    dont TOUS les extrema restent sous C_SHORE_CRITIC est EXCLUE
#    (filtre des petites oscillations ; 0 par défaut = rien d'exclu).
#  * journal TELEPORT : une ligne par événement où |dx_shore| >
#    TELEPORT_CELLS*dx en un pas (marqueur ayant franchi un trou du
#    critère), avec profil h des cellules concernées -> fichier
#    SW_1D_SOLO_{VERSION_CODE}_notifications.log.
#  * C_shore_swing_mean : moyenne des dC_shore.
#  * C_shore_swing_peak : valeur de dC_shore au PIC de la
#    distribution (mode de l'histogramme à SWING_BINS boîtes).
#  * C_shore_swing_quantile : quantile à SWING_QUANTILE % des
#    dC_shore — statistique ROBUSTE : la moyenne est tirée vers
#    le haut par les sauts d'interpolation sous-cellule rares (sauts
#    ~2 cellules/pas au changement de cellule mouillée), le mode
#    (peak) donne l'oscillation typique, le quantile donne la queue
#    de distribution SANS être capturé par les valeurs extrêmes.
# ----------------------------------------------------------------------
C_shore_x_t = np.full(Nt, np.nan)
C_shore_z_t = np.full(Nt, np.nan)
C_shore_x_t[1:] = np.diff(x_shore_t) / dt
C_shore_z_t[1:] = np.diff(eta_shore_t) / dt
C_shore_t = np.sqrt(C_shore_x_t**2 + C_shore_z_t**2)

# Run-up : statistique sur les altitudes atteintes
_z = eta_shore_t[np.isfinite(eta_shore_t)]
if _z.size:
    run_up_max = float(np.max(_z))
    n_top = max(1, int(np.ceil(RUNUP_PCT / 100.0 * _z.size)))
    run_up = float(np.mean(np.sort(_z)[-n_top:]))
else:
    run_up, run_up_max = np.nan, np.nan

# dC_shore : amplitudes entre extrema locaux successifs de C_shore
dC_shore = np.array([])
_fin = np.isfinite(C_shore_t)
if int(_fin.sum()) >= 3:
    _us = C_shore_t[_fin]
    _ex = [i for i in range(1, _us.size - 1)
           if (_us[i] > _us[i - 1] and _us[i] > _us[i + 1])
           or (_us[i] < _us[i - 1] and _us[i] < _us[i + 1])]
    dC_shore = np.array([
        abs(_us[b] - _us[a]) for a, b in zip(_ex[:-1], _ex[1:])
        if max(_us[a], _us[b]) >= C_SHORE_CRITIC])
if dC_shore.size:
    C_shore_swing_mean = float(np.mean(dC_shore))
    C_shore_swing_max = float(np.max(dC_shore))
    _cnt, _edg = np.histogram(dC_shore, bins=SWING_BINS)
    _ipk = int(np.argmax(_cnt))
    C_shore_swing_peak = float(0.5 * (_edg[_ipk] + _edg[_ipk + 1]))
    C_shore_swing_quantile = float(np.quantile(dC_shore,
                                              SWING_QUANTILE / 100.0))
else:
    C_shore_swing_mean, C_shore_swing_peak = np.nan, np.nan
    C_shore_swing_max = np.nan
    C_shore_swing_quantile = np.nan

# TELEPORT : détection des téléportations du point de rivage. Le
# marqueur (contour h = H_SHORE) est réputé téléporté quand son
# INDICE DE CELLULE change de >= TELEPORT_CELLS en un pas : il a
# alors franchi au moins une cellule complète, qui ne satisfait pas
# le critère (un « trou » sous H_SHORE) — ce qu'un déplacement
# continu du contour ne peut pas faire (même rapide, il reste
# < 1 cellule par pas : cf. le retrait réel à 4,45 m/s = 0,45
# cellule/pas). NB : le saut en mètres peut être < n*dx (le marqueur
# saute d'un point interpolé à l'autre), c'est bien l'INDICE qui
# décide. Artefact de DÉFINITION (critère à niveau fixe sur profil h
# non monotone), pas un retrait physique brutal de l'eau : au même
# instant, le champ u recule doucement. Journal post-run, une ligne
# par événement, en anglais.
teleport_events = []
_cell_shore = np.full(Nt, -1, dtype=int)
_finite = np.isfinite(x_shore_t)
_cell_shore[_finite] = np.clip(
    (x_shore_t[_finite] / dx).astype(int), 0, Nx - 1).astype(int)
_dcell = np.diff(_cell_shore)
_tp = np.where(np.abs(_dcell) >= TELEPORT_CELLS)[0]
for k in _tp:
    k0, k1 = int(k), int(k) + 1
    # (V0.2.0) BUGFIX : paires impliquant un marqueur NaN (lit sec
    # au demarrage, la shoreline n'existe pas encore) -> on ignore.
    if not (np.isfinite(x_shore_t[k0]) and np.isfinite(x_shore_t[k1])):
        continue
    xs0, xs1 = x_shore_t[k0], x_shore_t[k1]
    i0 = int(min(max(xs0 / dx, 0), Nx - 1))
    i1 = int(min(max(xs1 / dx, 0), Nx - 1))
    crossed = list(range(min(i0, i1) + 1, max(i0, i1)))
    direction = "leftward" if xs1 < xs0 else "rightward"
    holes = "; ".join(
        f"cell x={x[j]:.0f} m h={h_solution[k1][j]:.4f} m"
        for j in crossed) or "none"
    teleport_events.append(
        f"[TELEPORT] t={t[k1]:.1f}s | jump {abs(xs1 - xs0):.2f} m "
        f"({abs(xs1 - xs0) / dx:.1f} cells) {direction} in dt={dt:g}s | "
        f"marker x {xs0:.2f} -> {xs1:.2f} m | "
        f"eta {eta_shore_t[k0]:.3f} -> {eta_shore_t[k1]:.3f} m | "
        f"C_shore_x {C_shore_x_t[k0]:+.2f} -> {C_shore_x_t[k1]:+.2f} m/s | "
        f"dried pocket: cell x={x[i0]:.0f} m h {h_solution[k0][i0]:.4f} -> "
        f"{h_solution[k1][i0]:.4f} m | skipped hole(s): {holes} | "
        f"landed cell x={x[i1]:.0f} m h={h_solution[k1][i1]:.4f} m | "
        f"u at marker before: {u_shore_t[k0]:+.2f} m/s | "
        f"note: fixed-level criterion artifact, water retreat is smooth")

if FLAG_LOG_EXPORT:
    with open(os.path.join(OUTPUT_PATH,
              f"SW_1D_SOLO_{VERSION_CODE}_notifications.log"), "w") as _f:
        _f.write(f"SW_1D_SOLO {VERSION_CODE} -- shoreline marker "
                 f"teleport log\n")
        _f.write(f"criterion: h = H_SHORE = {H_SHORE:g} m | detection: "
                 f"marker cell index jumps by >= {TELEPORT_CELLS:g} cells "
                 f"in one dt (dx = {dx:g} m, dt = {dt:g} s)\n")
        _f.write(f"events: {len(teleport_events)}\n")
        for _e in teleport_events:
            _f.write(_e + "\n")
        # (V0.1.30) Section FLASH : details individuels des pics de
        # vitesse (contextuels, sur conditions) -> log notifications.
        _f.write("\n")
        _f.write(f"FLASH log (u > {U_FLASH:g} m/s)\n")
        _f.write(f"events: {len(flash_events)}\n")
        for _fl in flash_events:
            _f.write(_fl + "\n")
        # (V0.2.3) Section TANK : remplissage des tanks-reservoirs.
        _f.write("\n")
        _f.write("TANK log (tanks-reservoirs [bottom_seepage] v_tank)\n")
        _f.write(f"events: {len(tank_events)}\n")
        for _cv in tank_events:
            _f.write(_cv + "\n")

# Swash : excursions horizontale et verticale du rivage sur le run
# (écart des positions max/min de la position et de l'altitude)
if _z.size:
    _xs_f = x_shore_t[np.isfinite(x_shore_t)]
    max_swash_length = float(np.max(_xs_f) - np.min(_xs_f))
    max_swash_height = float(np.max(_z) - np.min(_z))
else:
    max_swash_length, max_swash_height = np.nan, np.nan

# u_shore : ordres de grandeur de la vitesse de l'eau au rivage
# (comparer à C_shore_swing_* : ici aucune dérivation de position,
# donc pas de contamination par la téléportation du marqueur).
_ufin = u_shore_t[np.isfinite(u_shore_t)]
if _ufin.size:
    u_shore_abs_max = float(np.max(np.abs(_ufin)))
    t_u_shore_max = float(t[int(np.argmax(np.abs(u_shore_t)))])
    u_shore_abs_mean = float(np.mean(np.abs(_ufin)))
else:
    u_shore_abs_max, t_u_shore_max, u_shore_abs_mean = np.nan, np.nan, np.nan

# Bloc texte RUN-UP : encart de la figure + copie console (même
# pattern que le bloc ENTRÉES/BILAN)
ru_txt = (
    "SHORE DYNAMICS & RUN-UP\n"
    "-----------------------\n"
    f"  shoreline criterion : h = {H_SHORE:g} m | elevation = eta at shoreline\n"
    f"  run_up ({RUNUP_PCT:g} %) : {run_up:.3f} m\n"
    f"  run_up_max : {run_up_max:.3f} m\n"
    f"  max_swash_length : {max_swash_length:.2f} m\n"
    f"  max_swash_height : {max_swash_height:.3f} m\n"
    f"  C_shore_swing_mean : {C_shore_swing_mean:.4f} m/s\n"
    f"  C_shore_swing_peak : {C_shore_swing_peak:.4f} m/s"
    f" (mode, {SWING_BINS} bins)\n"
    f"  C_shore_swing_q{SWING_QUANTILE:g} : {C_shore_swing_quantile:.4f} m/s\n"
    f"  C_shore_swing_max : {C_shore_swing_max:.4f} m/s\n"
    f"  retained oscillations : {dC_shore.size}\n"
    f"  u_shore (water) : max|u| = {u_shore_abs_max:.3f} m/s"
    f" (t = {t_u_shore_max:.1f} s) | mean|u| = {u_shore_abs_mean:.3f} m/s\n"
)

# ---- Scalaires du bilan ------------------------------------------------
cfl_init = cfl_t[0]
k_cfl_max = int(np.argmax(cfl_t))
cfl_max_run, t_cfl_max = cfl_t[k_cfl_max], t[k_cfl_max]
k_u_max = np.unravel_index(np.abs(u_solution).argmax(), u_solution.shape)
u_abs_max, x_u_max, t_u_max = (np.abs(u_solution[k_u_max]),
                               x[k_u_max[1]], t[k_u_max[0]])
q_abs_max = np.abs(q_solution).max()
E0, E_final = energy[0], energy[-1]
E_dissip = 100.0 * (E0 - E_final) / E0 if E0 > 0 else 0.0

# ---- Helper : un panneau "une grandeur, un axe" ------------------------
def plot_states(ax, data, color, ylabel):
    """États d'une grandeur data(Nt, Nx) sur l'axe ax : initial
    pointillé couleur, final trait plein couleur, y=0 pointillé noir."""
    ax.plot(x, data[0], color=color, ls="--", lw=1.5, zorder=3,
            label="t = 0 s")
    ax.plot(x, data[-1], color=color, ls="-", lw=1.8, zorder=4,
            label=f"t = {T:g} s")
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel(ylabel, color=color)
    ax.tick_params(axis="y", labelcolor=color)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8)

# ---- Mise en page  -----------------------------------------
# TITLE defini dans le bloc CONFIG LOADER (version + nom du run).

_T_FIG0 = time.perf_counter()
# (V0.1.42) le post-processing a sa PROPRE ligne [POST] (il sert a la
# fois FIG et MOV, et sera etoffe plus tard) ; on solde [POST] puis on
# ouvre [FIG] pour la generation pure des figures statiques.
sys.stdout._stream.write(f"  [POST] post-processing done ({_T_FIG0 - _T_SIM1:.1f} s)\n")
sys.stdout._stream.write("  [FIG] ")
sys.stdout._stream.flush()

if PLOT_STATIC_SUMMARY:
    figBILAN = plt.figure(figsize=(16, 8), layout="constrained")
    figBILAN.suptitle(f"{TITLE} — summary", fontsize=13)
    gs_main = figBILAN.add_gridspec(1, 2, width_ratios=[1.1, 1.3])
    gs_left  = gs_main[0, 0].subgridspec(2, 1, height_ratios=[1.5, 1.0])
    gs_right = gs_main[0, 1].subgridspec(4, 1,
                                         height_ratios=[0.75, 0.75, 0.75, 1.0])
    gs_strip = gs_right[3, 0].subgridspec(1, 3)

    ax_geom  = figBILAN.add_subplot(gs_left[0, 0])
    ax_text  = figBILAN.add_subplot(gs_left[1, 0])
    ax_depth = figBILAN.add_subplot(gs_right[0, 0])
    ax_uvel  = figBILAN.add_subplot(gs_right[1, 0])
    ax_qflux = figBILAN.add_subplot(gs_right[2, 0])
    ax_vol   = figBILAN.add_subplot(gs_strip[0, 0])
    ax_cflp  = figBILAN.add_subplot(gs_strip[0, 1])
    ax_ene   = figBILAN.add_subplot(gs_strip[0, 2])

    # ---- Colonne gauche, haut : panneau géométrique ------------------------
    # Fond noir, colonne d'eau finale en bleu pâle entre fond et eta, eta
    # initial/final, y=0. (Pas de front ici : barre verticale du film
    # uniquement, décision de Frédéric.)
    ax_geom.fill_between(x, z_b, eta_solution[-1], color="lightblue",
                         alpha=0.5, zorder=0.5, label="final water column")
    ax_geom.plot(x, z_b, color=C_BED, lw=2.0, zorder=3, label="bed $z_b$")
    # (V0.1.49) surlignage seepage autour du fond, couleur par condition
    _plot_seep_bands(ax_geom)
    # (V0.1.50) vecteurs vitesse u a l'etat final, mi-colonne d'eau
    _plot_vel_arrows(ax_geom, -1)
    # (V0.1.51) fleches verticales de fuite w, base sur le fond
    _plot_seep_arrows(ax_geom, -1)
    # (V0.2.1) documentation de l'ecoulement poral : carte ψ + vecteurs
    # Darcy dans l'aquifere sous le fond (rien si section absente)
    _sub_art = _plot_subsurface(ax_geom, -1)
    if _sub_art is not None:
        ax_geom.figure.colorbar(_sub_art[0], ax=ax_geom, pad=0.01,
                                shrink=0.85, label=r"$\psi$ [m]")
    ax_geom.plot(x, eta_solution[0], color=C_ETA, ls="--", lw=1.5,
                 zorder=4, label="$\\eta$ initial (t = 0 s)")
    ax_geom.plot(x, eta_solution[-1], color=C_ETA, ls="-", lw=1.8,
                 zorder=4, label=f"$\\eta$ final (t = {T:g} s)")
    # Front : aucune barre sur la figure bilan (film uniquement).
    # Rivage : cercle rouge sur l'état FINAL (criterion h = H_SHORE).
    if np.isfinite(x_shore_t[-1]):
        ax_geom.plot([x_shore_t[-1]], [eta_shore_t[-1]], marker="o",
                     ms=11, mfc="none", mec="red", mew=1.8, zorder=6,
                     label=f"final shoreline ($h$ = {H_SHORE:g} m)")
    # Interfaces ordre 2 <-> 1 finales (H_WET) : segments verticaux sur eta
    if PLOT_INFO_H_WET:
        _xsF, _ysF = _wet_segments(h_solution[-1])
        if _xsF:
            ax_geom.plot(_xsF, _ysF, color=C_ETA, lw=1.5, zorder=5.5,
                         label="order 2$\\to$1 final ($h<h_{wet}$)")
    # Front final (pente max) : petit rectangle plein sur eta
    if PLOT_INFO_H_SLOPE:
        _xfF = x_front[-1]
        ax_geom.plot([_xfF], [np.interp(_xfF, x, eta_solution[-1])],
                     marker="s", ms=6, ls="none", color=C_ETA, zorder=5.6,
                     label="final front P (max slope)")
        if np.isfinite(x_crest_t[-1]):
            _xcF = x_crest_t[-1]
            ax_geom.plot([_xcF], [np.interp(_xcF, x, eta_solution[-1])],
                         marker="^", ms=6, ls="none", color="purple",
                         zorder=5.7, label="final crest C (max $\\eta$ on water)")
        if np.isfinite(x_thr_t[-1]):
            ax_geom.plot([x_thr_t[-1]], [eta_level],
                         marker="*", ms=10, ls="none", color="orange",
                         zorder=5.8,
                         label=(f"final threshold S ($\\eta$ = "
                                f"{eta_level:.2f} m, "
                                f"{THR_FRACTION:.0%} of amp.)"))
    ax_geom.axhline(0, color="black", ls="--", lw=0.8)
    ax_geom.set_xlabel("x [m]")
    ax_geom.set_ylabel("elevation [m]")
    ax_geom.set_title("Geometry: bed $z_b$, free surface $\\eta$")
    # (V0.1.51) marge sous le fond pour les fleches de fuite w ;
    # (V0.2.1) marge AQUIFERE (b metres) pour la carte ψ
    ax_geom.set_ylim(float(z_b.min())
                     - _seepw_depth()
                     - (SB_B if (SUB_ACTIVE and PLOT_GW_SHOW) else 0.0) - 0.3,
                     max(float(eta_solution.max()), 0.0) + 0.5)
    ax_geom.grid(True, linestyle=":", alpha=0.5)
    ax_geom.legend(loc="best", ncol=2, fontsize=8)

    # ---- Colonne gauche, bas : bloc texte entrées / bilan ------------------
    # Le même bloc est AFFICHÉ dans la figure ET IMPRIMÉ en console
    # (encadré ASCII, copier-coller facile pour Frédéric — 33e retour).
    ax_text.axis("off")

    txt = (
        txt_features
        + "\n"
        + "SUMMARY\n"
        "-------\n"
        f"  CFL : initial {cfl_init:.3f} | max {cfl_max_run:.3f} at t = {t_cfl_max:.1f} s\n"
        f"  V   : {volume[0]:.2f} -> {volume[-1]:.2f} m²"
        f" (min {volume.min():.2f}, max {volume.max():.2f})\n"
        + (f"  seep : net {seep_net:+.3f} m² "
           f"(out : porous {seep_out['porous']:.3f} m², "
           f"open {seep_out['open']:.3f} m²)\n"
           if SEEP_ACTIVE else "")
        + (f"  tank: stocke {sum(TANK_S) * WIDTH:.3f} m³ "
           f"({sum(TANK_FULL)}/{len(TANK_SEGS)} plein(s), "
           f"capacite {sum(_c[1] for _c in TANK_SEGS) * WIDTH:.3f} m³)\n"
           if _tank_any else "")
        + (f"  sub  : aquifer net {SUB_ACC_TOP:+.3f} m² via coupled "
           f"segments | lateral {SUB_ACC_LAT:+.3f} m², "
           f"bottom {SUB_ACC_BOT:+.3f} m² "
           f"(quasi-static sum {SUB_ACC_TOP + SUB_ACC_LAT + SUB_ACC_BOT:+.2e})\n"
           if SUB_ACTIVE else "")
        + f"  u   : max|u| = {u_abs_max:.2f} m/s (x = {x_u_max:.0f} m, t = {t_u_max:.1f} s)"
        f" | max|q| = {q_abs_max:.2f} m²/s\n"
        f"{_wm_txt}"
        f"  fronts : crest x = {x_crest_t[-1]:.1f} m |"
        f" {_fit_msg(c_crest, t_c1, t_c2)}\n"
        f"           threshold eta = {eta_level:.3f} m | {_xs_thr_msg} |"
        f" {_fit_msg(c_thr, t_s1, t_s2)}\n"
        f"           slope marker x = {x_front[-1]:.1f} m |"
        f" {_fit_msg(c_slope, t_p1, t_p2)}\n"
        + (f"  shoreline : final x = {x_shore_t[-1]:.2f} m"
           f" (criterion h = {H_SHORE:g} m)"
           if np.isfinite(x_shore_t[-1]) else
           "  shoreline : interior domain dry") + "\n"
        + (
        # Domaine FERME (mur/mur) : masse constante -> le % est un
        # vrai taux de dissipation.
        f"  E   : {E0:.1f} -> {E_final:.1f} J/m "
        f"(dissipated {E_dissip:.2f} %)\n"
        if (BC_LEFT_NAME == "wall" and BC_RIGHT_NAME == "wall"
                and not SEEP_ACTIVE)
        # (V0.1.43) mur/mur + seepage : la masse varie aussi par le
        # fond -> meme logique que Open BC, message dedie.
        else
        f"  E   : {E0:.1f} -> {E_final:.1f} J/m "
        f"\n       (seepage: water mass varies, $\\Delta E$ is not strict "
        f"dissipation. % not shown)\n"
        if (BC_LEFT_NAME == "wall" and BC_RIGHT_NAME == "wall")
        else
        # Domaine OUVERT : la masse varie (sortie/entree au bord),
        # E(0) et E(T) ne decrivent pas la meme quantite d'eau ->
        # le % n'est pas un taux de dissipation (decision Frédéric,
        # 27 octobre 2026). Le $\Delta E$ LaTeX est rendu par le
        # mathtext de la figure ; la console le remplace par ΔE.
        f"  E   : {E0:.1f} -> {E_final:.1f} J/m "
        f"\n       (Open BC: water mass varies, $\\Delta E$ is not strict "
        f"dissipation. % not shown)\n")
    )
    # in_layout=False : le bloc monospace ne doit PAS compter dans
    # le constrained layout (une ligne longue gonfle la bbox ->
    # ecrase les axes voisins -> "axes sizes collapsed to zero",
    # bug apparu avec la ligne E "Open BC" de V0.1.15)
    # (V0.1.31) decoupe : txt_features (affiche au demarrage) +
    # txt_rest (affiche en fin de run, console ET review).
    _is = txt.index("SUMMARY")
    txt_rest = txt[_is:]
    txt_artist = ax_text.text(0.02, 0.98, txt, transform=ax_text.transAxes,
                              ha="left", va="top", fontsize=9,
                              family="monospace", in_layout=False)

    # AUTO-AJUSTEMENT : le texte (in_layout=False) est ignore par le
    # constrained layout, donc RIEN ne garantit que l'axes ax_text est
    # assez grand pour le contenir -> debordement (vu en rendu inline,
    # tolerable en PNG). On mesure la bbox reelle du texte apres un
    # premier draw ; si elle depasse celle de l'axes, on agrandit la
    # figure (hauteur et/ou largeur) du facteur exact du deficit :
    # les fractions de gridspec sont conservees, l'axes grandit d'autant,
    # le texte lui ne change pas (fontsize en points) -> il tient.
    # Un seul passage suffit (le facteur se simplifie), mais on boucle
    # 2 fois par securite (arrondis renderer).
    for _ in range(2):
        figBILAN.canvas.draw()
        _r = figBILAN.canvas.get_renderer()
        _tb = txt_artist.get_window_extent(renderer=_r)
        _ab = ax_text.get_window_extent(renderer=_r)
        _w, _h = figBILAN.get_size_inches()
        _f_h = (_tb.height / _ab.height)
        _f_w = (_tb.width  / _ab.width)
        if _f_h <= 1.0 and _f_w <= 1.0:
            break
        figBILAN.set_size_inches(_w * max(1.0, _f_w),
                                 _h * max(1.0, _f_h))
    # (V0.1.33) Le detail [autosize] (taille finale de la figure
    # apres ajustement du bloc texte) n'est plus affiche : detail
    # interne, pas un suivi de run.

    # ---- Copie console des output textuelles faites sur figures ----
    # (V0.1.33) DIFFEREE : la section SUMMARY ne s'affiche qu'apres
    # la fin du monitoring (ligne [MOV] + films), pour que toutes les
    # lignes de suivi restent groupees dans RUN MONITORING.
    # (V0.1.31) La banniere et MODEL FEATURES ont deja ete affiches au
    # DEMARRAGE : on n'imprime ici que la suite (SUMMARY, etc.).
    # Console (pas de LaTeX) : ΔE unicode a la place du mathtext
    _txt_summary_console = txt_rest.replace("$\\Delta E$", "ΔE")

    # ---- Colonne droite : une grandeur par panneau -------------------------
    plot_states(ax_depth, h_solution, C_H, "h [m]")
    if PLOT_INFO_H_DRY:
        ax_depth.plot(x, np.where(h_solution[-1] <= H_DRY,
                                 h_solution[-1], np.nan),
                     color=C_H, lw=6, alpha=0.35, zorder=2,
                     label=f"dry-crushed ($h\\leq${H_DRY:g})")
        ax_depth.legend(loc="upper right", fontsize=8)
    ax_depth.set_title("Depth h(x)")
    plot_states(ax_uvel, u_solution, C_U, "u [m/s]")
    ax_uvel.set_title("Velocity u(x)")
    plot_states(ax_qflux, q_solution, C_Q, "q [m²/s]")
    if PLOT_INFO_H_THIN:
        _mF = (h_solution[-1] > H_DRY) & (h_solution[-1] < H_THIN)
        ax_qflux.plot(x, np.where(_mF, q_solution[-1], np.nan),
                     color=C_Q, lw=6, alpha=0.35, zorder=2,
                     label=f"q cut off ($h<{H_THIN:g}$)")
        ax_qflux.legend(loc="upper right", fontsize=8)
    ax_qflux.set_title("Discharge q(x) = h·u")

    # ---- Bandeau temporel : V(t), CFL(t), E(t) -----------------------------
    d_volume = volume - volume[0]
    ax_vol.plot(t, d_volume, color=C_VOL, lw=1.5)
    ax_vol.axhline(0.0, color="black", linestyle="--", lw=0.8)
    ax_vol.set_title("Volume drift $\\Delta V(t)$")
    ax_vol.set_ylabel(r"$\Delta V$ [m²]", color=C_VOL)
    ax_vol.tick_params(axis="y", labelcolor=C_VOL)
    ax_vol.set_xlabel("t [s]")
    ax_vol.grid(True, linestyle=":", alpha=0.5)

    ax_cflp.plot(t, cfl_t, color=C_CFL, lw=1.5)
    ax_cflp.axhline(1.0, color="black", ls="--", lw=0.8)   # seuil de stabilité
    ax_cflp.set_title("CFL(t)")
    ax_cflp.set_ylabel("CFL", color=C_CFL)
    ax_cflp.tick_params(axis="y", labelcolor=C_CFL)
    ax_cflp.set_xlabel("t [s]")
    ax_cflp.grid(True, linestyle=":", alpha=0.5)
    # Bornes CFL (retour du 20e, modif a) : minimum forcé à 0 ; maximum
    # non borné mais aligné au moins sur la ligne seuil CFL = 1 (visible).
    ax_cflp.set_ylim(0.0, max(cfl_t.max() * 1.1, 1.1))

    ax_ene.plot(t, energy, color=C_ENE, lw=1.5)
    ax_ene.set_title("Energy E(t)")
    ax_ene.set_ylabel("E [J/m]", color=C_ENE)
    ax_ene.tick_params(axis="y", labelcolor=C_ENE)
    ax_ene.set_xlabel("t [s]")
    ax_ene.grid(True, linestyle=":", alpha=0.5)

    # Export PNG ~A4 paysage @300 dpi (taille ecran restauree ensuite)
    if FLAG_PNG_EXPORT_SUMMARY:
        figBILAN.savefig(os.path.join(
            OUTPUT_PATH, f"SW_1D_SOLO_{VERSION_CODE}_summary.png"),
                         dpi=300, bbox_inches="tight")


# ----------------------------------------------------------------------
# FIGURE RUN-UP (statique, optionnelle : PLOT_STATIC_SHORE) —
# vitesses du trait de côte dans un Axes, altitudes dans l'autre,
# scalaires (run-up, swings) dans un encart + copie console SÉPARÉE
# du bloc ENTRÉES/BILAN. Produite avant les films.
# ----------------------------------------------------------------------
if PLOT_STATIC_SHORELINE:
    figRU = plt.figure(figsize=(12, 11))
    # suptitle ramene juste au-dessus du panneau haut (y=0.99) et
    # marge haute reduite (top=0.95) : avant, top par defaut = 0.88
    # laissait ~1 in de vide sous le titre.
    figRU.suptitle(f"{TITLE} — shore dynamics", fontsize=13, y=0.995)
    # ratios revus : l'encart ru_txt (~14 lignes monospace, ~2.4 in)
    # debordait de sa rangee (0.55 -> ~1.2 in) et sortait de la
    # figure ; la rangee texte passe a 1.25 (~2.9 in).
    gsRU = figRU.add_gridspec(4, 1, height_ratios=[1.2, 0.95, 0.95, 1.25])
    figRU.subplots_adjust(top=0.95, bottom=0.03, hspace=0.35)
    ax_ru_v = figRU.add_subplot(gsRU[0, 0])
    ax_ru_u = figRU.add_subplot(gsRU[1, 0], sharex=ax_ru_v)
    ax_ru_z = figRU.add_subplot(gsRU[2, 0], sharex=ax_ru_v)
    ax_ru_txt = figRU.add_subplot(gsRU[3, 0])

    # Panneau célérités : Cx, Cz signées + norme C_shore
    ax_ru_v.plot(t, C_shore_x_t, color="steelblue", lw=1.2,
                 label="$C_{x,shore}$ [m/s]")
    ax_ru_v.plot(t, C_shore_z_t, color="darkorange", lw=1.2,
                 label="$C_{z,shore}$ [m/s]")
    ax_ru_v.plot(t, C_shore_t, color="red", lw=1.2,
                 label="$C_{shore}$ [m/s]")
    ax_ru_v.axhline(0, color="black", ls="--", lw=0.8)
    ax_ru_v.set_ylabel("shoreline contact\ncelerity [m/s]")
    ax_ru_v.grid(True, linestyle=":", alpha=0.6)
    ax_ru_v.legend(loc="upper right", fontsize=8)

    # Panneau intermédiaire : vitesse de l'EAU au point de rivage
    # (interpolation sous-cellule du champ u) — témoin physique de
    # la téléportation du marqueur : aucun saut dans cette série.
    ax_ru_u.plot(t, u_shore_t, color="forestgreen", lw=1.2,
                 label="$u_{shore}$ (water velocity) [m/s]")
    ax_ru_u.axhline(0, color="black", ls="--", lw=0.8)
    ax_ru_u.set_ylabel("shoreline\nvelocity [m/s]")
    ax_ru_u.grid(True, linestyle=":", alpha=0.6)
    ax_ru_u.legend(loc="upper right", fontsize=8)

    # Panneau altitudes : trajectoire verticale + repères run-up
    ax_ru_z.plot(t, eta_shore_t, color=C_ETA, lw=1.5,
                 label="shoreline elevation [m]")
    if np.isfinite(run_up_max):
        ax_ru_z.axhline(run_up_max, color="red", ls="--", lw=1.0,
                        label=f"run_up_max = {run_up_max:.3f} m")
    if np.isfinite(run_up):
        ax_ru_z.axhline(run_up, color="purple", ls=":", lw=1.0,
                        label=f"run_up ({RUNUP_PCT:g} %) = {run_up:.3f} m")
    ax_ru_z.set_xlabel("t [s]")
    ax_ru_z.set_ylabel("elevation [m]", color=C_ETA)
    ax_ru_z.tick_params(axis="y", labelcolor=C_ETA)
    ax_ru_z.grid(True, linestyle=":", alpha=0.6)
    ax_ru_z.legend(loc="lower right", fontsize=8)

    # Encart : scalaires du run-up, SOUS les deux graphes (panneau
    # dédié, plus de superposition aux courbes)
    ax_ru_txt.axis("off")
    ax_ru_txt.text(0.02, 0.98, ru_txt, transform=ax_ru_txt.transAxes,
                   ha="left", va="top", fontsize=10, family="monospace",
                   in_layout=False)

    # Copie console (partie SÉPARÉE du bloc ENTRÉES/BILAN)
    # (V0.1.33) DIFFEREE, comme SUMMARY (apres le monitoring).
    _ru_txt_console = ru_txt

    # Export PNG ~A4 paysage @300 dpi (taille ecran restauree ensuite)
    if FLAG_PNG_EXPORT_SHORELINE:
        figRU.savefig(os.path.join(
            OUTPUT_PATH, f"SW_1D_SOLO_{VERSION_CODE}_shoreline.png"),
                      dpi=300, bbox_inches="tight")


# Toutes les figures STATIQUES sont produites ; on les affiche AVANT
# de générer les films (lecture du résultat final pendant les GIF).
plt.show()

# ----------------------------------------------------------------------
# ANIMATION — film GIF (refonte v2) : deux graphes empilés.
# ----------------------------------------------------------------------
# Charte partagée avec la figure bilan : eta bleu, h orange, u rouge,
# q vert, fond noir. Axe Y du graphe haut : « elevation [m] » en noir
# (comme sur la figure bilan — l'axe est neutre, seule eta est bleue).
# Graphe haut : zb (noir), eta (bleu), niveau zéro
# pointillé noir, colonne d'eau bleu pâle recréée à chaque image.
# Le front reste tracé ICI UNIQUEMENT (décision de Frédéric) : barre
# verticale grise pointillée, seule la position x est mise à jour (pas
# de vibration verticale), cachée sur la dernière image.
# Graphe bas : h, u et q sur le même graphe, axes Y de la couleur de
# chaque grandeur — h à gauche, u à droite, q à droite décalé vers
# l'extérieur. Textes en haut à gauche (fontsize 9) : vitesse du
# front ; volume total et CFL sur la même ligne.

_T_MOV0 = time.perf_counter()
# (V0.1.42) console seule (pas de tee) : les lignes de progression ne
# vont PAS dans le review. Solde de [FIG] (figures statiques), puis
# ouverture de [MOV] pour la phase films.
sys.stdout._stream.write(f"figures done ({_T_MOV0 - _T_FIG0:.1f} s)\n")
sys.stdout._stream.write("  [MOV] ")
sys.stdout._stream.flush()

if PLOT_MOVIE_SUMMARY:
    figANIM = plt.figure(figsize=(12, 6.5))
    # Deux colonnes : la colonne étroite (droite) réserve la largeur
    # nécessaire à l'axe q décalé du graphe bas (ticks + unité ne
    # sortent plus du cadre) ; en face du graphe haut, cette zone
    # blanche accueille un cadre noir vide destiné à de l'information
    # textuelle ultérieure (demande de Frédéric). La zone sous le
    # cadre reste libre pour les labels de l'axe q.
    # (V0.2.10) MARGES : gauche serree (left=0.045, plus de blanc),
    # colonne droite ELARGIE (ratio 1.3) pour que le 3e axe droit (w,
    # outward 120) + ses labels TIENNENT dans le cadre.
    _ANIM_RIGHT = 0.97
    gsANIM = figANIM.add_gridspec(2, 2, width_ratios=[5.0, 1.3],
                                  height_ratios=[1.6, 1.0], hspace=0.0,
                                  wspace=0.08, left=0.045,
                                  right=_ANIM_RIGHT)
    ax_top = figANIM.add_subplot(gsANIM[0, 0])
    ax_bot = figANIM.add_subplot(gsANIM[1, 0], sharex=ax_top)
    # Axes X mutualisés : hspace nul et labels du graphe haut masqués.
    ax_top.tick_params(axis="x", labelbottom=False)

    # Cadre noir (vide) dans la zone blanche à droite du graphe haut :
    # emplacement réservé pour de l'information textuelle ultérieure.
    # Hauteur réduite (modif b du 20e retour) : tronqué par le bas, aligné
    # en haut avec le graphe de gauche — ne se superpose plus aux valeurs
    # de l'axe q.
    ax_cadre = figANIM.add_subplot(gsANIM[0, 1])
    ax_cadre.set_xticks([])
    ax_cadre.set_yticks([])
    for spine in ax_cadre.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.2)
    _pos = ax_cadre.get_position()
    # Boîte compactée et alignée sur le HAUT DU PANNEAU GAUCHE (retour de
    # Frédéric) : le bord haut de la boîte CFL coïncide avec le bord haut
    # du graphe d'élévation, le suptitle reste juste au-dessus comme
    # avant (la boîte ne monte PLUS jusqu'au haut de la figure) ;
    # l'espace libéré dessous accueille toujours le zoom swash.
    _top_pos0 = ax_top.get_position()
    _CADRE_TOP = _top_pos0.y0 + _top_pos0.height
    _CADRE_H = 0.13
    ax_cadre.set_position([_pos.x0, _CADRE_TOP - _CADRE_H,
                           _pos.width, _CADRE_H])

    # Règles (a)/(c)/(d) de Frédéric pour les étendues verticales :
    #  (a) limites = min*1.1 / max*1.1 — la graduation la plus haute du
    #      graphe bas s'écarte du contact avec le graphe du haut ;
    #  (c) quantité positive -> min = 0 (un min*1.1 couperait les données) ;
    #  (d) FILM UNIQUEMENT (retour du 19e échange de Frédéric) : quantité
    #      ~ nulle sur tout le run (max|data| < SEUIL_FILM) -> fenêtre
    #      fixe [-SEUIL, +SEUIL]. Jamais d'échelle en 1e-15 (offset
    #      Matplotlib trompeur, signal « TRES perturbé » sur lake_at_rest) ;
    #      le bruit machine (~1e-15) apparaît plat à zéro, lisible.
    #      La figure bilan garde ses échelles brutes (choix de Frédéric).
    SEUIL_FILM = 1e-2   # seuil de l'échelle du film, ajustable

    def _ylim_bas(data):
        """Limites verticales du graphe bas (film) : règles (a)/(c) ;
        règle (d) : amplitude < SEUIL_FILM -> fenêtre [-SEUIL, +SEUIL]."""
        if np.abs(data).max() < SEUIL_FILM:                  # règle (d)
            return (-SEUIL_FILM, SEUIL_FILM)
        if data.min() >= 0.0:                                # règle (c)
            return (0.0, data.max() * 1.1)
        return (data.min() * 1.1, data.max() * 1.1)          # règle (a)

    # ---- Graphe haut : eta, zb, niveau zéro --------------------------------
    # z_b toujours tracé à sa vraie cote, même plat (décision de Frédéric,
    # 8e retour) — aucun filtrage sur aucune grandeur.
    line_bed, = ax_top.plot(x, z_b, color=C_BED, linewidth=2,
                            label="bed $z_b(x)$")
    # (V0.1.49) surlignage seepage autour du fond, couleur par condition
    _plot_seep_bands(ax_top)
    # (V0.1.50) vecteurs vitesse u : champ recree a chaque image
    # (motif fill_water : remove + redraw, blit=False)
    vel_quiver = _plot_vel_arrows(ax_top, 0, labeled=False)
    seep_quiver = _plot_seep_arrows(ax_top, 0, labeled=False)
    # (V0.2.1) aquifere (carte ψ + Darcy) recree a chaque image
    sub_art = _plot_subsurface(ax_top, 0, labeled=False)
    line_eta, = ax_top.plot(x, eta_solution[0], color=C_ETA, linewidth=2,
                            label="free surface $\\eta$")
    fill_water = ax_top.fill_between(x, z_b, eta_solution[0],
                                     color="lightblue", alpha=0.5,
                                     zorder=0.5)
    ax_top.axhline(0, color="black", linestyle="--", linewidth=0.8)
    front_line = ax_top.axvline(x_front[0], color="gray", linestyle=":",
                                linewidth=1.5,
                                label="front (steepest slope of $\\eta$)")
    # Rivage : cercle rouge, mis à jour à chaque image (criterion h = H_SHORE)
    shore_marker, = ax_top.plot([x_shore_t[0]], [eta_shore_t[0]],
                                marker="o", ms=11, ls="none",
                                mfc="none", mec="red", mew=1.8, zorder=6,
                                label=f"shoreline ($h$ = {H_SHORE:g} m)")
    # Interfaces ordre 2 <-> 1 (H_WET) : petits segments verticaux sur eta
    if PLOT_INFO_H_WET:
        _xs0, _ys0 = _wet_segments(h_solution[0])
        seg_wet, = ax_top.plot(_xs0, _ys0, color=C_ETA, lw=1.5, zorder=5.5,
                               label="order 2$\\to$1 ($h<h_{wet}$)")
    # Fronts (suite P/C/S, chantier TRACKER V0.1.18) : carré = P
    # (pente max, existant), triangle = C (crête η max sur l'eau),
    # étoile = S (seuil eta_level = PIED D'ONDE depuis V0.1.20 :
    # baseline + THR_FRACTION x amplitude, cf. THR_FRACTION).
    # L'étoile ms=10 pour taille VISUELLE équivalente au carré ms=6.
    if PLOT_INFO_H_SLOPE:
        slope_marker, = ax_top.plot(
            [x_front[0]], [np.interp(x_front[0], x, eta_solution[0])],
            marker="s", ms=6, ls="none", color=C_ETA, zorder=5.6,
            label="front P (max slope)")
        crest_marker, = ax_top.plot(
            [x_crest_t[0]], [np.interp(x_crest_t[0], x, eta_solution[0])],
            marker="^", ms=6, ls="none", color="purple", zorder=5.7,
            label="crest C (max $\\eta$ on water)")
        thr_marker, = ax_top.plot(
            [x_thr_t[0]], [eta_level],
            marker="*", ms=10, ls="none", color="orange", zorder=5.8,
            label=(f"threshold S ($\\eta$ = {eta_level:.2f} m, "
                   f"{THR_FRACTION:.0%} of amp.)"))
    ax_top.set_ylabel("elevation [m]")
    eta_abs_max = eta_solution.max()
    ax_top.set_ylim(min(z_b.min(), -0.1) - 0.1 - _seepw_depth()
                    - (SB_B if (SUB_ACTIVE and PLOT_GW_SHOW)
                       else 0.0),
                    eta_abs_max + 0.2)
    ax_top.set_xlim(x.min(), x.max())
    ax_top.grid(True, linestyle=":", alpha=0.6)
    # (V0.1.52) Légende en BANDEAU SUPERIEUR : au-dessus de l'axe, sur
    # toute sa largeur (mode="expand"), entre le sommet de l'axe et le
    # titre principal (non déplacé). 4 colonnes, police 7->6 points,
    # espacements compacts conservés.
    ax_top.legend(loc="lower left", mode="expand", ncol=4, fontsize=6,
                  labelspacing=0.25, handlelength=1.4, borderpad=0.4,
                  handletextpad=0.5, columnspacing=0.8,
                  bbox_to_anchor=(0.0, 1.02, 1.0, 0.12),
                  borderaxespad=0.0)

    # Titre (retour de Frédéric) : aligné sur le bord GAUCHE du panneau
    # haut-gauche (x = x0 de ax_top), juste au-dessus.
    figANIM.suptitle(f"{TITLE} —  summary [animation]", fontsize=13,
                     x=ax_top.get_position().x0, y=0.995,
                     ha="left", va="top")

    # Textes d'information du film (modif e du 20e retour) : déplacés dans
    # le cadre noir de droite, une grandeur par ligne, temps EN PREMIER.
    # Notations raccourcies (retour du 21e) pour que le texte passe dans
    # le cadre : $C_P$, $V_{tot}$. NB : $C_P$ = vitesse instantanée
    # du marqueur P (pente max) — PAS la crête C (avant "C_front",
    # collision avec le marqueur C renommée en V0.1.21).
    # Conventions (retour de Frédéric, textes serrés au maximum) :
    # fontsize 7.5, haut gauche, ha="left", interligne compact.
    time_cadre = ax_cadre.text(0.05, 0.88, "Time $t$ = 0.0 s",
                               transform=ax_cadre.transAxes, ha="left",
                               va="top", fontsize=7.5)
    front_text = ax_cadre.text(0.05, 0.69, "$C_P$: n.d. m/s",
                               transform=ax_cadre.transAxes, ha="left", va="top",
                               fontsize=7.5)
    volume_text = ax_cadre.text(0.05, 0.50, "$V_{tot}$ = n.d. m²",
                                transform=ax_cadre.transAxes, ha="left", va="top",
                                fontsize=7.5)
    cfl_text = ax_cadre.text(0.05, 0.31, "CFL: n.d.",
                             transform=ax_cadre.transAxes, ha="left", va="top",
                             fontsize=7.5)

    # ---- Zoom du swash (retour de Frédéric) -------------------------------
    # Petite figure SANS légende dans la colonne droite, dans l'espace
    # libéré entre la boîte CFL et les ordonnées du graphe bas :
    # reproduit le panneau haut autour du point de rivage. Fenêtre
    # FIGÉE pendant le film, centrée sur la MÉDIANE du rivage (test de
    # stationnarité implicite : représentatif d'un rivage quasi-fixe
    # comme d'un run-up modeste ; la demi-largeur s'élargit avec
    # l'excursion du rivage), étendue latéralement pour voir la
    # dynamique de plage. Bord droit mouillé sans rivage (pinné) ->
    # fenêtre sur le bord droit : rebond mur ou sortie outflow.
    _xs_fin = x_shore_t[np.isfinite(x_shore_t)]
    if _xs_fin.size:
        _z_sc = float(np.median(_xs_fin))
        _z_half = max(12.0, 2.5 * float(_xs_fin.max() - _xs_fin.min()))
    else:
        _z_sc = float(x[Nx - 1 - N_EXCLUDE])   # pas de rivage : bord droit
        _z_half = 15.0
    _z_x0 = max(float(x[0]), _z_sc - _z_half)
    _z_x1 = min(float(x[-1]), _z_sc + _z_half)
    _z_m = (x >= _z_x0) & (x <= _z_x1)
    _top_pos = ax_top.get_position()
    _z_bottom = _top_pos.y0 + 0.005
    _c_bottom = _CADRE_TOP - _CADRE_H
    # (V0.2.10) ZOOM ELARGI : meme largeur que la PILE des axes droits
    # du graphe bas (u + q + w avec leurs labels) : du bord droit du
    # graphe principal (_bot_pos.x1) jusqu'au bord droit de la figure.
    _bot_pos = ax_bot.get_position()
    ax_zoom = figANIM.add_axes(
        [_bot_pos.x1, _z_bottom, _ANIM_RIGHT - _bot_pos.x1,
         max(0.04, _c_bottom - 0.015 - _z_bottom)])
    ax_zoom.set_xticks([])          # trop petit pour des ticks lisibles
    ax_zoom.set_yticks([])
    for _sp in ax_zoom.spines.values():
        _sp.set_linewidth(0.8)
    zoom_bed, = ax_zoom.plot(x[_z_m], z_b[_z_m], color=C_BED, lw=1.5)
    zoom_eta, = ax_zoom.plot(x[_z_m], eta_solution[0][_z_m],
                             color=C_ETA, lw=1.8)
    zoom_shore, = ax_zoom.plot([x_shore_t[0]], [eta_shore_t[0]],
                               marker="o", ms=7, ls="none", mfc="none",
                               mec="red", mew=1.5)
    ax_zoom.set_xlim(_z_x0, _z_x1)
    ax_zoom.set_ylim(min(z_b[_z_m].min(), -0.1) - 0.1,
                     max(float(eta_solution[:, _z_m].max()),
                         float(eta_solution[0][_z_m].max())) + 0.1)
    ax_zoom.grid(True, linestyle=":", alpha=0.6)

    # ---- Graphe bas : h, u, q — axes Y colorés -----------------------------
    ax_u = ax_bot.twinx()
    ax_q = ax_bot.twinx()

    # Limites verticales via _ylim_bas (règles a/c) ; les vraies données
    # sont tracées et animées — plus aucun remplacement par zéro.
    lim_h = _ylim_bas(h_solution)
    lim_u = _ylim_bas(u_solution)
    lim_q = _ylim_bas(q_solution)

    line_h, = ax_bot.plot(x, h_solution[0], color=C_H, linewidth=2,
                         label="depth $h$ [m]")
    # Écrasement par état sec (H_DRY) : overlay épais transparent sous h
    if PLOT_INFO_H_DRY:
        ov_h_dry, = ax_bot.plot(
            x, np.where(h_solution[0] <= H_DRY, h_solution[0], np.nan),
            color=C_H, lw=6, alpha=0.35, zorder=2,
            label=f"dry-crushed ($h\\leq${H_DRY:g})")
    ax_bot.set_xlabel("Position $x$ [m]")
    ax_bot.set_ylabel("h [m]", color=C_H)
    ax_bot.tick_params(axis="y", labelcolor=C_H)
    ax_bot.spines["left"].set_color("black")   # axe Y en noir (retour de Frédéric) ; label + valeurs colorés
    ax_bot.grid(True, linestyle=":", alpha=0.6)

    line_u, = ax_u.plot(x, u_solution[0], color=C_U, linewidth=2,
                       label="velocity $u$ [m/s]")
    ax_u.set_ylabel("u [m/s]", color=C_U, fontsize=7)
    ax_u.tick_params(axis="y", labelcolor=C_U, labelsize=7)
    ax_u.spines["right"].set_color("black")    # axe Y en noir (retour de Frédéric) ; label + valeurs colorés

    line_q, = ax_q.plot(x, q_solution[0], color=C_Q, linewidth=2,
                       label="discharge $q$ [m²/s]")
    # q-cut film mince (H_THIN) : overlay épais transparent sous q
    if PLOT_INFO_H_THIN:
        _m0 = (h_solution[0] > H_DRY) & (h_solution[0] < H_THIN)
        ov_q_thin, = ax_q.plot(
            x, np.where(_m0, q_solution[0], np.nan),
            color=C_Q, lw=6, alpha=0.35, zorder=2,
            label=f"q cut off ($h<{H_THIN:g}$)")
    ax_q.set_ylabel("q [m²/s]", color=C_Q, fontsize=7)
    ax_q.tick_params(axis="y", labelcolor=C_Q, labelsize=7)
    ax_q.spines["right"].set_position(("outward", 60))
    ax_q.spines["right"].set_color("black")    # axe Y en noir (retour de Frédéric) ; label + valeurs colorés

    ax_bot.set_ylim(*lim_h)
    ax_u.set_ylim(*lim_u)
    ax_q.set_ylim(*lim_q)

    # (V0.2.9) seep_w_panel : flux d'echange w(x) en COURBE dans le
    # graphe bas, avec un axe Y droit SUPPLEMENTAIRE (3e, outward
    # 120). Convention : w > 0 = SORTIE du compartiment Saint-Venant
    # (infiltration vers l'aquifere/tank), comme dans le solveur.
    line_w = None
    w_arrows = None
    if PLOT_SEEP_W_PANEL and w_solution is not None:
        ax_w = ax_bot.twinx()
        lim_w = _ylim_bas(w_solution)
        # (V0.2.10) COURBE secondaire (tirets, discrete) : la lecture
        # PRINCIPALE du panneau, ce sont les FLECHES VERTICALES
        # ci-dessous, aux positions x des noeuds de seepage (meme
        # sous-echantillonnage que le graphe haut, couleur de l'etat
        # du fond). Fleche = vecteur (0, w) en coordonnees de l'axe w :
        # sa pointe se lit DIRECTEMENT sur l'echelle laterale droite.
        # Convention : w > 0 = infiltration (sortie du compartiment
        # Saint-Venant vers l'aquifere/tank), comme dans le solveur.
        line_w, = ax_w.plot(x, w_solution[0], color=C_W, linewidth=1.2,
                            ls="--", alpha=0.55,
                            label="seepage flux $w$ [m/s]")
        ax_w.set_ylabel("w [m/s]", color=C_W, fontsize=7)
        ax_w.tick_params(axis="y", labelcolor=C_W, labelsize=7)
        ax_w.spines["right"].set_position(("outward", 120))
        ax_w.spines["right"].set_color("black")
        ax_w.set_ylim(*lim_w)
        _vd0 = _seep_vel_data(0)
        if _vd0 is not None:
            _xs0w, _ws0w, _cs0w = _vd0
            w_arrows = ax_w.quiver(_xs0w, np.zeros_like(_ws0w),
                                   np.zeros_like(_ws0w), _ws0w,
                                   color=list(_cs0w), pivot="tail",
                                   angles="xy", scale_units="xy",
                                   scale=1.0, width=0.003,
                                   headwidth=3.0, headlength=3.5,
                                   zorder=5.0)

    lines_bot = [line_h, line_u, line_q]
    if line_w is not None:
        lines_bot.append(line_w)
    # Légende sur ax_q, l'axe jumeau le plus haut (modif c du 20e retour) :
    # dessinée APRÈS les courbes de ax_bot/ax_u/ax_q -> passe devant
    # toutes les courbes (u en rouge ne la recouvre plus).
    leg_bot = ax_q.legend(lines_bot, [l.get_label() for l in lines_bot],
                          loc="upper right", ncol=3)
    leg_bot.set_zorder(10)

    def update(frame):
        global fill_water, vel_quiver, seep_quiver, sub_art, w_arrows
        line_eta.set_ydata(eta_solution[frame])
        # Colonne d'eau bleu pâle : recréée à chaque image (blit=False)
        fill_water.remove()
        fill_water = ax_top.fill_between(x, z_b, eta_solution[frame],
                                         color="lightblue", alpha=0.5,
                                         zorder=0.5)
        # (V0.1.50) vecteurs vitesse : recree a chaque image
        if vel_quiver is not None:
            vel_quiver.remove()
        vel_quiver = _plot_vel_arrows(ax_top, frame, labeled=False)
        # (V0.1.51) fleches seepage : recreees a chaque image
        if seep_quiver is not None:
            seep_quiver.remove()
        seep_quiver = _plot_seep_arrows(ax_top, frame, labeled=False)
        # (V0.2.1) aquifere : carte ψ + vecteurs Darcy recrees
        if sub_art is not None:
            sub_art[0].remove()
            if sub_art[1] is not None:
                sub_art[1].remove()
            sub_art = _plot_subsurface(ax_top, frame, labeled=False)
        # Front : mise à jour de x seule, caché sur la dernière image
        if frame < Nt - 1:
            front_line.set_visible(True)
            front_line.set_xdata([x_front[frame], x_front[frame]])
        else:
            front_line.set_visible(False)
        line_h.set_ydata(h_solution[frame])
        line_u.set_ydata(u_solution[frame])
        line_q.set_ydata(q_solution[frame])
        # (V0.2.10) panneau w : courbe + FLECHES VERTICALES recreees a
        # chaque image aux noeuds de seepage actifs
        if line_w is not None:
            line_w.set_ydata(w_solution[frame])
            if w_arrows is not None:
                w_arrows.remove()
            w_arrows = None
            _vdw = _seep_vel_data(frame)
            if _vdw is not None:
                _xsw, _wsw, _csw = _vdw
                w_arrows = ax_w.quiver(_xsw, np.zeros_like(_wsw),
                                       np.zeros_like(_wsw), _wsw,
                                       color=list(_csw), pivot="tail",
                                       angles="xy", scale_units="xy",
                                       scale=1.0, width=0.003,
                                       headwidth=3.0, headlength=3.5,
                                       zorder=5.0)
        # Rivage : cercle rouge à chaque image (NaN -> caché)
        if np.isfinite(x_shore_t[frame]):
            shore_marker.set_visible(True)
            shore_marker.set_xdata([x_shore_t[frame]])
            shore_marker.set_ydata([eta_shore_t[frame]])
        else:
            shore_marker.set_visible(False)
        # Drapeaux de seuils : mise à jour image par image (post-traitement)
        if PLOT_INFO_H_DRY:
            ov_h_dry.set_ydata(np.where(h_solution[frame] <= H_DRY,
                                        h_solution[frame], np.nan))
        if PLOT_INFO_H_THIN:
            _m = (h_solution[frame] > H_DRY) & (h_solution[frame] < H_THIN)
            ov_q_thin.set_ydata(np.where(_m, q_solution[frame], np.nan))
        if PLOT_INFO_H_WET:
            _xs, _ys = _wet_segments(h_solution[frame])
            seg_wet.set_data(_xs, _ys)
        if PLOT_INFO_H_SLOPE:
            _xf = x_front[frame]
            slope_marker.set_xdata([_xf])
            slope_marker.set_ydata([np.interp(_xf, x, eta_solution[frame])])
            # (V0.2.7) C et S vivent dans le MEME groupe que P (crees
            # sous PLOT_INFO_H_SLOPE) : l'update doit etre garde par
            # le meme drapeau, sinon NameError quand info_h_slope =
            # false (le film doit tourner SEUL, sans la figure statique
            # ni les drapeaux d'annotation).
            # Marqueurs C (crête) et S (seuil) : cachés si NaN
            if np.isfinite(x_crest_t[frame]):
                crest_marker.set_visible(True)
                crest_marker.set_xdata([x_crest_t[frame]])
                crest_marker.set_ydata(
                    [np.interp(x_crest_t[frame], x, eta_solution[frame])])
            else:
                crest_marker.set_visible(False)
            if np.isfinite(x_thr_t[frame]):
                thr_marker.set_visible(True)
                thr_marker.set_xdata([x_thr_t[frame]])
                thr_marker.set_ydata([eta_level])
            else:
                thr_marker.set_visible(False)
        # Zoom swash : même contenu que le panneau haut, fenêtre figée
        zoom_eta.set_ydata(eta_solution[frame][_z_m])
        if (np.isfinite(x_shore_t[frame])
                and _z_x0 <= x_shore_t[frame] <= _z_x1):
            zoom_shore.set_visible(True)
            zoom_shore.set_xdata([x_shore_t[frame]])
            zoom_shore.set_ydata([eta_shore_t[frame]])
        else:
            zoom_shore.set_visible(False)
        v_txt = "n.d." if frame == 0 else f"{v_front[frame]:.2f}"
        front_text.set_text(f"$C_P$: {v_txt} m/s")
        volume_text.set_text(f"$V_{{tot}}$ = {volume[frame]:.2f} m²")
        cfl_text.set_text(f"CFL: {cfl_t[frame]:.2f}")
        time_cadre.set_text(f"Time $t$ = {t[frame]:.1f} s")
        return line_eta, line_h, line_u, line_q, time_cadre

    ani = animation.FuncAnimation(figANIM, update,
                                 frames=range(0, Nt, MOVIE_STRIDE),
                                 interval=50, blit=False)

    # (V0.1.39) movie_format : gif (pillow, historique) ou mp4
    # (FFMpegWriter, exiges si ffmpeg est present ; ECHEC EXPLICITE
    # sinon - pas de repli silencieux : un mp4 promis doit etre un mp4).
    if MOVIE_FORMAT == "mp4":
        if not animation.writers.is_available("ffmpeg"):
            raise ConfigError(
                "[outputs] movie_format = 'mp4' : ffmpeg indisponible "
                "(matplotlib FFMpegWriter). Installer ffmpeg (systeme) "
                "ou basculer movie_format = 'gif'.")
        ani.save(os.path.join(OUTPUT_PATH, "saint_venant_synthesis.mp4"),
                 writer="ffmpeg", fps=MOVIE_FPS, dpi=120,
                 extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p"])
    else:
        ani.save(os.path.join(OUTPUT_PATH, "saint_venant_synthesis.gif"),
                 writer="pillow", fps=MOVIE_FPS, dpi=120)
# plt.show()
# ----------------------------------------------------------------------
# FILM RUN-UP (GIF, optionnel : PLOT_MOVIE_SHORE) — même figure que la
# statique, les séries se dévoilent pas à pas. Produit en DERNIER :
# les statiques et le film bilan sont déjà disponibles.
# ----------------------------------------------------------------------
if PLOT_MOVIE_SHORELINE:
    figRUM = plt.figure(figsize=(12, 11))
    figRUM.suptitle(f"{TITLE} — shoreline [animation]",
                    fontsize=13, y=0.995)
    gsRUM = figRUM.add_gridspec(4, 1, height_ratios=[1.2, 0.95, 0.95, 1.25])
    figRUM.subplots_adjust(top=0.95, bottom=0.03, hspace=0.35)
    ax_rum_v = figRUM.add_subplot(gsRUM[0, 0])
    ax_rum_u = figRUM.add_subplot(gsRUM[1, 0], sharex=ax_rum_v)
    ax_rum_z = figRUM.add_subplot(gsRUM[2, 0], sharex=ax_rum_v)
    ax_rum_txt = figRUM.add_subplot(gsRUM[3, 0])

    line_ruh, = ax_rum_v.plot(t, C_shore_x_t, color="steelblue", lw=1.2,
                              label="$C_{x,shore}$ [m/s]")
    line_ruv, = ax_rum_v.plot(t, C_shore_z_t, color="darkorange", lw=1.2,
                              label="$C_{z,shore}$ [m/s]")
    line_ru,  = ax_rum_v.plot(t, C_shore_t, color="red", lw=1.2,
                              label="$C_{shore}$ [m/s]")
    ax_rum_v.axhline(0, color="black", ls="--", lw=0.8)
    ax_rum_v.set_ylabel("shoreline contact\ncelerity [m/s]")
    ax_rum_v.grid(True, linestyle=":", alpha=0.6)
    ax_rum_v.legend(loc="upper right", fontsize=8)

    # Panneau intermediaire : u_shore (vitesse de l'eau au rivage)
    line_ruu, = ax_rum_u.plot(t, u_shore_t, color="forestgreen", lw=1.2,
                              label="$u_{shore}$ (water velocity) [m/s]")
    ax_rum_u.axhline(0, color="black", ls="--", lw=0.8)
    ax_rum_u.set_ylabel("shoreline\nvelocity [m/s]")
    ax_rum_u.grid(True, linestyle=":", alpha=0.6)
    ax_rum_u.legend(loc="upper right", fontsize=8)

    line_rz, = ax_rum_z.plot(t, eta_shore_t, color=C_ETA, lw=1.5,
                             label="shoreline elevation [m]")
    if np.isfinite(run_up_max):
        ax_rum_z.axhline(run_up_max, color="red", ls="--", lw=1.0,
                         label=f"run_up_max = {run_up_max:.3f} m")
    if np.isfinite(run_up):
        ax_rum_z.axhline(run_up, color="purple", ls=":", lw=1.0,
                         label=f"run_up ({RUNUP_PCT:g} %) = {run_up:.3f} m")
    ax_rum_z.set_xlabel("t [s]")
    ax_rum_z.set_ylabel("elevation [m]", color=C_ETA)
    ax_rum_z.tick_params(axis="y", labelcolor=C_ETA)
    ax_rum_z.grid(True, linestyle=":", alpha=0.6)
    ax_rum_z.legend(loc="lower right", ncol=3, fontsize=8)
    ax_rum_v.set_xlim(t[0], t[-1])
    ax_rum_txt.axis("off")
    ax_rum_txt.text(0.02, 0.98, ru_txt, transform=ax_rum_txt.transAxes,
                    ha="left", va="top", fontsize=10, family="monospace",
                    in_layout=False)

    rum_time = ax_rum_v.text(0.015, 0.97, "Time t = 0.0 s",
                             transform=ax_rum_v.transAxes, ha="left",
                             va="top", fontsize=10)

    def update_ru(frame):
        f = frame + 1
        line_ruh.set_data(t[:f], C_shore_x_t[:f])
        line_ruv.set_data(t[:f], C_shore_z_t[:f])
        line_ru.set_data(t[:f], C_shore_t[:f])
        line_ruu.set_data(t[:f], u_shore_t[:f])
        line_rz.set_data(t[:f], eta_shore_t[:f])
        rum_time.set_text(f"Time t = {t[frame]:.1f} s")
        return line_ruh, line_ruv, line_ru, line_ruu, line_rz, rum_time

    aniRU = animation.FuncAnimation(figRUM, update_ru,
                                    frames=range(0, Nt, MOVIE_STRIDE),
                                    interval=50, blit=False)
    if MOVIE_FORMAT == "mp4":
        if not animation.writers.is_available("ffmpeg"):
            raise ConfigError(
                "[outputs] movie_format = 'mp4' : ffmpeg indisponible "
                "(matplotlib FFMpegWriter). Installer ffmpeg (systeme) "
                "ou basculer movie_format = 'gif'.")
        aniRU.save(os.path.join(OUTPUT_PATH, "saint_venant_shoreline.mp4"),
                   writer="ffmpeg", fps=MOVIE_FPS, dpi=120,
                   extra_args=["-vcodec", "libx264", "-pix_fmt", "yuv420p"])
    else:
        aniRU.save(os.path.join(OUTPUT_PATH, "saint_venant_shoreline.gif"),
                   writer="pillow", fps=MOVIE_FPS, dpi=120)

# (V0.1.42) Solde du tag [MOV] : place AVANT les sections de resultats
# textuelles pour que le tag ouvert ne soit pas pollue par les print().
# Console seule (pas de tee : hors review).
_T_MOV1 = time.perf_counter()
if PLOT_MOVIE_SUMMARY or PLOT_MOVIE_SHORELINE:
    _mv = []
    if PLOT_MOVIE_SUMMARY:
        _mv.append("synthesis")
    if PLOT_MOVIE_SHORELINE:
        _mv.append("shoreline")
    sys.stdout._stream.write(
        f"movies done ({_T_MOV1 - _T_MOV0:.1f} s) : "
        f"{' + '.join(_mv)} ({MOVIE_FRAMES} frames @ {MOVIE_FPS} fps)\n")
else:
    sys.stdout._stream.write(
        "no movie requested "
        f"(movie_summary = {str(PLOT_MOVIE_SUMMARY).lower()}, "
        f"movie_shoreline = {str(PLOT_MOVIE_SHORELINE).lower()})\n")

# ---- (V0.1.33) Sections de resultats : APRES la fin du monitoring ----
# Les copies console des blocs textuels des figures etaient imprimees
# pendant la construction des figures statiques ; elles sont
# maintenant stockees puis affichees ici, une fois les films encodes,
# pour que la section RUN MONITORING reste d'un seul tenant
# ([RUN], [FLASH], [FIG], [MOV] puis resultats).
if PLOT_STATIC_SUMMARY:
    print()
    print(_txt_summary_console, end="")
if PLOT_STATIC_SHORELINE:
    print()
    print(_ru_txt_console, end="")

# ---- Console : produits de sortie (en DERNIER, apres leur creation) ----
# Une ligne par fichier reellement produit. [LOG] journal texte,
# [PIC] image statique (PNG), [MOV] film (GIF). Chaque ligne
# n'apparait QUE si les drapeaux autorisent calcul ET export.
print()
print("OUTPUT PRODUCTS")
print("---------------")
if FLAG_LOG_EXPORT:
    print(f"  [LOG] {len(teleport_events)} teleport event(s), "
          f"{len(flash_events)} flash(s) -> "
          f"{os.path.join(OUTPUT_PATH, f'SW_1D_SOLO_{VERSION_CODE}_notifications.log')}")
print(f"  [LOG] console review -> {_REVIEW_PATH}")
print(f"  [CFG] run {RUN_NAME} (sha256 {RUN_SHA}) -> "
      f"{os.path.join(OUTPUT_PATH, os.path.basename(CONFIG_PATH))}")
if PLOT_STATIC_SUMMARY and FLAG_PNG_EXPORT_SUMMARY:
    print(f"  [PIC] summary figure -> "
          f"{os.path.join(OUTPUT_PATH, f'SW_1D_SOLO_{VERSION_CODE}_summary.png')}")
if PLOT_STATIC_SHORELINE and FLAG_PNG_EXPORT_SHORELINE:
    print(f"  [PIC] shoreline figure -> "
          f"{os.path.join(OUTPUT_PATH, f'SW_1D_SOLO_{VERSION_CODE}_shoreline.png')}")
if PLOT_MOVIE_SUMMARY:
    print(f"  [MOV] summary movie -> "
          f"{os.path.join(OUTPUT_PATH, 'saint_venant_synthesis.' + MOVIE_FORMAT)}")
if PLOT_MOVIE_SHORELINE:
    print(f"  [MOV] shoreline movie -> "
          f"{os.path.join(OUTPUT_PATH, 'saint_venant_shoreline.' + MOVIE_FORMAT)}")

# ---- Chrono (V0.1.26) : bilan temporel par phase -----------------------
_T_END = time.perf_counter()
print()
print("TIMING")
print("-------")
print(f"  setup (config + IC)  : {_T_SIM0 - _T0:7.1f} s")
print(f"  simulation           : {_T_SIM1 - _T_SIM0:7.1f} s")
print(f"  post-processing      : {_T_FIG0 - _T_SIM1:7.1f} s")
print(f"  static figures       : {_T_MOV0 - _T_FIG0:7.1f} s")
# (V0.2.4) pas de film demande -> ligne sans equivoque sur les deux
# drapeaux ; un "0.0 s" avec un format (GIF) laissait croire qu'un
# film avait ete produit (ou tente).
if PLOT_MOVIE_SUMMARY or PLOT_MOVIE_SHORELINE:
    _movies_fmt = ("MP4" if MOVIE_FORMAT == "mp4" else "GIF")
    print(f"  movies ({_movies_fmt})         : {_T_END - _T_MOV0:7.1f} s")
else:
    print(f"  movies (GIF/MOV)     : "
          f"none requested (movie_summary = false, "
          f"movie_shoreline = false)")
print(f"  total                : {_T_END - _T0:7.1f} s")


