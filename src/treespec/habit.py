"""Leaf habit (deciduous / evergreen / semi) for ACT register taxa.

This exists instead of `pilotlib.functional_type` because that function returns
"evergreen native" / "conifer" / "deciduous exotic", which welds leaf habit to
geographic origin. Native versus exotic is retired as a category in this project
(prompts/prompt3.md §0), and the Stage A phenology test needs leaf habit ALONE: the
2020 flight caught deciduous crowns partly defoliated and evergreen crowns unaffected,
so evergreens are the internal control and any origin information is irrelevant to it.

Assignment is by genus, with a species-level override table for the genera that contain
both habits. That override matters more than it looks: Quercus is the second largest
genus here and contains evergreen (ilex, suber, lusitanica) and semi-evergreen
(canariensis, engelmannii, douglasii) species totalling ~2,900 crowns. Putting those in
the deciduous group would contaminate the very contrast the phenology test measures.

Taxa that cannot be assigned confidently return "unknown" rather than a guess, and
"semi" is kept as its own class rather than being folded into either side. Both are
excluded from the deciduous-versus-evergreen contrast and reported separately, so an
uncertain call never silently becomes a data point.

NOTE FOR REVIEW: this table is the agent's botanical assignment, not a register field.
The high-count rows (Eucalyptus, Casuarina, Quercus, Fraxinus, Ulmus, Populus, Platanus,
Pinus) carry the analysis and are unambiguous; the long tail of <100-crown genera does
not move any result. Worth a check by someone who knows the ACT planting list.
"""
import numpy as np
import pandas as pd

EVERGREEN_GENERA = {
    # Australian broadleaf evergreens
    "Eucalyptus", "Corymbia", "Casuarina", "Allocasuarina", "Acacia", "Melaleuca",
    "Callistemon", "Grevillea", "Hakea", "Callitris", "Brachychiton", "Pittosporum",
    # conifers (all evergreen; Larix and Taxodium are the deciduous exceptions and
    # Taxodium is handled below)
    "Pinus", "Cedrus", "Cupressus", "Chamaecyparis", "Picea", "Juniperus", "Platycladus",
    "Calocedrus", "Sequoiadendron", "Thuja", "Abies", "Araucaria",
    # exotic broadleaf evergreens
    "Photinia", "Olea", "Ilex", "Eriobotrya", "Cinnamomum", "Arbutus", "Magnolia",
    "Ligustrum", "Laurus",
}

DECIDUOUS_GENERA = {
    "Quercus", "Fraxinus", "Ulmus", "Populus", "Platanus", "Liquidambar", "Pyrus",
    "Gleditsia", "Prunus", "Pistacia", "Celtis", "Zelkova", "Styphnolobium", "Acer",
    "Crataegus", "Robinia", "Malus", "Castanea", "Betula", "Sorbus", "Koelreuteria",
    "Juglans", "Morus", "Liriodendron", "Tilia", "Melia", "Salix", "Alnus", "Ginkgo",
    "Phellodendron", "Sapium", "Parrotia", "Albizia", "Firmiana", "Lagerstroemia",
    "Cercis", "Carpinus", "Taxodium", "Fagus", "Catalpa", "Aesculus", "Nyssa",
}

# Species that do not follow their genus. Keys are the register's `sp_list` spelling.
SPECIES_OVERRIDE = {
    "Quercus_ilex": "evergreen",
    "Quercus_suber": "evergreen",
    # lusitanica as used in Australian registers is an evergreen/near-evergreen oak and is
    # widely suspected of being a misapplication for Q. x hispanica; treated as evergreen
    # on the register's own terms, and flagged because 2,155 crowns ride on it
    "Quercus_lusitanica": "evergreen",
    "Quercus_canariensis": "semi",      # semi-evergreen, holds leaf into winter
    "Quercus_engelmannii": "semi",
    "Quercus_douglasii": "semi",
    "Quercus_acutissima": "semi",       # marcescent, holds dead leaf
    "Quercus_phellos": "deciduous",
    "Pistacia_chinensis": "deciduous",
    "Brachychiton_populneus": "evergreen",
    "Brachychiton_acerifolius": "semi",
}

UNKNOWN_TAXA = {"Unknown", "X", "nan"}

# Genera that contain more than one habit, so a genus-only label ("Quercus_sp.") cannot be
# resolved. Every OTHER genus-only label is resolvable: Eucalyptus_sp. is evergreen and
# Populus_sp. is deciduous whichever species it turns out to be. Treating all `_sp.` labels
# as unknown would discard ~11,000 crowns for no reason, and would bias the discard towards
# the commonest genera, which is where the register is laziest about species.
MIXED_HABIT_GENERA = {g.split("_")[0] for g in SPECIES_OVERRIDE
                      if SPECIES_OVERRIDE[g] != "deciduous"} | {"Quercus", "Brachychiton"}


def leaf_habit(sp_list):
    """Map register `sp_list` strings to deciduous / evergreen / semi / unknown."""
    sp = pd.Series(np.asarray(sp_list, dtype=object)).astype(str)
    genus = sp.str.split("_").str[0]
    out = pd.Series("unknown", index=sp.index, dtype=object)
    out[genus.isin(DECIDUOUS_GENERA)] = "deciduous"
    out[genus.isin(EVERGREEN_GENERA)] = "evergreen"
    for k, v in SPECIES_OVERRIDE.items():        # species beats genus
        out[sp == k] = v
    # genus-only labels keep their genus habit unless the genus spans habits
    out[sp.str.endswith("_sp.") & genus.isin(MIXED_HABIT_GENERA)] = "unknown"
    out[sp.isin(UNKNOWN_TAXA) | genus.isin(UNKNOWN_TAXA)] = "unknown"
    return out.values


def coverage_report(sp_list):
    """Crown counts by habit, and the taxa that could not be assigned. Print before use."""
    h = leaf_habit(sp_list)
    sp = pd.Series(np.asarray(sp_list, dtype=object)).astype(str)
    tab = pd.Series(h).value_counts()
    unk = sp[h == "unknown"].value_counts()
    return tab, unk
