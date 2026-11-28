"""
config.py
All the fixed settings of the project in one place: folders, assumptions, external figures and colours.
Every number that comes from an outside source has its source written next to it.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Folders (everything is relative to the root of the repository)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT = ROOT / "results"
FIG = ROOT / "figures"

# ---------------------------------------------------------------------------
# Simulation settings
# ---------------------------------------------------------------------------
SEED = 42                 # fixed random seed, so that every run gives the same numbers
N = 5_000                 # number of Monte Carlo draws
TARGET = 2030             # horizon of the analysis
NOW = 2025                # last complete year in GEM (2026 is not complete in a Sept 2026 file)
H_YEAR = 8.76             # TWh produced in a year by 1 GW running all the time (8,760 hours)

# ---------------------------------------------------------------------------
# Technical assumptions
# ---------------------------------------------------------------------------
# Capacity factors (low, central, high). Wind/solar start from UK DUKES 2025 load factors, raised a little
# for RWE's sunnier US/Australian solar and newer offshore turbines; coal and gas are our own assumptions.
CF_RANGE = {"offshore": (0.33, 0.38, 0.45), "onshore": (0.20, 0.26, 0.33), "solar": (0.09, 0.15, 0.22),
            "coal": (0.40, 0.50, 0.65), "gas": (0.25, 0.40, 0.55)}
CF_MODE = {tech: values[1] for tech, values in CF_RANGE.items()}     # central values only

EF = {"lignite": 1.15, "hard coal": 0.90, "gas": 0.40}   # emission factors, tCO2/MWh (typical European plants)

# GEM technology names -> our three groups
TECH = {"Onshore": "onshore", "Offshore hard mount": "offshore", "Offshore floating": "offshore",
        "Offshore mount unknown": "offshore", "PV": "solar", "Assumed PV": "solar",
        "Unknown": "onshore", "Solar Thermal": "solar"}
RE = ["wind", "utility-scale solar"]                      # renewable types in GEM
FOSSIL = ["coal", "oil/gas"]
PIPE_STATUS = ["announced", "pre-construction", "construction"]

ON_TIME = 0.8          # factor for delays on dated projects
P_CON = 0.95           # probability for a project already under construction
RHO = {"offshore": 0.5, "rest": 0.3}     # correlation between projects of the same group (Gaussian copula)

# Europe for the sector view: EU-27 + UK + Norway + Switzerland
EU27 = ["Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia",
        "Finland", "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania",
        "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia",
        "Spain", "Sweden"]
EUROPE = EU27 + ["United Kingdom", "Norway", "Switzerland"]

# Text patterns used to find each company in GEM's owner and parent columns (\b = whole word)
PEERS = {"RWE": r"\bRWE\b", "EnBW": r"\bEnBW\b", "Uniper": r"Uniper",
         "LEAG / EPH": r"Lausitz Energie|LEAG|Energetický a průmyslový|EP Investment",
         "PGE": r"\bPGE\b", "ENEA": r"\bENEA\b", "TAURON": r"TAURON|Tauron", "CEZ": r"\bCEZ\b|ČEZ",
         "Enel (incl. Endesa)": r"\bEnel\b|Endesa", "Engie": r"ENGIE|Engie",
         "EDF": r"Electricit[ée] de France|\bEDF\b", "Fortum": r"Fortum",
         "Iberdrola": r"Iberdrola|ScottishPower|Avangrid", "Orsted": r"Ørsted|Orsted",
         "Vattenfall": r"Vattenfall", "EDP": r"\bEDP\b"}

# ---------------------------------------------------------------------------
# Carbon prices and margins
# ---------------------------------------------------------------------------
PRICES = [50, 82, 100, 150]     # EUR/tCO2; 82 ~ EUA Dec-26 price, late August 2026 (S&P Global Platts)
MARGINS = [60, 80, 100]         # EUR/MWh before carbon, illustrative values used for break-even prices
RISING_START, RISING_END = 82, 150   # illustrative rising carbon price path 2026 -> 2030 (our own scenario)

# ---------------------------------------------------------------------------
# RWE figures from company sources
# ---------------------------------------------------------------------------
EEMS_COAL_SHARE = 0.75                     # Eemshaven: 25% of its energy already from biomass (RWE Benelux)
RWE_REPORTED_2024 = 3.3 + 9.0 + 5.7        # GW offshore + onshore + solar, pro rata, end 2024 (RWE Annual Report 2024)
REPORTED_SCOPE1 = {2019: 91.7, 2021: 86.9, 2022: 85.4, 2023: 61.9, 2025: 51.9}   # MtCO2e (RWE Factbook 2026, p. 13)
GEN_2022_FOSSIL = 50.0 + 7.2 + 51.7        # TWh lignite + hard coal + gas generated in 2022 (RWE FY2022)
RE_OUTPUT_2022 = 29.2                      # TWh wind + solar generated in 2022 (onshore 17.6, offshore 10.2, solar 1.4)
OTHER_RE_TWH = 1.6 + 4.6                   # TWh hydro + biomass in 2022 (RWE FY2022)
RWE_REPORTED_COMMISSIONED = (2.0, 2.8)     # GW commissioned in 2024 and 2025, all technologies incl. batteries
RWE_GUIDANCE_GW_2026_31 = 5 + 5 + 9        # GW offshore + onshore/solar EU & Australia + US (RWE, 12 Mar 2026)
P_PRE_OLD, P_ANN_OLD = 0.54, 0.34          # Lab 5 RWE-specific probabilities (used in the bridge)

INT_2022 = 0.55                            # RWE-published Scope 1+2 intensity, tCO2e/MWh (Sustainability Report 2023)
INT_PUBLISHED = {2022: 0.55, 2023: 0.48, 2025: 0.43}   # RWE Sustainability Report 2023 and Factbook 2026
SBTI_CUT = 0.711                           # -71.1% intensity 2022 -> 2030 (SBTi-validated, RWE, 16 Jan 2025)
EBITDA_2025, EBITDA_2027 = 5.1, 6.5        # bn EUR: 2025 actual and 2027 guidance midpoint (RWE, 12 Mar 2026)
RESERVE_CF = 0.10                          # a lignite unit in the federal reserve only runs when called

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
GLOBAL_2022 = 11_500 / 3                   # GW of renewables in 2022 implied by the IEA tripling target
IEA_2030 = {"IEA main case (x2.49)": 9_530, "IEA accelerated case (x2.72)": 10_400}   # IEA Renewables 2025
NECP_MULT = {"solar": 670 / 338, "wind": 450 / 231}   # EU final NECPs, 2030 vs 2024 (Ember, 2025)

# Capacity credits (GB Capacity Market de-rating factors as a proxy; Solar Power Portal, 2024)
CREDIT = {"offshore": 0.13, "onshore": 0.085, "solar": 0.015, "coal": 0.90, "gas": 0.90}

# ---------------------------------------------------------------------------
# Colours (one code for the whole project, colour-blind friendly)
# ---------------------------------------------------------------------------
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948",
     "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#9a9893", "grid": "#e6e5e1"}
FUEL_COL = {"coal": "#52514e", "gas": C["orange"], "wind": C["blue"], "solar": C["yellow"],
            "offshore": "#1c5cab", "onshore": C["blue"], "other": C["muted"]}
SCEN_COL = {"Track record": C["orange"], "Current plan": C["blue"], "Full delivery": C["aqua"]}
