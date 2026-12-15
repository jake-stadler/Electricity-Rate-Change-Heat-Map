"""Shared lookups and name matching used across the numbered notebooks."""
import io
import os
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Two different years run through the pipeline.
# BASE_YEAR: what is held fixed for every data year (user decision, 2026-12-08): the Census inputs (DHC, ACS, PUMS), the
#   county model's fitted coefficients, the farm count, and the blocks and territory polygons behind the IPF seed.
# YEAR: the data year being estimated (EIA-861 files, state totals, utility prices, output file names). It defaults to
#   BASE_YEAR; set the EIA_YEAR environment variable to run another year.
BASE_YEAR = 2020
YEAR = int(os.environ.get('EIA_YEAR', BASE_YEAR))

EIA861_URLS = ['https://www.eia.gov/electricity/data/eia861/archive/zip/f861{}.zip',     # earlier years
               'https://www.eia.gov/electricity/data/eia861/zip/f861{}.zip']             # latest year
# Published state totals, 2010 onward, used to check our utility sums
EIA_STATE_TOTALS_URL = 'https://www.eia.gov/electricity/data/state/xls/861/HS861%202010-.xlsx'


def fetch_eia861(year: int, data: Path = Path('Data')) -> Path:
    """Return the folder with `year`'s EIA-861 files, downloading and unzipping them if they are not there."""
    out = data / 'eia861' / str(year)
    if (out / f'Sales_Ult_Cust_{year}.xlsx').exists():
        return out
    for url in EIA861_URLS:
        r = requests.get(url.format(year), timeout=300)
        if r.ok and r.content[:2] == b'PK':      # a missing year redirects to a web page, not a zip
            zipfile.ZipFile(io.BytesIO(r.content)).extractall(out)
            assert (out / f'Sales_Ult_Cust_{year}.xlsx').exists(), f'{url.format(year)} has no Sales_Ult_Cust_{year}.xlsx'
            return out
    raise FileNotFoundError(f'No EIA-861 zip found for {year}')


def fetch_eia_state_totals(year: int, data: Path = Path('Data')) -> Path:
    """Return the cached file of EIA's published state totals, downloading it if it does not cover `year`."""
    path = data / 'eia861' / 'HS861_2010-.xlsx'
    def covers(p):
        years = pd.read_excel(p, sheet_name='Total Electric Industry', usecols=[0], header=None)[0]
        return bool((pd.to_numeric(years, errors='coerce') == year).any())
    if not (path.exists() and covers(path)):
        r = requests.get(EIA_STATE_TOTALS_URL, timeout=300)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
        assert covers(path), f'EIA state totals do not include {year}'
    return path


def county_housing_units(year: int, fips: pd.Series, census_units: pd.Series, data: Path = Path('Data')) -> pd.Series:
    """County housing units for the data year, aligned with `fips`. `census_units` are the BASE_YEAR census counts.

    Other years come from the table built by notebook 01b (census count x growth in the Census annual estimates).
    """
    if year == BASE_YEAR:
        return census_units
    t = pd.read_csv(data / '01b_county_housing_units.csv', dtype={'fips': str}).set_index('fips')
    assert f'hu_{year}' in t.columns, f'No housing units for {year}: extend notebook 01b'
    assert (fips.map(t['census_units']) == census_units).all(), 'Notebook 01b is out of date: rerun it'
    return fips.map(t[f'hu_{year}'])

FIPS_TO_ABBR = {
    '01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC',
    '12': 'FL', '13': 'GA', '15': 'HI', '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY',
    '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO', '30': 'MT',
    '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
    '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT',
    '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY',
}  # 50 states + DC

# Notebooks 03-05 price bundled utilities only, so they leave out both sets below; notebook 06 prices those states.
# DEFERRED_STATES: the five added on 2026-12-07 (notebook 02 uses it to compare the model with and without them).
# SPLIT_STATES: delivery and energy sold separately, priced by split_state_prices. Texas is priced by texas_prices.
DEFERRED_STATES = {'TX', 'PA', 'OH', 'IL', 'MD'}
SPLIT_STATES = {'CA', 'NY', 'MA', 'NJ', 'CT', 'NH', 'ME', 'RI', 'DC', 'DE', 'PA', 'OH', 'IL', 'MD'}

# Utilities that merged during a data year while both still reported it, so customers are counted twice:
# (year, state, absorbed utility, successor, evidence). The entry applies to that year only.
UTILITY_MERGES = [
    (2020, 'AK', 599, 3522, 'Chugach Electric absorbed Anchorage Municipal Light & Power on 2020-10-30 (Mergers_2020.xlsx). '
                            "Chugach's residential customers went from 71,794 (2019) to 96,362 (2020) while ML&P also reported "
                            '24,881 (notebook 01b section 6); user decision 2026-12-08'),
]


def merge_sales(sales: pd.DataFrame, year: int) -> pd.DataFrame:
    """Apply UTILITY_MERGES to Sales_Ult_Cust (original column names, footnote rows already dropped).

    Residential revenue and sales are added to the successor, its customer count is kept (it already includes the
    absorbed utility's customers), and the absorbed utility's row is dropped. Other sectors' columns are not merged.
    """
    out = sales.copy()
    for y, state, old, new, _ in UTILITY_MERGES:
        if y != year:
            continue
        gone = (out['State'] == state) & (out['Utility Number'] == old)
        kept = (out['State'] == state) & (out['Utility Number'] == new)
        assert gone.sum() == 1 and kept.sum() == 1, f'Expected one row each for utilities {old} and {new}'
        assert out.loc[gone, 'Part'].item() == out.loc[kept, 'Part'].item()
        for col in ['Thousand Dollars', 'Megawatthours']:
            out.loc[kept, col] = pd.to_numeric(out.loc[kept, col]).item() + pd.to_numeric(out.loc[gone, col]).item()
        out = out[~gone]
    return out


def merge_territory(territory: pd.DataFrame, year: int) -> pd.DataFrame:
    """Drop the absorbed utilities of UTILITY_MERGES from Service_Territory; the successor must list their counties."""
    out = territory
    for y, state, old, new, _ in UTILITY_MERGES:
        if y != year:
            continue
        gone = (out['State'] == state) & (out['Utility Number'] == old)
        kept = (out['State'] == state) & (out['Utility Number'] == new)
        assert set(out.loc[gone, 'County']) <= set(out.loc[kept, 'County']), f'Utility {new} does not list all of {old}'
        out = out[~gone]
    return out


# --- Territory and seed exceptions -------------------------------------------------------------------------------
# Every manual exception lives in territory_exceptions.csv (one row each, with its evidence and source), not in code.
#   add_pair      EIA's county list omits a county the utility serves
#   remove_pair   EIA lists a county the utility does not serve (equipment only, gas-only service, wrong county)
#   set_homes     the seed weight of a listed pair is `homes` homes (replaces its polygon homes, before the floor)
#   no_polygon    the utility's polygon is known to be wrong in that county: the pair gets the county's housing units
#   cap_ratio     the pair holds at most `cap_ratio` x the polygon homes in that county (after any set_homes) customers:
#                 the IPF freezes the pair at its cap and refits the rest, and what no longer fits shows up as misplaced
#                 customers. Only the polygon-seed runs (notebooks 05 and 06) apply it; the binary-seed run (03) does not.
# `years` is blank (all years), one year, or ranges such as 2021-2023,2025. `status` is applied (used), proposed (a claim
# not yet verified, ignored) or rejected (checked and not accepted, kept as a record). Only applied rows change results.
# add_pair and remove_pair change the pair lists, so rerun from notebook 02; set_homes, no_polygon and cap_ratio only
# change the seed and flows, so rerun from notebook 05. See CLAUDE.md for the evidence standard.
EXCEPTIONS_FILE = Path(__file__).parent / 'territory_exceptions.csv'
EXCEPTION_ACTIONS = ('add_pair', 'remove_pair', 'set_homes', 'no_polygon', 'cap_ratio')
EXCEPTION_STATUSES = ('applied', 'proposed', 'rejected')
EXCEPTION_COLUMNS = ['action', 'state', 'utility_number', 'fips', 'homes', 'cap_ratio', 'years', 'status', 'found_year', 'checked_by',
                     'date_checked', 'utility', 'county', 'evidence', 'source_url']


def _parse_years(spec: str):
    """'' -> None (every year); '2021', '2021-2023' or '2020,2022-2023' -> frozenset of years."""
    spec = str(spec).strip()
    if not spec:
        return None
    years = set()
    for part in spec.split(','):
        first, _, last = part.strip().partition('-')
        years.update(range(int(first), int(last or first) + 1))
    return frozenset(years)


def _applies(years, year: int) -> bool:
    return not isinstance(years, frozenset) or year in years


def load_exceptions(path: Path = EXCEPTIONS_FILE) -> pd.DataFrame:
    """Read and check territory_exceptions.csv. Stops with a message on any malformed row."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(df.columns) == EXCEPTION_COLUMNS, f'{path.name} columns must be {EXCEPTION_COLUMNS}'
    where = lambda bad: f'{path.name}: rows {list(df.index[bad] + 2)}'      # spreadsheet row numbers
    assert df['action'].isin(EXCEPTION_ACTIONS).all(), where(~df['action'].isin(EXCEPTION_ACTIONS)) + ': unknown action'
    assert df['status'].isin(EXCEPTION_STATUSES).all(), where(~df['status'].isin(EXCEPTION_STATUSES)) + ': unknown status'
    bad = ~df['fips'].str.fullmatch(r'\d{5}') | ~df['state'].str.fullmatch(r'[A-Z]{2}') | ~df['utility_number'].str.fullmatch(r'\d+')
    assert not bad.any(), where(bad) + ': state, utility_number or fips malformed (fips keeps its leading zero, 5 digits)'
    bad = ~df['years'].str.strip().str.fullmatch(r'|\d{4}(-\d{4})?(\s*,\s*\d{4}(-\d{4})?)*')
    assert not bad.any(), where(bad) + ': years must be blank, 2021, 2021-2023 or 2020,2022-2023'
    df['years_set'] = pd.Series([_parse_years(s) for s in df['years']], index=df.index, dtype=object)
    homes = pd.to_numeric(df['homes'].replace('', np.nan), errors='coerce')
    bad = (df['action'] == 'set_homes') & ~(homes > 0)
    assert not bad.any(), where(bad) + ': set_homes needs homes > 0'
    bad = (df['action'] != 'set_homes') & homes.notna()
    assert not bad.any(), where(bad) + ': homes only applies to set_homes'
    df['homes'] = homes
    ratio = pd.to_numeric(df['cap_ratio'].replace('', np.nan), errors='coerce')
    bad = (df['action'] == 'cap_ratio') & ~(ratio > 0)
    assert not bad.any(), where(bad) + ': cap_ratio needs a cap_ratio above 0'
    bad = (df['action'] != 'cap_ratio') & ratio.notna()
    assert not bad.any(), where(bad) + ': cap_ratio only applies to the cap_ratio action'
    df['cap_ratio'] = ratio
    used = df['status'] == 'applied'
    for col in ['evidence', 'checked_by', 'date_checked']:
        bad = used & (df[col].str.strip() == '')
        assert not bad.any(), where(bad) + f': an applied exception needs {col}'
    bad = used & ~df['date_checked'].str.fullmatch(r'\d{4}-\d{2}-\d{2}')
    assert not bad.any(), where(bad) + ': date_checked must be YYYY-MM-DD'
    # one applied row per pair and action in any year, and no pair both re-weighted and given no polygon
    rows = df[used].assign(utility_number=lambda d: d['utility_number'].astype(int))
    for (a, b) in [(i, j) for i in rows.index for j in rows.index if i < j]:
        x, y = rows.loc[a], rows.loc[b]
        if (x['state'], x['utility_number'], x['fips']) != (y['state'], y['utility_number'], y['fips']):
            continue
        overlap = x['years_set'] is None or y['years_set'] is None or bool(x['years_set'] & y['years_set'])
        assert not overlap or {x['action'], y['action']} not in ({x['action']}, {'set_homes', 'no_polygon'}, {'add_pair', 'remove_pair'}), \
            f'{path.name}: rows {a + 2} and {b + 2} conflict (same pair, {x["action"]} and {y["action"]}, overlapping years)'
    return df


EXCEPTIONS = load_exceptions()


def _entries(action: str) -> list:
    """Applied rows of one action as (years, state, utility number, county FIPS, evidence), plus homes for set_homes."""
    d = EXCEPTIONS[(EXCEPTIONS['action'] == action) & (EXCEPTIONS['status'] == 'applied')]
    out = [(r.years_set, r.state, int(r.utility_number), r.fips, r.evidence) for r in d.itertuples()]
    extra = {'set_homes': 'homes', 'cap_ratio': 'cap_ratio'}.get(action)
    return [e + (n,) for e, n in zip(out, d[extra])] if extra else out


TERRITORY_ADDITIONS = _entries('add_pair')
TERRITORY_REMOVALS = _entries('remove_pair')
SEED_SET_HOMES = _entries('set_homes')
SEED_CAP_RATIO = _entries('cap_ratio')
SEED_NO_POLYGON = _entries('no_polygon')


def active_corrections(entries: list, year: int) -> list:
    """The entries of TERRITORY_ADDITIONS, TERRITORY_REMOVALS, SEED_SET_HOMES or SEED_NO_POLYGON that apply to `year`."""
    return [e for e in entries if _applies(e[0], year)]


def exceptions_report(year: int = None, statuses=('applied',)) -> pd.DataFrame:
    """The exceptions table for a year (every year if None), for notebooks and for the published list of corrections."""
    d = EXCEPTIONS[EXCEPTIONS['status'].isin(statuses)]
    d = d[[year is None or _applies(s, year) for s in d['years_set']]]
    return d.drop(columns='years_set').reset_index(drop=True)


def correct_territory_pairs(pairs: pd.DataFrame, year: int) -> pd.DataFrame:
    """Apply the add_pair, then the remove_pair exceptions. Added pairs copy the utility-state's other columns."""
    new = []
    for _, state, utility, fips, _ in active_corrections(TERRITORY_ADDITIONS, year):
        own = pairs[(pairs['State'] == state) & (pairs['Utility Number'] == utility)]
        assert len(own), f'Utility {utility} has no pairs in {state}'
        if fips not in set(own['fips']):
            new.append(own.iloc[[0]].assign(fips=fips))
    out = pd.concat([pairs, *new], ignore_index=True)
    for _, state, utility, fips, _ in active_corrections(TERRITORY_REMOVALS, year):
        own = (out['State'] == state) & (out['Utility Number'] == utility)
        drop = own & (out['fips'] == fips)
        assert not drop.any() or (own & ~drop).any(), f'Removing {fips} would leave utility {utility} with no county in {state}'
        out = out[~drop]
    return out.reset_index(drop=True)


def apply_seed_exceptions(polygon_homes: pd.DataFrame, year: int = None) -> pd.DataFrame:
    """Apply the no_polygon and set_homes exceptions to the table of polygon homes written by notebook 04.

    no_polygon: 'has polygon' becomes False, so the pair gets the county's housing units as its weight.
    set_homes: 'homes inside', 'homes equal' and 'homes smallest' all become the given number of homes (at most the
    county's), and 'has polygon' becomes True. A weight only counts against the other pairs listed in the same county.
    cap_ratio: a column 'max customers' = cap_ratio x 'homes inside' (after set_homes) is added; it is NaN for every other
    pair. The pair must have polygon homes in the county (a cap of 0 would be a hard zero).
    A row that matches no listed pair in the year is skipped (EIA may not list the pair that year).
    """
    year = YEAR if year is None else year
    out = polygon_homes.copy()
    key = pd.MultiIndex.from_frame(out[['State', 'Utility Number', 'fips']])
    listed = pd.MultiIndex.from_tuples([e[1:4] for e in active_corrections(SEED_NO_POLYGON, year)])
    hit = key.isin(listed)
    assert (out.loc[hit, 'homes inside'] == 0).all(), 'A polygon now has homes in an excepted county: review the no_polygon rows'
    out.loc[hit, 'has polygon'] = False
    if hit.any():
        print(f'Pairs treated as having no polygon (no_polygon exceptions): {hit.sum()}')
    n_set = 0
    for _, state, utility, fips, _, homes in active_corrections(SEED_SET_HOMES, year):
        hit = (out['State'] == state) & (out['Utility Number'] == utility) & (out['fips'] == fips)
        if hit.any():
            assert (out.loc[hit, 'county homes'] >= homes).all(), f'set_homes {homes} exceeds the homes of county {fips}'
            out.loc[hit, ['homes inside', 'homes equal', 'homes smallest']] = homes
            out.loc[hit, 'has polygon'] = True
            n_set += 1
    if n_set:
        print(f'Pairs given a set number of homes (set_homes exceptions): {n_set}')
    out['max customers'] = np.nan
    n_cap = 0
    for _, state, utility, fips, _, ratio in active_corrections(SEED_CAP_RATIO, year):
        hit = (out['State'] == state) & (out['Utility Number'] == utility) & (out['fips'] == fips)
        if hit.any():
            assert (out.loc[hit, 'homes inside'] > 0).all(), f'cap_ratio on {state} {utility} {fips}: the polygon has no homes there'
            out.loc[hit, 'max customers'] = ratio * out.loc[hit, 'homes inside']
            n_cap += 1
    if n_cap:
        print(f'Pairs capped at a ratio of their polygon homes (cap_ratio exceptions): {n_cap}')
    return out


# --- Seed weights, shared by notebooks 05 and 06 --------------------------------------------------------------------
SEED_FLOOR = 0.001      # share of the county's homes added to every listed pair's weight (user's decision, 2026-12-08)


def seed_fallback(p: pd.DataFrame):
    """Which listed pairs of a table with notebook 04's columns take the county's housing units as weight.

    Returns (fallback, unusable, no_homes): `no_homes` marks pairs whose polygon holds no homes in the county, `unusable`
    those whose utility-state has no homes in any listed county (its polygon cannot be used), and `fallback` the pairs
    with no polygon or an unusable one.
    """
    no_homes = p['has polygon'] & (p['homes inside'] == 0)
    unusable = p['has polygon'] & no_homes.groupby([p['Utility Number'], p['State']]).transform('all')
    return ~p['has polygon'] | unusable, unusable, no_homes


def seed_weights(p: pd.DataFrame, rule: str, floor: float = SEED_FLOOR, fallback=None) -> np.ndarray:
    """Polygon-seed weight of each listed pair: polygon homes under `rule` ('equal' or 'smallest') plus `floor` of the
    county's homes; the county's housing units where the polygon is missing or unusable (`seed_fallback`)."""
    if fallback is None:
        fallback = seed_fallback(p)[0]
    w = np.where(fallback, p['county homes'], p[f'homes {rule}'] + floor * p['county homes'])
    assert (w[p['county homes'] > 0] > 0).all()
    return w


# Texas wires company-years excused from notebook 02's check against Advanced_Meters (customers within 2% of residential
# meters): (year, EIA utility number) -> why. The customer counts are kept (user decision, 2026-12-09). The meter file is
# the odd one out here: AEP Texas Central's customers grow 1-1.7% a year (761K in 2022, 774K in 2023) while its meters jump
# 4% in 2022 (791K) and fall back in 2024 (785K); AEP Texas North shows the same. Cause unknown: a reporting change at AEP,
# or inactive meters counted in the meter total (not settled; ERCOT retail-market reports could show active vs inactive).
_AEP_METERS = 'AEP residential meter count jumps 2022-2023 while its customer count grows steadily; see comment above'
TX_METER_CHECK_EXEMPT = {(year, utility): _AEP_METERS for year in (2022, 2023) for utility in (3278, 20404)}
# 3278 AEP Texas Central Company, 20404 AEP Texas North Company

# California: notebook 06 checks that the customers of the CCAs assigned to a delivery utility do not exceed its delivery-only
# (Part C) customers. In a launch year they can: the utility's count looks like a 12-month average, the CCAs' own counts do not.
# 2021, SDG&E (16609): 33,869 delivery-only against 50,773 for Clean Energy Alliance (launched May 2021, 44,456), Solana Beach
# (6,306) and San Diego Community Power (11); 33,869 is two thirds of 50,773, as eight months of an average would give
# (50,773 x 8/12 = 33,849), while the MWh agree (148,294 delivery-only, 148,173 for the CCAs).
# Rates use Part C counts and CCA revenue per kWh, so they are not affected; notebook 07a scales the CCAs down to fit.
_CCA_LAUNCH = 'CCA customers exceed the delivery utility\'s delivery-only count in a launch year; see comment above'
CCA_COUNT_CHECK_EXEMPT = {(2021, 16609): _CCA_LAUNCH}


def add_texas_wires(sales: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
    """Add Texas's wires utilities to Sales_Ult_Cust as Part C rows, for customer counts by wires utility only.

    In the competitive area, retailers report bundled sales on Part D, and the wires companies appear only in
    Delivery_Companies (same layout, header=2). Part D customers are not added: a co-op's Part D sales (Nueces) are
    retail sales over other companies' wires (its meter count equals its Part A + delivery customers, notebook 02).
    Do not use the result for revenue or sales: Part D already includes delivery.
    """
    wires = delivery[delivery['State'].notna()]
    assert (wires['State'] == 'TX').all() and (wires['Part'] == 'C').all()
    return pd.concat([sales, wires[sales.columns]], ignore_index=True)


# Texas utility territories come from the Public Utility Commission of Texas map instead of HIFLD (user decision,
# 2026-12-07; notebook 04). Its polygons carry no EIA number, so each is matched by name: COMPANY_NAME, plus '[CCN_NO]'
# where two polygons share a name. The comment on each line is the EIA-861 name. Map viewer:
# https://experience.arcgis.com/experience/a097c23753814128aba0de41bbd729cd
PUCT_TX_UTILITY = {
    'Bailey County Electric Coop Association': 1169,  # Bailey County Elec Coop Assn
    'Bandera Electric Cooperative, Inc.': 1175,  # Bandera Electric Coop, Inc
    'Bartlett Electric Cooperative, Inc.': 1273,  # Bartlett Electric Coop, Inc
    'Big Country Electric Cooperative, Inc.': 1591,  # Big Country Electric Coop, Inc
    'Bluebonnet Electric Cooperative, Inc.': 1892,  # Bluebonnet Electric Coop, Inc
    'Bowie-Cass Electric Cooperative, Inc.': 2049,  # Bowie-Cass Electric Coop, Inc
    'Central Texas Electric Cooperative, Inc.': 3282,  # Central Texas Elec Coop, Inc
    'Cherokee County Electric Cooperative Association': 3470,  # Cherokee County Elec Coop Assn
    'Coleman County Electric Cooperative, Inc.': 3938,  # Coleman County Elec Coop, Inc
    'Comanche Electric Cooperative Association': 4295,  # Comanche County Elec Coop Assn
    'Concho Valley Electric Cooperative, Inc.': 4146,  # Concho Valley Elec Coop Inc
    'CoServ Electric Cooperative, Inc.': 5078,  # Denton County Elec Coop, Inc
    'Deaf Smith Electric Cooperative, Inc.': 4939,  # Deaf Smith Electric Coop, Inc
    'Deep East Texas Electric Cooperative, Inc.': 4975,  # Deep East Texas Elec Coop Inc
    'Fannin County Electric Cooperative, Inc.': 6173,  # Fannin County Electric Coop
    'Farmers Electric Cooperative, Inc. [30054]': 6198,  # Farmers Electric Coop, Inc - (NM)
    'Farmers Electric Cooperative, Inc. [30055]': 6182,  # Farmers Electric Coop, Inc - (TX)
    'Fayette Electric Cooperative, Inc.': 6183,  # Fayette Electric Coop, Inc
    'Fort Belknap Electric Cooperative, Inc.': 6611,  # Fort Belknap Electric Coop Inc
    'Grayson-Collin Electric Cooperative, Inc.': 7559,  # Grayson-Collin Elec Coop, Inc
    'Greenbelt Electric Cooperative, Inc.': 7561,  # Greenbelt Electric Coop, Inc
    'Guadalupe Valley Electric Cooperative, Inc.': 7752,  # Guadalupe Valley Elec Coop Inc
    'Hamilton County Electric Cooperative Association': 7979,  # Hamilton County Elec Coop Assn
    'Harmon Electric Association, Inc.': 8183,  # Harmon Electric Assn Inc
    'Heart of Texas Electric Cooperative, Inc.': 55982,  # Heart of Texas Electric Coop
    'HILCO Electric Cooperative, Inc.': 8620,  # HILCO Electric Cooperative, Inc.
    'Houston County Electric Cooperative, Inc.': 8898,  # Houston County Elec Coop Inc
    'J-A-C Electric Cooperative, Inc.': 9422,  # J-A-C Electric Coop Inc
    'Jackson Electric Cooperative, Inc.': 9590,  # Jackson Electric Coop, Inc - (TX)
    'Jasper-Newton Electric Cooperative, Inc.': 9668,  # Jasper-Newton Elec Coop, Inc
    'Karnes Electric Cooperative, Inc.': 10009,  # Karnes Electric Coop Inc
    'Lamar County Electric Cooperative Association': 10649,  # Lamar County Elec Coop Assn
    'Lamb County Electric Cooperative, Inc.': 10625,  # Lamb County Electric Coop, Inc
    'Lea County Electric Cooperative, Inc.': 10817,  # Lea County Electric Coop, Inc
    'Lighthouse Electric Cooperative, Inc.': 11014,  # Lighthouse Electric Coop, Inc
    'Lyntegar Electric Cooperative, Inc.': 11364,  # Lyntegar Electric Coop, Inc
    'Magic Valley Electric Cooperative, Inc.': 11501,  # Magic Valley Electric Coop Inc
    'Medina Electric Cooperative, Inc.': 12268,  # Medina Electric Coop, Inc
    'Mid-South Electric Cooperative Association': 12452,  # Mid-South Electric Coop Assn
    'Navarro County Electric Cooperative, Inc.': 13332,  # Navarro County Elec Coop, Inc
    'Navasota Valley Electric Cooperative, Inc.': 16146,  # Navasota Valley Elec Coop, Inc
    'North Plains Electric Cooperative, Inc.': 13757,  # North Plains Electric Coop Inc
    'Nueces Electric Cooperative, Inc.': 13830,  # Nueces Electric Cooperative
    'Panola-Harrison Electric Cooperative, Inc.': 14424,  # Panola-Harrison Elec Coop, Inc
    'Pedernales Electric Cooperative, Inc.': 14626,  # Pedernales Electric Coop, Inc
    'PenTex Energy': 4262,  # Cooke County Elec Coop Assn
    'Rio Grande Electric Cooperative, Inc.': 16057,  # Rio Grande Electric Coop, Inc
    'Rita Blanca Electric Cooperative, Inc.': 16063,  # Rita Blanca Electric Coop, Inc
    'Rusk County Electric Cooperative, Inc.': 16461,  # Rusk County Electric Coop, Inc
    'Sam Houston Electric Cooperative, Inc.': 16613,  # Sam Houston Electric Coop Inc
    'San Bernard Electric Cooperative, Inc.': 16638,  # San Bernard Electric Coop, Inc
    'San Patricio Electric Cooperative, Inc.': 16627,  # San Patricio Electric Coop Inc
    'South Plains Electric Cooperative, Inc.': 17561,  # South Plains Electric Coop Inc
    'Southwest Arkansas Electric Cooperative Corp.': 17671,  # Southwest Arkansas E C C
    'Southwest Rural Electric Association, Inc.': 17681,  # Southwest Rural Elec Assn Inc
    'Southwest Texas Electric Cooperative, Inc.': 17693,  # Southwest Texas Elec Coop, Inc
    'Southwestern Electric Cooperative, Inc.': 17715,  # Southwestern Electric Coop Inc - (NM)
    'Swisher Electric Cooperative, Inc.': 18199,  # Swisher Electric Coop, Inc
    'Taylor Electric Cooperative, Inc.': 27369,  # Taylor Electric Coop Inc - (TX)
    'Tri-County Electric Cooperative, Inc. [XXXXX]': 19160,  # Tri-County Electric Coop, Inc (OK)
    'Tri-County Electric Cooperative, Inc. [30162]': 19159,  # Tri-County Electric Coop, Inc (TX)
    'Trinity Valley Electric Cooperative, Inc.': 18976,  # Trinity Valley Elec Coop Inc
    'United Electric Cooperative Services, Inc.': 19490,  # United Electric Coop Service Inc - (TX)
    'Upshur-Rural Electric Cooperative Corp.': 19579,  # Upshur Rural Elec Coop Corp
    'Victoria Electric Cooperative, Inc.': 19806,  # Victoria Electric Coop, Inc
    'Wharton County Electric Cooperative, Inc.': 20472,  # Wharton County Elec Coop, Inc
    'Wise Electric Cooperative, Inc.': 20948,  # Wise Electric Coop Inc
    'Wood County Electric Cooperative, Inc.': 20927,  # Wood County Electric Coop, Inc
    'Austin Energy': 1015,  # Austin Energy
    'Bartlett City of': 1287,  # City of Bartlett - (TX)
    'Bastrop Power & Light': 1324,  # City of Bastrop - (TX)
    'Bellville Light & Power System': 1519,  # City of Bellville - (TX)
    'Boerne Utilities': 1913,  # City of Boerne
    'Bowie Utilities': 2050,  # City of Bowie - (TX)
    'Brady Water & Light Works': 2135,  # City of Brady - (TX)
    'Brenham Municipal Light & Power System': 2194,  # City of Brenham - (TX)
    'Bridgeport Light & Power System': 2210,  # City of Bridgeport - (TX)
    'Brownfield Municipal Power & Light': 2404,  # City of Brownfield - (TX)
    'Brownsville Public Utilities Board': 2409,  # Brownsville Public Utilities Board
    'BTU Rural Electric Division': 2442,  # City of Bryan - (TX)
    'Burnet Utilities': 2559,  # City of Burnet - (TX)
    'Caldwell City Government': 2800,  # City of Caldwell
    'Castroville Utility System': 3168,  # City of Castroville - (TX)
    'Coleman Municipal Power & Light Department': 3923,  # City of Coleman - (TX)
    'College Station Utilities': 3940,  # City of College Station - (TX)
    'CPS Energy': 16604,  # City of San Antonio - (TX)
    'Cuero Electric Utility': 4610,  # City of Cuero - (TX)
    'Denton Municipal Electric': 5063,  # City of Denton - (TX)
    'Electra Electric Department': 5744,  # City of Electra - (TX)
    'Farmersville Municipal Light & Power': 6203,  # City of Farmersville - (TX)
    'Flatonia Electric Department': 6396,  # City of Flatonia - (TX)
    'Floresville Electric Light & Power System': 6427,  # City of Floresville
    'Floydada Electric Department': 6472,  # City of Floydada - (TX)
    'Fredericksburg Electric Utility': 6758,  # City of Fredericksburg - (TX)
    'Garland Power & Light System': 6958,  # City of Garland - (TX)
    'Georgetown Utility Systems': 7129,  # City of Georgetown - (TX)
    'Giddings Light & Power System': 7184,  # City of Giddings - (TX)
    'Goldsmith City Government': 7419,  # City of Goldsmith - (TX)
    'Goldthwaite Utilities': 7368,  # City of Goldthwaite - (TX)
    'Gonzales Electric System': 7370,  # City of Gonzales - (TX)
    'Granbury Municipal Electric Department': 7480,  # City of Granbury - (TX)
    'Greenville Electric Utility System': 7634,  # City of Greenville - (TX)
    'Hallettsville Municipal Utilities': 7958,  # City of Hallettsville - (TX)
    'Hearne Municipal Electric System': 8359,  # City of Hearne - (TX)
    'Hemphill City Government': 8432,  # City of Hemphill - (TX)
    'Hempstead Electric Department': 8435,  # City of Hempstead - (TX)
    'Hondo Electric System': 8801,  # City of Hondo - (TX)
    'Jasper Light & Power System': 9664,  # City of Jasper - (TX)
    'Kerrville Public Utility Board': 28604,  # Kerrville Public Utility Board
    'Kirbyville Light & Power Company': 10359,  # Kirbyville Light & Power Co
    'La Grange Utilities': 10532,  # City of La Grange - (TX)
    'Lampasas Public Utilities': 10656,  # City of Lampasas - (TX)
    'Lexington Municipal Electric Department': 10969,  # City of Lexington - (TX)
    'Liberty Municipal Electric System': 10982,  # City of Liberty - (TX)
    'Livingston Municipal Electric System': 11097,  # City of Livingston - (TX)
    'Llano Utilities': 11103,  # City of Llano - (TX)
    'Lockhart Utilities': 11119,  # City of Lockhart - (TX)
    'Lubbock Power & Light System': 11292,  # City of Lubbock - (TX)
    'Luling Utilities': 11316,  # City of Luling - (TX)
    'Mason Utilities': 11793,  # City of Mason - (TX)
    'Moulton Electric Department': 13025,  # City of Moulton - (TX)
    'New Braunfels Utilities': 13418,  # City of New Braunfels - (TX)
    'Newton Municipal Utilities': 13603,  # City of Newton - (TX)
    'Robstown Utility System': 16175,  # City of Robstown - (TX)
    'San Augustine Light & Water Department': 16605,  # City of San Augustine - (TX)
    'San Marcos Electric Utility': 28978,  # City of San Marcos - (TX)
    'San Saba City of': 28981,  # City of San Saba - (TX)
    'Sanger Electric System': 16647,  # City of Sanger - (TX)
    'Schulenburg Utilities Department': 16765,  # City of Schulenburg - (TX)
    'Seguin Electric System': 16900,  # City of Seguin - (TX)
    'Seymour City Government': 16961,  # City of Seymour - (TX)
    'Shiner City of': 17101,  # City of Shiner - (TX)
    'Smithville Utilities Department': 17453,  # City of Smithville - (TX)
    'Timpson Light & Water Department': 18933,  # City of Timpson - (TX)
    'Tulia Municipal Power & Light': 19264,  # City of Tulia
    'Waelder Electric Department': 19952,  # City of Waelder - (TX)
    'Weatherford Municipal Utility System': 20230,  # Weatherford Mun Utility System
    'Weimar Electric Utilities': 20331,  # City of Weimar - (TX)
    'Whitesboro Electric Utility': 20588,  # City of Whitesboro - (TX)
    'Yoakum Municipal Utilities': 21108,  # City of Yoakum - (TX)
    'AEP Texas Inc.': 3278,  # AEP Texas Central Company
    'CenterPoint Energy Houston Electric, LLC': 8901,  # CenterPoint Energy
    'El Paso Electric Company': 5701,  # El Paso Electric Co
    'Entergy Texas, Inc.': 55937,  # Entergy Texas Inc.
    'Oncor Electric Delivery Company LLC': 44372,  # Oncor Electric Delivery Company LLC
    'Southwestern Electric Power Company': 17698,  # Southwestern Electric Power Co
    'Southwestern Public Service Company': 17718,  # Southwestern Public Service Co
    'Texas-New Mexico Power Company': 40051,  # Texas-New Mexico Power Co
}
# The map has one AEP Texas polygon for two EIA companies. 20404 (AEP Texas North) takes the part in the counties EIA
# lists for it; the rest is 3278 (AEP Texas Central).
PUCT_TX_SHARED = {20404: 3278}


# Short-form (EIA-861S) residential customers. See short_form_allocation.
NETTED_SHARE_RANGE = (0.5, 1.0)   # a recovered residential share outside this range is treated as unreliable


def short_form_allocation(sales: pd.DataFrame, short_form: pd.DataFrame):
    """Estimate each short-form utility's residential customers, sales and rate, by state x balancing authority (BA).

    sales: sheet 'States' of Sales_Ult_Cust (header=2). short_form: Short_Form workbook (total customers only).
    EIA's 'Adjustment' rows (Utility Number 99999, Parts A and C) are read as short-form residential customers MINUS the
    Behind-the-Meter (third-party solar) residential customers of the same state-BA, so those are added back. This is
    inferred from the numbers; EIA does not document the arithmetic.
      direct    positive row, no Behind-the-Meter customers: the row is the short-form residential count.
      plus BTM  positive row with Behind-the-Meter customers: row + that count.
      netted    negative row: row + that count.
      fallback  a 'plus BTM' or 'netted' share outside NETTED_SHARE_RANGE: the median share of the others is used.
      unplaced  positive row in a state x BA with no short-form utility at all (15 rows, 59.8K customers, in 2025): there
                is nobody to give the customers to, so they get no residential customers and are removed from the
                state total (user decision, 2026-12-09).
    `added` in the groups table is what this adds to EIA's rows as published in state sums (negative rows removed;
    unplaced rows are therefore subtracted).
    A positive row whose BA utilities report no customer total is split equally among them.
    Revenue and MWh come from the same Part A adjustment rows, except in flagged groups (see FLAG RULE below).
    FLAG RULE (user decision, 2026-12-09): a group is flagged when its row's residential MWh exceeds the total MWh that
    its short-form utilities report (all sectors), which is impossible. That never happens in 2021-2024 (and in 2020 only
    where the utilities report no sales at all, so nothing is flagged there); in 2025 it affects 11 groups. A flagged
    group keeps the row's own rate (rev / mwh), which looks plausible because the inflated revenue and MWh scale together,
    and its kWh per customer is replaced by that of the state's unflagged groups, or the national figure if the state has
    none (CT, MD, NJ in 2025). User decision, 2026-12-09. Its rev and mwh are recomputed to match; the published values
    stay in rev_row and mwh_row.
    Returns (utilities, groups).
    """
    s = sales[sales['State'].notna()].copy()
    s['BA'] = s['BA Code'].fillna('none')
    for new, old in [('res', 'Count'), ('rev', 'Thousand Dollars'), ('mwh', 'Megawatthours')]:
        s[new] = pd.to_numeric(s[old], errors='coerce').fillna(0)
    keys = ['State', 'BA']
    adj = s[(s['Utility Number'] == 99999) & s['Part'].isin(['A', 'C'])]
    assert not (adj.assign(pos=adj['res'] > 0, neg=adj['res'] < 0).groupby(keys)[['pos', 'neg']].any().all(axis=1)).any()
    g = adj.groupby(keys)[['res']].sum().join(adj[adj['Part'] == 'A'].groupby(keys)[['rev', 'mwh']].sum())
    btm = s[(s['Ownership'] == 'Behind the Meter') & s['Part'].isin(['A', 'C'])].groupby(keys)['res'].sum()

    u = short_form[short_form['State'].notna()].copy()
    u['BA'] = u['BA Code'].fillna('none')
    u['tot_cust'] = pd.to_numeric(u['Total Customers'], errors='coerce').fillna(0)
    u['tot_mwh'] = pd.to_numeric(u['Total Sales (MWh)'], errors='coerce').fillna(0)
    sf = u.groupby(keys).agg(sf_total=('tot_cust', 'sum'), sf_n=('tot_cust', 'size'), sf_mwh=('tot_mwh', 'sum'))
    g = g.join(sf, how='outer').fillna({'res': 0, 'rev': 0, 'mwh': 0, 'sf_total': 0, 'sf_n': 0, 'sf_mwh': 0})
    g['btm'] = btm.reindex(g.index).fillna(0)

    has = (g['res'] != 0) & (g['sf_total'] > 0)
    direct = has & (g['res'] > 0) & (g['btm'] == 0)
    adjusted = has & ~direct
    share = (g['res'] + g['btm']) / g['sf_total']
    good = adjusted & share.between(*NETTED_SHARE_RANGE)
    typical = share[direct | good].median()
    netted = adjusted
    equal = (g['res'] > 0) & (g['sf_total'] == 0) & (g['sf_n'] > 0)
    unplaced = (g['res'] > 0) & (g['sf_n'] == 0)

    g['method'] = 'none'
    g.loc[direct, 'method'] = 'direct'
    g.loc[good & (g['res'] > 0), 'method'] = 'plus BTM'
    g.loc[good & (g['res'] < 0), 'method'] = 'netted'
    g.loc[netted & ~good, 'method'] = 'fallback'
    g.loc[equal, 'method'] = 'equal split'
    g.loc[unplaced, 'method'] = 'unplaced'
    g['residential'] = 0.0
    g.loc[direct | equal, 'residential'] = g['res']
    g.loc[good, 'residential'] = g['res'] + g['btm']
    g.loc[netted & ~good, 'residential'] = typical * g['sf_total']
    g['added'] = g['residential'] - g['res'].clip(lower=0)
    g['share_used'] = g['residential'] / g['sf_total'].where(g['sf_total'] > 0)
    priced = (g['residential'] > 0) & (g['mwh'] > 0) & (g['rev'] > 0)
    g['rate'] = (g['rev'] / g['mwh']).where(priced)                       # $/kWh
    g['kwh_per_cust'] = (g['mwh'] * 1000 / g['residential']).where(priced)

    # FLAG RULE: residential MWh above everything the group's short-form utilities sold
    g['rev_row'], g['mwh_row'] = g['rev'], g['mwh']
    g['flagged'] = priced & (g['sf_mwh'] > 0) & (g['mwh'] > g['sf_mwh'])
    ok = priced & ~g['flagged']
    st = g[ok].groupby(level='State')[['rev', 'mwh', 'residential']].sum()
    nat = g.loc[ok, ['rev', 'mwh', 'residential']].sum()
    state_kwh = (st['mwh'] * 1000 / st['residential']).reindex(g.index.get_level_values('State')).to_numpy()
    g['replaced_by'] = np.where(g['flagged'], np.where(np.isnan(state_kwh), 'national kWh', 'state kWh'), '')
    new_rate = (g['rev_row'] / g['mwh_row'].where(g['mwh_row'] > 0)).to_numpy()
    new_kwh = np.where(np.isnan(state_kwh), nat['mwh'] * 1000 / nat['residential'], state_kwh)
    g.loc[g['flagged'], 'rate'] = new_rate[g['flagged'].to_numpy()]
    g.loc[g['flagged'], 'kwh_per_cust'] = new_kwh[g['flagged'].to_numpy()]
    g.loc[g['flagged'], 'mwh'] = (g['residential'] * g['kwh_per_cust'] / 1000)[g['flagged']]
    g.loc[g['flagged'], 'rev'] = (g['mwh'] * g['rate'])[g['flagged']]

    u = u.join(g[['method', 'share_used', 'residential', 'sf_total', 'sf_n', 'rate', 'kwh_per_cust', 'flagged']], on=keys)
    u['res_cust'] = (u['tot_cust'] * u['share_used']).where(u['method'] != 'equal split', u['residential'] / u['sf_n']).fillna(0)
    assert abs(u['res_cust'].sum() - g['residential'].sum()) < 1e-6
    return u, g


def _ipf_plain(seed, row_target, col_target, tol, max_iter):
    X = seed.astype(float).copy()
    err, it = np.inf, 0
    for it in range(1, max_iter + 1):
        rs = X.sum(axis=1)
        X *= np.divide(row_target, rs, out=np.zeros_like(rs), where=rs > 0)[:, None]
        cs = X.sum(axis=0)
        X *= np.divide(col_target, cs, out=np.zeros_like(cs), where=cs > 0)[None, :]
        err = np.max(np.divide(np.abs(X.sum(axis=1) - row_target), row_target, out=np.zeros(len(rs)), where=row_target > 0))
        if err < tol:
            break
    return X, it, err


def ipf(seed, row_target, col_target, tol=1e-6, max_iter=5000, cap=None):
    """Iterative proportional fitting, as in notebook 03. Returns (table, rounds, max relative row error).
    Column totals are exact on return (unless a column's cells are all capped).

    `cap` (same shape as `seed`, np.inf where uncapped) sets an upper limit on cells: a cell that exceeds its cap is frozen
    at the cap, the margins are reduced by the frozen cells, and the rest is refitted, repeating until no cell exceeds its
    cap. What the caps leave unplaced stays in the row error (misplaced customers). Without a cap this is plain IPF."""
    if cap is None or not np.isfinite(cap).any():
        return _ipf_plain(seed, row_target, col_target, tol, max_iter)
    seed = seed.astype(float)
    fixed, free = np.zeros_like(seed), seed > 0
    for _ in range(100):
        rt = np.clip(row_target - fixed.sum(axis=1), 0, None)
        ct = np.clip(col_target - fixed.sum(axis=0), 0, None)
        X, it, _ = _ipf_plain(np.where(free, seed, 0), rt, ct, tol, max_iter)
        X = np.where(free, X, 0)
        over = free & (X > cap + 1e-9)
        if not over.any():
            break
        fixed, free = np.where(over, cap, fixed), free & ~over
    else:
        raise AssertionError('capped IPF did not settle')
    T = X + fixed
    err = np.max(np.divide(np.abs(T.sum(axis=1) - row_target), row_target, out=np.zeros(len(row_target)), where=row_target > 0))
    return T, it, err


def utility_prices(pairs: pd.DataFrame, sales: pd.DataFrame, short_form: pd.DataFrame) -> pd.DataFrame:
    """Provisional residential rate ($/kWh) and kWh per customer for each utility-state in `pairs`, as in notebook 03.

    Bundled (Part A) utilities use their own revenue and sales; the others use their state x balancing-authority
    adjustment row, else the state average of those rows. `flagged` marks utilities whose group's row failed the
    FLAG RULE of short_form_allocation (their kWh per customer is the state's other short-form groups', not their own row's).
    """
    s = sales[sales['State'].notna()].copy()
    for new, old in [('rev', 'Thousand Dollars'), ('mwh', 'Megawatthours'), ('n', 'Count')]:
        s[new] = pd.to_numeric(s[old], errors='coerce')
    bu = s[(s['Part'] == 'A') & (s['Utility Number'] != 99999) & (s['Ownership'] != 'Behind the Meter')]
    bu = bu.groupby(['Utility Number', 'State'])[['rev', 'mwh', 'n']].sum()
    ok = (bu['mwh'] > 0) & (bu['n'] > 0)
    own = pd.DataFrame({'rate': (bu['rev'] / bu['mwh']).where(ok), 'kwh_per_cust': (bu['mwh'] * 1000 / bu['n']).where(ok)})
    sf, groups = short_form_allocation(sales, short_form)
    by_state = groups[groups['rate'].notna()].groupby(level='State')[['rev', 'mwh', 'residential']].sum()
    pr = pairs.drop_duplicates(['Utility Number', 'State'])[['Utility Number', 'State', 'res_cust']].merge(
        own.reset_index(), on=['Utility Number', 'State'], how='left')
    sfp = sf.drop_duplicates(['Utility Number', 'State']).set_index(['Utility Number', 'State'])[['rate', 'kwh_per_cust']]
    sfp = sfp.reindex(pd.MultiIndex.from_frame(pr[['Utility Number', 'State']]))
    flagged = sf.drop_duplicates(['Utility Number', 'State']).set_index(['Utility Number', 'State'])['flagged']      # FLAG RULE
    pr['flagged'] = flagged.reindex(pd.MultiIndex.from_frame(pr[['Utility Number', 'State']])).fillna(False).astype(bool).to_numpy()
    for col, fallback in [('rate', by_state['rev'] / by_state['mwh']),
                          ('kwh_per_cust', by_state['mwh'] * 1000 / by_state['residential'])]:
        pr[col] = pr[col].fillna(pd.Series(sfp[col].to_numpy(), index=pr.index)).fillna(pr['State'].map(fallback))
    return pr


# California community choice aggregators (CCAs) serving in 2020 -> the utility that delivers their power.
# Source: CPUC "Community Choice Aggregation Formation Status Report", October 7, 2021:
# https://www.cpuc.ca.gov/-/media/cpuc-website/divisions/energy-division/documents/retail-choice/2021-status-report-on-community-choice-aggregation-formation.pdf
# Central Coast Community Energy's SCE-area service began January 2021, so it is PG&E only for 2020.
_PGE, _SCE, _SDGE = 14328, 17609, 16609
CCA_UTILITY_2020 = {
    56692: _PGE, 59126: _PGE, 60181: _PGE, 60402: _PGE, 60759: _PGE, 60868: _PGE, 61431: _PGE, 61432: _PGE,
    61475: _PGE, 61462: _PGE, 61570: _PGE, 61858: _PGE,
    59625: _SCE, 60758: _SCE, 61433: _SCE, 61471: _SCE, 61083: _SCE, 61526: _SCE, 64195: _SCE, 63725: _SCE,
    63724: _SCE, 63716: _SCE,
    61503: _SDGE,
}
# 2021 adds three CCAs (same CPUC report): Clean Energy Alliance (formerly Solana Beach; expansion May 2021) and San Diego
# Community Power (11 customers in EIA 2021; main launch February 2022) under SDG&E, Santa Barbara Clean Energy (launch
# October 1, 2021) under SCE. Central Coast Community Energy (61432) serves PG&E and SCE territory, but this mapping holds
# one utility per CCA, so it stays with PG&E: its SCE area was 34 of 4,507 GWh in 2021 (about 0.8%). The CPUC report plans
# 543 GWh more in SCE territory from January 2022, so 2022 needs a split or a flag.
CCA_UTILITY_2021 = {**CCA_UTILITY_2020, 64425: _SDGE, 64289: _SDGE, 64555: _SCE}
# One mapping per data year, so a year without its own entry fails instead of borrowing another year's.
CCA_UTILITY = {2020: CCA_UTILITY_2020, 2021: CCA_UTILITY_2021}


def split_state_prices(sales: pd.DataFrame, cca_utility: dict) -> pd.DataFrame:
    """Rates for delivery utilities in the split delivery/energy states, indexed by (State, Utility Number).

    A delivery utility's customers are its bundled (Part A) plus delivery-only (Part C) customers, the IPF column.
    Its blended rate is (A revenue + C revenue + energy revenue of its delivery customers) / (A MWh + C MWh).
    Energy-only (Part B, including adjustment rows) equals Part C in customers and MWh by state x balancing authority
    (asserted), so energy revenue is attributed at the Part B average price of that state x BA.
    California: each utility's price comes from the CCAs it delivers for (`cca_utility`), then all are scaled by one
    factor so the attributed revenue equals total Part B revenue.
    """
    s = sales[sales['State'].isin(SPLIT_STATES) & (sales['Ownership'] != 'Behind the Meter')].copy()
    s['BA'] = s['BA Code'].fillna('none')
    for new, old in [('n', 'Count'), ('mwh', 'Megawatthours'), ('rev', 'Thousand Dollars')]:
        s[new] = pd.to_numeric(s[old], errors='coerce').fillna(0)
    cols = ['n', 'mwh', 'rev']
    keys = ['State', 'BA']
    b = s[s['Part'] == 'B'].groupby(keys)[cols].sum()
    c = s[s['Part'] == 'C'].groupby(keys)[cols].sum()
    gap = (b[['n', 'mwh']] - c[['n', 'mwh']].reindex(b.index)).abs()
    assert len(b) == len(c) and (gap <= 1).all().all(), f'Energy-only and delivery-only totals differ:\n{gap}'

    cr = s[s['Part'] == 'C'].join((b['rev'] / b['mwh']).rename('price'), on=keys)
    cr['energy_rev'] = cr['mwh'] * cr['price']
    assert (cr['Utility Number'] != 99999).all()

    ca_b = s[(s['Part'] == 'B') & (s['State'] == 'CA')]
    listed = set(ca_b.loc[ca_b['Ownership'] == 'Community Choice Aggregator', 'Utility Number'].astype(int))
    assert listed <= set(cca_utility), f'CCAs with no delivery utility assigned: {listed - set(cca_utility)}'
    m = ca_b.assign(utility=ca_b['Utility Number'].map(cca_utility)).dropna(subset=['utility'])
    m = m.groupby('utility')[['mwh', 'rev']].sum()
    ca = cr['State'] == 'CA'
    price = cr.loc[ca, 'Utility Number'].map(m['rev'] / m['mwh'])
    assert price.notna().all()
    raw = cr.loc[ca, 'mwh'] * price
    cr.loc[ca, 'energy_rev'] = raw * ca_b['rev'].sum() / raw.sum()
    assert np.isclose(cr['energy_rev'].sum(), b['rev'].sum())

    idx = ['State', 'Utility Number']
    a = s[(s['Part'] == 'A') & (s['Utility Number'] != 99999)].groupby(idx)[cols].sum()
    d = cr.groupby(idx)[cols + ['energy_rev']].sum()
    out = d.add_suffix('_C').rename(columns={'energy_rev_C': 'energy_rev'}).join(a.add_suffix('_A')).fillna(0)
    out = _blend(out[out['mwh_C'] > 0].copy())
    out.index = out.index.set_levels(out.index.levels[1].astype(int), level=1)
    return out


def _blend(out: pd.DataFrame) -> pd.DataFrame:
    """Add the blended, bundled-only and delivery-only rates to a table of delivery utilities."""
    mwh = out['mwh_A'] + out['mwh_C']
    out['rate'] = (out['rev_A'] + out['rev_C'] + out['energy_rev']) / mwh                    # $/kWh
    out['kwh_per_cust'] = mwh * 1000 / (out['n_A'] + out['n_C'])
    out['rate_bundled'] = (out['rev_A'] / out['mwh_A']).where(out['mwh_A'] > 0)
    out['rate_split'] = (out['rev_C'] + out['energy_rev']) / out['mwh_C']
    out['split_share'] = out['n_C'] / (out['n_A'] + out['n_C'])
    return out


def texas_prices(sales: pd.DataFrame, delivery: pd.DataFrame) -> pd.DataFrame:
    """Rates for the Texas wires companies, indexed and laid out like split_state_prices.

    Competitive-area customers buy from retailers, who report on Part D (delivery revenue included, no territory).
    The wires companies report delivery customers, MWh and revenue in Delivery_Companies (header=2), as Part C.
    The two differ slightly in MWh, so delivery MWh and revenue are first scaled to Part D's MWh (delivery price per
    kWh unchanged). Then one energy price, (Part D revenue - delivery revenue) / Part D MWh, applies everywhere, and
    each wires company adds its own delivery price. Competitive-area MWh and revenue then equal Part D's.
    A wires company that also has bundled customers (Nueces Co-op) is blended, as in the split states.
    """
    cols = {'Count': 'n', 'Megawatthours': 'mwh', 'Thousand Dollars': 'rev'}
    def numbers(df):
        return df.assign(**{new: pd.to_numeric(df[old], errors='coerce').fillna(0) for old, new in cols.items()})

    s = numbers(sales[(sales['State'] == 'TX') & (sales['Ownership'] != 'Behind the Meter')])
    assert set(s['Part']) <= {'A', 'D'}, 'Texas now has energy-only or delivery-only sales rows'
    w = numbers(delivery[delivery['State'].notna()])
    assert (w['State'] == 'TX').all() and (w['Part'] == 'C').all()
    w = w.groupby('Utility Number')[list(cols.values())].sum()
    d = s[s['Part'] == 'D'][['mwh', 'rev']].sum()

    scale = d['mwh'] / w['mwh'].sum()
    out = pd.DataFrame({'n_C': w['n'], 'mwh_C': w['mwh'] * scale, 'rev_C': w['rev'] * scale})
    out['energy_rev'] = out['mwh_C'] * (d['rev'] - out['rev_C'].sum()) / d['mwh']
    a = s[(s['Part'] == 'A') & s['Utility Number'].isin(w.index)].groupby('Utility Number')[list(cols.values())].sum()
    out = out.join(a.add_suffix('_A')).fillna(0)
    assert np.isclose(out['mwh_C'].sum(), d['mwh']) and np.isclose((out['rev_C'] + out['energy_rev']).sum(), d['rev'])
    out = _blend(out)
    out.index = pd.MultiIndex.from_arrays([['TX'] * len(out), out.index.astype(int)], names=['State', 'Utility Number'])
    return out


_SUFFIX = re.compile(r' (county|parish|borough|census area|city and borough|municipality)$')

# EIA-861 territory names that predate 2020 Census geography.
# Each maps to the 2020 county name(s), in normalized form. Split areas map to every successor.
LEGACY_COUNTY_NAMES = {
    ('AK', 'valdezcordova'): ['chugach', 'copperriver'],
    ('AK', 'skagwayhoonahangoon'): ['skagway', 'hoonahangoon'],
    ('AK', 'wrangellpetersburg'): ['wrangell', 'petersburg'],
    ('AK', 'princeofwalesketchikan'): ['princeofwaleshyder'],
    ('AK', 'princeofwalesouterketchikan'): ['princeofwaleshyder'],
    ('AK', 'wadehampton'): ['kusilvak'],
    ('SD', 'shannon'): ['oglalalakota'],
    ('VA', 'bedfordcity'): ['bedford'],
}


def county_key(name: str) -> str:
    """Normalize a county name for matching: ASCII, lowercase, letters only, saint->st, suffix removed.

    Virginia independent cities keep their 'city' suffix (e.g. 'fairfaxcity' vs 'fairfax').
    """
    s = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'[^a-z]+', ' ', s).strip()
    s = re.sub(r'\bsainte\b', 'ste', s)
    s = re.sub(r'\bsaint\b', 'st', s)
    s = _SUFFIX.sub('', s)   # whole-word suffix only, so 'Hillsborough' keeps its 'borough'
    return s.replace(' ', '')


def census_county_keys(counties: pd.DataFrame) -> pd.DataFrame:
    """counties needs columns fips, abbr, NAME ('X County, State'). Adds `key`; asserts keys are unique per state."""
    out = counties.copy()
    out['key'] = out['NAME'].str.rsplit(',', n=1).str[0].map(county_key)
    dup = out[out.duplicated(['abbr', 'key'], keep=False)]
    assert dup.empty, f'Ambiguous county keys:\n{dup}'
    return out


def match_eia_counties(territory: pd.DataFrame, counties: pd.DataFrame) -> pd.DataFrame:
    """Attach 2020 county FIPS to EIA-861 Service_Territory rows (columns State, County).

    Returns the territory rows (exploded for split legacy areas) with a `fips` column; unmatched rows have NaN fips.
    """
    keys = census_county_keys(counties)[['abbr', 'key', 'fips']]
    t = territory.copy()
    t['key'] = t['County'].map(county_key)
    t['key'] = [LEGACY_COUNTY_NAMES.get((st, k), [k]) for st, k in zip(t['State'], t['key'])]
    t = t.explode('key')
    return t.merge(keys, left_on=['State', 'key'], right_on=['abbr', 'key'], how='left').drop(columns='abbr')
