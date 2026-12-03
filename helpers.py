"""Shared lookups and name matching used across the numbered notebooks."""
import re
import unicodedata

import pandas as pd

FIPS_TO_ABBR = {
    '01': 'AL', '02': 'AK', '04': 'AZ', '05': 'AR', '06': 'CA', '08': 'CO', '09': 'CT', '10': 'DE', '11': 'DC',
    '12': 'FL', '13': 'GA', '15': 'HI', '16': 'ID', '17': 'IL', '18': 'IN', '19': 'IA', '20': 'KS', '21': 'KY',
    '22': 'LA', '23': 'ME', '24': 'MD', '25': 'MA', '26': 'MI', '27': 'MN', '28': 'MS', '29': 'MO', '30': 'MT',
    '31': 'NE', '32': 'NV', '33': 'NH', '34': 'NJ', '35': 'NM', '36': 'NY', '37': 'NC', '38': 'ND', '39': 'OH',
    '40': 'OK', '41': 'OR', '42': 'PA', '44': 'RI', '45': 'SC', '46': 'SD', '47': 'TN', '48': 'TX', '49': 'UT',
    '50': 'VT', '51': 'VA', '53': 'WA', '54': 'WV', '55': 'WI', '56': 'WY',
}  # 50 states + DC

DEFERRED_STATES = {'TX', 'PA', 'OH', 'IL', 'MD'}
SPLIT_STATES = {'CA', 'NY', 'MA', 'NJ', 'CT', 'NH', 'ME', 'RI', 'DC', 'DE'}

# Manual corrections to EIA-861 Service_Territory: (year, state, utility number, county FIPS, evidence).
# Add a pair only with evidence from outside the IPF that the utility serves the county.
TERRITORY_ADDITIONS = [
    (2020, 'OK', 8183, '40065', 'Harmon Electric also serves Jackson County but EIA 2020 omits it; '
                               'user checked the HIFLD territory map, 2026-12-03: '
                               'https://www.arcgis.com/apps/mapviewer/index.html?layers=597555ce8e4a4892a030784a7c657fdd'),
    (2020, 'OK', 8183, '40055', 'Harmon Electric also serves Greer County but EIA 2020 omits it; '
                               'user checked the HIFLD territory map, 2026-12-03: '
                               'https://www.arcgis.com/apps/mapviewer/index.html?layers=597555ce8e4a4892a030784a7c657fdd'),
    (2020, 'AZ', 803, '04012', 'Arizona Public Service serves much of La Paz County but EIA 2020 omits it; '
                               'user checked the HIFLD territory map, 2026-12-03: '
                               'https://www.arcgis.com/apps/mapviewer/index.html?layers=597555ce8e4a4892a030784a7c657fdd'),
    (2020, 'AK', 19454, '02016', 'City of Unalaska is in Aleutians West; user checked Wikipedia, 2026-12-03: '
                                 'https://en.wikipedia.org/wiki/Unalaska,_Alaska'),
    (2020, 'GA', 7140, '13051', 'Georgia Power serves Chatham County (Savannah) but EIA 2020 omits it; '
                                'user checked by web search and the HIFLD territory map, 2026-12-03: '
                                'https://www.arcgis.com/apps/mapviewer/index.html?layers=597555ce8e4a4892a030784a7c657fdd'),
]


# Pairs EIA lists that are wrong, same fields. A move to another county is an addition plus a removal.
TERRITORY_REMOVALS = [
    (2020, 'AK', 19454, '02013', 'City of Unalaska is in Aleutians West, not Aleutians East (see addition above)'),
]


def correct_territory_pairs(pairs: pd.DataFrame, year: int) -> pd.DataFrame:
    """Apply TERRITORY_ADDITIONS, then TERRITORY_REMOVALS. Added pairs copy the utility-state's other columns."""
    new = []
    for y, state, utility, fips, _ in TERRITORY_ADDITIONS:
        if y != year:
            continue
        own = pairs[(pairs['State'] == state) & (pairs['Utility Number'] == utility)]
        assert len(own), f'Utility {utility} has no pairs in {state}'
        if fips not in set(own['fips']):
            new.append(own.iloc[[0]].assign(fips=fips))
    out = pd.concat([pairs, *new], ignore_index=True)
    for y, state, utility, fips, _ in TERRITORY_REMOVALS:
        if y != year:
            continue
        own = (out['State'] == state) & (out['Utility Number'] == utility)
        drop = own & (out['fips'] == fips)
        assert (own & ~drop).any(), f'Removing {fips} would leave utility {utility} with no county in {state}'
        out = out[~drop]
    return out.reset_index(drop=True)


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
    `added` in the groups table is what this adds to EIA's rows as published in state sums (negative rows removed).
    A positive row whose BA utilities report no customer total is split equally among them.
    Revenue and MWh come from the same Part A adjustment rows.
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
    sf = u.groupby(keys).agg(sf_total=('tot_cust', 'sum'), sf_n=('tot_cust', 'size'))
    g = g.join(sf, how='outer').fillna({'res': 0, 'rev': 0, 'mwh': 0, 'sf_total': 0, 'sf_n': 0})
    g['btm'] = btm.reindex(g.index).fillna(0)

    has = (g['res'] != 0) & (g['sf_total'] > 0)
    direct = has & (g['res'] > 0) & (g['btm'] == 0)
    adjusted = has & ~direct
    share = (g['res'] + g['btm']) / g['sf_total']
    good = adjusted & share.between(*NETTED_SHARE_RANGE)
    typical = share[direct | good].median()
    netted = adjusted
    equal = (g['res'] > 0) & (g['sf_total'] == 0)
    assert (g.loc[equal, 'sf_n'] > 0).all(), 'Positive adjustment row with no short-form utility to receive it'

    g['method'] = 'none'
    g.loc[direct, 'method'] = 'direct'
    g.loc[good & (g['res'] > 0), 'method'] = 'plus BTM'
    g.loc[good & (g['res'] < 0), 'method'] = 'netted'
    g.loc[netted & ~good, 'method'] = 'fallback'
    g.loc[equal, 'method'] = 'equal split'
    g['residential'] = 0.0
    g.loc[direct | equal, 'residential'] = g['res']
    g.loc[good, 'residential'] = g['res'] + g['btm']
    g.loc[netted & ~good, 'residential'] = typical * g['sf_total']
    g['added'] = g['residential'] - g['res'].clip(lower=0)
    g['share_used'] = g['residential'] / g['sf_total'].where(g['sf_total'] > 0)
    priced = (g['residential'] > 0) & (g['mwh'] > 0) & (g['rev'] > 0)
    g['rate'] = (g['rev'] / g['mwh']).where(priced)                       # $/kWh
    g['kwh_per_cust'] = (g['mwh'] * 1000 / g['residential']).where(priced)

    u = u.join(g[['method', 'share_used', 'residential', 'sf_total', 'sf_n', 'rate', 'kwh_per_cust']], on=keys)
    u['res_cust'] = (u['tot_cust'] * u['share_used']).where(u['method'] != 'equal split', u['residential'] / u['sf_n']).fillna(0)
    assert abs(u['res_cust'].sum() - g['residential'].sum()) < 1e-6
    return u, g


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
