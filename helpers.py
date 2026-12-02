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
