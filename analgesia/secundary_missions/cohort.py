"""Data layer for the Rega secondary interhospital-transfer cohort (n = 426).

Loads the curated analysis sheet and exposes the derived variables that several
notebooks share, so each notebook only holds its own analysis.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import re

import pandas as pd

DATA_PATH = Path('/mnt/hdd1/datasets/REGA/Rega_secondary_cohort_n426 v3.xlsx')
ANALYSIS_SHEET = 'Analysedatensatz'

# 10 mg morphine i.v. ~ 100 mcg fentanyl i.v.
MORPHINE_MG_TO_FENTANYL_MCG = 10

# Neurological indications, whether the mechanism is medical (stroke, bleed) or traumatic.
NEURO_CLUSTERS = ('central nervous system', 'traumatic brain injury')
TRAUMATIC_NEURO_CLUSTER = 'traumatic brain injury'

# Handover minus first physician contact; a few protocols carry a timestamp typo
# (< 5 min for a helicopter transfer is not a real mission, and the longest
# credible secondary transfer in this cohort is under 4 h).
MIN_PLAUSIBLE_MISSION_MIN = 5
MAX_PLAUSIBLE_MISSION_MIN = 240


class CaseType(str, Enum):
    """Indication group used to compare analgesic practice."""

    TRAUMA = 'trauma'
    MEDICAL = 'medical'
    NEURO = 'neuro'


class NeuroDefinition(str, Enum):
    """Where traumatic brain injury is counted."""

    INCLUDE_TBI = 'include_tbi'  # primary: any neurological indication
    MEDICAL_ONLY = 'medical_only'  # sensitivity: TBI stays with trauma


class DoseSource(str, Enum):
    """Which part of the drug exposure a dose column refers to."""

    TOTAL = 'total'  # cumulative, includes what the referring hospital gave
    BY_HEMS = 'by_hems'  # only what the transport team administered


_DOSE_COLUMNS = {
    DoseSource.TOTAL: {
        'fentanyl': 'fentanyl_dose_total_mcg',
        'morphine': 'morphine_dose_total_mg',
        'ketamine': 'ketamine_dose_total_mg',
    },
    DoseSource.BY_HEMS: {
        'fentanyl': 'fentanyl_dose_by_hems_mcg',
        'morphine': 'morphine_dose_by_hems_mg',
        'ketamine': 'ketamine_dose_by_hems_mg',
    },
}


def opioid_equivalent_column(source: DoseSource) -> str:
    return f'opioid_equiv_mcg_{source.value}'


def ketamine_column(source: DoseSource) -> str:
    return f'ketamine_mg_{source.value}'


def _add_opioid_equivalents(df: pd.DataFrame) -> pd.DataFrame:
    """Express opioids on one scale (mcg fentanyl equivalents) for each dose source."""

    for source, columns in _DOSE_COLUMNS.items():
        df[opioid_equivalent_column(source)] = (
            df[columns['fentanyl']] + df[columns['morphine']] * MORPHINE_MG_TO_FENTANYL_MCG
        )
        df[ketamine_column(source)] = df[columns['ketamine']]

    return df


def _assign_case_type(row: pd.Series, definition: NeuroDefinition) -> str:
    """Map one mission to trauma / medical / neuro.

    `cluster` carries the diagnostic indication and `medical` the trauma-vs-illness
    flag; neuro is carved out of both because it is the group of clinical interest.
    """

    is_neuro = row['cluster'] in NEURO_CLUSTERS
    if definition is NeuroDefinition.MEDICAL_ONLY and row['cluster'] == TRAUMATIC_NEURO_CLUSTER:
        is_neuro = False

    if is_neuro:
        return CaseType.NEURO.value

    if row['medical'] == 1:
        return CaseType.MEDICAL.value

    return CaseType.TRAUMA.value


def add_case_type(
    df: pd.DataFrame,
    definition: NeuroDefinition = NeuroDefinition.INCLUDE_TBI,
    column: str = 'case_type',
) -> pd.DataFrame:
    df[column] = df.apply(_assign_case_type, axis=1, definition=definition)
    return df


def load_cohort(
    path: Path = DATA_PATH,
    neuro_definition: NeuroDefinition = NeuroDefinition.INCLUDE_TBI,
) -> pd.DataFrame:
    """Return the analysis sheet with opioid equivalents and case type attached."""

    df = pd.read_excel(path, sheet_name=ANALYSIS_SHEET)
    df = _add_opioid_equivalents(df)
    df = add_case_type(df, definition=neuro_definition)

    return df


def case_type_dummies(df: pd.DataFrame, reference: CaseType = CaseType.MEDICAL) -> list[str]:
    """Add indicator columns for every case type except the reference; return their names."""

    names = []
    for case_type in CaseType:
        if case_type is reference:
            continue

        name = f'case_{case_type.value}'
        df[name] = (df['case_type'] == case_type.value).astype(int)
        names.append(name)

    return names


# --- Master-table access for the table1-table4 notebooks ---------------------

RAW_SHEET = 'Rohdaten'

# The original master table shipped some headers with trailing whitespace and the
# table1-table4 notebooks reference them that way; the curated export trimmed them.
_LEGACY_COLUMN_ALIASES = {
    'SNZ Ereignis Nr.': 'SNZ Ereignis Nr. ',
    'Alter': 'Alter ',
}

# Physician sex, birth year, licence date and specialty come from the Rega
# physician list joined to the MedReg extraction. Point this at that workbook to
# restore the physician covariates; without it they are dropped from every model.
DATA_DIR = DATA_PATH.parent
PHYSICIAN_LIST_PATH = DATA_DIR / 'rega_physician_list_09102025.xlsx'
MEDREG_EXTRACTION_PATH = DATA_DIR / 'joined_final_complete_extractions_20251008_221735.xlsx'

PHYSICIAN_NAME_COLUMN = 'Mitglieder mit Einsatzfunktion'

# The duty list names physicians as "Firstname Lastname (Flugarzt/Flugärztin)";
# MedReg is keyed on the bare name.
PHYSICIAN_ROLE_SUFFIX = ' (Flugarzt/Flugärztin)'

# Retired physicians are listed as "Firstname Lastname *INAKTIV* (...)".
PHYSICIAN_INACTIVE_MARKER = ' *INAKTIV*'
PHYSICIAN_SEX_COLUMN = 'Sex m/w'
MEDREG_COLUMNS = ['full_name', 'licence_date', 'year_of_birth', 'specialist_qualifications']


class PhysicianMetadata(str, Enum):
    """Whether physician sex, age and specialty are joined onto the missions."""

    ATTACH = 'attach'
    OMIT = 'omit'


def load_physician_metadata(
    list_path: Path = PHYSICIAN_LIST_PATH,
    medreg_path: Path = MEDREG_EXTRACTION_PATH,
) -> pd.DataFrame:
    """One row per physician: sex from the Rega duty list, the rest from MedReg."""

    roster = pd.read_excel(list_path).drop_duplicates(subset=[PHYSICIAN_NAME_COLUMN])
    roster['full_name'] = (
        roster[PHYSICIAN_NAME_COLUMN]
        .str.replace(PHYSICIAN_ROLE_SUFFIX, '', regex=False)
        .str.replace(PHYSICIAN_INACTIVE_MARKER, '', regex=False)
    )
    # The mission protocol never carries the inactive marker, so join on the
    # cleaned name rather than on the roster's display string.
    roster[PHYSICIAN_NAME_COLUMN] = roster['full_name'] + PHYSICIAN_ROLE_SUFFIX
    roster = roster.rename(columns={PHYSICIAN_SEX_COLUMN: 'physician_sex'})

    medreg = pd.read_excel(medreg_path)[MEDREG_COLUMNS]

    return roster.merge(medreg, how='left', on='full_name').drop(columns='full_name')


def load_master_dataframe(
    path: Path = DATA_PATH,
    physician_metadata: PhysicianMetadata = PhysicianMetadata.ATTACH,
) -> pd.DataFrame:
    """Return the raw mission table for the descriptive and regression notebooks."""

    df = pd.read_excel(path, sheet_name=RAW_SHEET)
    df = df.rename(columns=_LEGACY_COLUMN_ALIASES)

    if physician_metadata is PhysicianMetadata.OMIT:
        return df

    df = df.merge(load_physician_metadata(), how='left', on=PHYSICIAN_NAME_COLUMN)

    unmatched = df['physician_sex'].isna().sum()
    if unmatched:
        print(f'{unmatched} missions have a physician absent from the duty list.')

    return df


MISSION_ID_RAW = 'SNZ Ereignis Nr. '
MISSION_ID_ANALYSIS = 'snz_id'



# --- Mission protocol fields --------------------------------------------------

DETAILED_MEDICATION_COLUMN = 'Alle Medikamente detailliert'
REFERRING_INSTITUTION_COLUMN = 'Institution'
UNKNOWN_INSTITUTION = 'UNKNOWN_INSTITUTION'

# Each entry reads "drug, route, dose, timestamp, [n. ]vorbestehend"; the flag says
# whether the dose predates HEMS takeover.
ANALGESIC_PREFIXES = ('Morphin', 'Fentanyl', 'Ketamin', 'Esketamin')
PREEXISTING_TOKEN = 'vorbestehend'
NOT_PREEXISTING_PREFIX = 'n.'

MISSION_START_COLUMN = 'Erstbefund'
MISSION_END_COLUMN = 'Übergabezeit'
TIMESTAMP_FORMAT = '%d.%m.%Y %H:%M:%S'
MINUTES_PER_DAY = 24 * 60


def _merge_analysis_columns(df: pd.DataFrame, columns: list[str], path: Path) -> pd.DataFrame:
    analysis = pd.read_excel(path, sheet_name=ANALYSIS_SHEET)[[MISSION_ID_ANALYSIS, *columns]]
    return df.merge(analysis, how='left', left_on=MISSION_ID_RAW, right_on=MISSION_ID_ANALYSIS)


def add_mission_duration(df: pd.DataFrame, column: str = 'mission_duration') -> pd.DataFrame:
    """Minutes from first physician contact to handover.

    A handover past midnight is stamped with the event date, which yields a
    negative duration; add a day in those cases. Anything still outside the
    plausible range is a timestamp error and becomes missing rather than a
    0-minute or 24-hour mission.
    """

    start = pd.to_datetime(df[MISSION_START_COLUMN], format=TIMESTAMP_FORMAT, errors='coerce')
    end = pd.to_datetime(df[MISSION_END_COLUMN], format=TIMESTAMP_FORMAT, errors='coerce')

    minutes = (end - start).dt.total_seconds() / 60
    minutes = minutes.where(minutes >= 0, minutes + MINUTES_PER_DAY)

    plausible = minutes.between(MIN_PLAUSIBLE_MISSION_MIN, MAX_PLAUSIBLE_MISSION_MIN)
    df[column] = minutes.where(plausible)

    return df


def _count_administrations(entries: str | float) -> tuple[int, int]:
    """Return (administrations by HEMS, administrations before takeover)."""

    if pd.isna(entries):
        return 0, 0

    by_hems = preexisting = 0
    for entry in str(entries).split(';'):
        fields = [field.strip() for field in entry.split(',')]
        if not fields or not fields[0].startswith(ANALGESIC_PREFIXES):
            continue

        flags = [field for field in fields if PREEXISTING_TOKEN in field]
        if not flags:
            continue

        if flags[0].startswith(NOT_PREEXISTING_PREFIX):
            by_hems += 1
        else:
            preexisting += 1

    return by_hems, preexisting


MCG_PER_MG = 1000
INFUSION_RATE_MARKER = '/h'
_DOSE_PATTERN = re.compile(r'^([0-9]+(?:[.,][0-9]+)?)\s*(mcg|mg)$', re.IGNORECASE)

# Canonical units: fentanyl in mcg, morphine and ketamine in mg.
_DRUG_UNITS = {'Fentanyl': 'mcg', 'Morphin': 'mg', 'Ketamin': 'mg', 'Esketamin': 'mg'}
_DRUG_TO_FIELD = {'Fentanyl': 'fentanyl', 'Morphin': 'morphine',
                  'Ketamin': 'ketamine', 'Esketamin': 'ketamine'}


def _drug_of(entry_name: str) -> str | None:
    # Esketamin must be tested before Ketamin; longest prefix wins.
    for drug in sorted(_DRUG_UNITS, key=len, reverse=True):
        if entry_name.startswith(drug):
            return drug

    return None


def _dose_in_canonical_units(token: str, drug: str) -> float | None:
    """Parse "0.3mg" / "100mcg" into the drug's canonical unit.

    The protocol records fentanyl in either mcg or mg; reading "0.3mg" as 0.3 mcg
    understates the dose by a factor of 1000.
    """

    match = _DOSE_PATTERN.match(token.strip())
    if match is None:
        return None

    value = float(match.group(1).replace(',', '.'))
    unit = match.group(2).lower()
    wanted = _DRUG_UNITS[drug]

    if unit == wanted:
        return value

    return value * MCG_PER_MG if wanted == 'mcg' else value / MCG_PER_MG


def _parse_detailed_doses(entries: str | float) -> dict:
    """Doses per drug and source, from the per-administration protocol field."""

    doses = {(field, source): 0.0
             for field in set(_DRUG_TO_FIELD.values()) for source in ('by_hems', 'preexisting')}
    if pd.isna(entries):
        return doses

    for entry in str(entries).split(';'):
        fields = [field.strip() for field in entry.split(',')]
        if not fields:
            continue

        drug = _drug_of(fields[0])
        if drug is None:
            continue

        # Infusion rates are not a cumulative dose without a run time.
        if any(INFUSION_RATE_MARKER in field for field in fields):
            continue

        flags = [field for field in fields if PREEXISTING_TOKEN in field]
        if not flags:
            continue

        amount = next(
            (parsed for field in fields
             if (parsed := _dose_in_canonical_units(field, drug)) is not None), None
        )
        if amount is None:
            continue

        source = 'by_hems' if flags[0].startswith(NOT_PREEXISTING_PREFIX) else 'preexisting'
        doses[(_DRUG_TO_FIELD[drug], source)] += amount

    return doses


def add_parsed_doses(df: pd.DataFrame) -> pd.DataFrame:
    """Re-derive analgesic doses from the protocol text, in canonical units.

    Preferred over the curated dose columns, which read one mg-denominated
    fentanyl entry as 0.
    """

    parsed = df[DETAILED_MEDICATION_COLUMN].apply(_parse_detailed_doses)
    for field in ('fentanyl', 'morphine', 'ketamine'):
        for source in ('by_hems', 'preexisting'):
            df[f'{field}_{source}_parsed'] = [row[(field, source)] for row in parsed]

    return df


def add_hems_analgesia(df: pd.DataFrame, path: Path = DATA_PATH) -> pd.DataFrame:
    """Attach the analgesia administered during the transport itself.

    Doses come from the per-administration protocol text so that the window and
    the units are both correct; the curated `*_by_hems` columns agree except for
    one mg-denominated fentanyl entry they read as zero.
    """

    df = add_parsed_doses(df)

    df['any_opiate_dose'] = (
        df['fentanyl_by_hems_parsed'] + df['morphine_by_hems_parsed'] * MORPHINE_MG_TO_FENTANYL_MCG
    )
    df['any_ketamine_dose'] = df['ketamine_by_hems_parsed']
    df['any_opiate_given'] = df['any_opiate_dose'] > 0
    df['any_ketamine_given'] = df['any_ketamine_dose'] > 0
    df['opiate_ketamine_combination'] = (df['any_opiate_given'] & df['any_ketamine_given']).astype(int)
    df['no_analgesic_by_hems'] = (~df['any_opiate_given'] & ~df['any_ketamine_given']).astype(int)

    return df


def add_analgesic_administrations(df: pd.DataFrame) -> pd.DataFrame:
    """Count analgesic administrations, split by who gave them.

    `n_analgesic_administrations` is the re-dosing measure: how many separate
    analgesic doses the transport team gave.
    """

    counts = df[DETAILED_MEDICATION_COLUMN].apply(_count_administrations)
    df['n_analgesic_administrations'] = [count[0] for count in counts]
    df['no_analgesic_by_referring_hospital'] = [int(count[1] == 0) for count in counts]

    return df


def add_preexisting_venous_access(df: pd.DataFrame, path: Path = DATA_PATH) -> pd.DataFrame:
    """Flag a venous access already in situ when the transport team took over.

    Every mission has a documented access, so absence of access is not observable;
    what the protocol records is whether the line was already there.
    """

    return _merge_analysis_columns(df, ['venous_access_preexisting'], path)


def add_case_type_features(df: pd.DataFrame, path: Path = DATA_PATH) -> tuple[pd.DataFrame, list[str]]:
    """Attach the trauma / medical / neuro grouping and its indicator columns."""

    df = _merge_analysis_columns(df, ['cluster', 'medical'], path)
    df = add_case_type(df)

    return df, case_type_dummies(df)


def add_physician_group(df: pd.DataFrame) -> pd.DataFrame:
    """Physician identity as a grouping factor, under the analysis-sheet name."""

    df['physician'] = (
        df[PHYSICIAN_NAME_COLUMN].fillna('UNKNOWN_PHYSICIAN').astype(str).str.strip()
    )

    return df


def add_referring_institution(df: pd.DataFrame) -> pd.DataFrame:
    """Referring hospital as a grouping factor; unnamed hospitals form one level."""

    df['referring_institution'] = (
        df[REFERRING_INSTITUTION_COLUMN].fillna(UNKNOWN_INSTITUTION).astype(str).str.strip()
    )

    return df


def add_secondary_features(df: pd.DataFrame, path: Path = DATA_PATH) -> tuple[pd.DataFrame, list[str]]:
    """Apply every shared derivation used by the regression notebooks."""

    df = add_hems_analgesia(df, path)
    df = add_analgesic_administrations(df)
    df = add_mission_duration(df)
    df = add_preexisting_venous_access(df, path)
    df = add_physician_group(df)
    df = add_referring_institution(df)
    df, case_dummies = add_case_type_features(df, path)

    # Nobody gave an analgesic at any point: the original "untreated" definition.
    df['no_analgesic_any_source'] = (
        df['no_analgesic_by_hems'] & df['no_analgesic_by_referring_hospital']
    ).astype(int)

    return df, case_dummies


# The analysis sheet does not carry the free-text protocol fields, so notebooks
# working from it merge the few columns they need out of the raw sheet.
RAW_MISSION_ID = MISSION_ID_RAW.strip()


def add_mission_protocol_features(df: pd.DataFrame, path: Path = DATA_PATH) -> pd.DataFrame:
    """Attach re-dosing, referring-hospital analgesia and referring institution.

    For notebooks built on the analysis sheet; `add_secondary_features` covers the
    same ground for those built on the raw master table.
    """

    columns = [RAW_MISSION_ID, DETAILED_MEDICATION_COLUMN, REFERRING_INSTITUTION_COLUMN]
    raw = pd.read_excel(path, sheet_name=RAW_SHEET)[columns]
    raw = raw.rename(columns={RAW_MISSION_ID: MISSION_ID_ANALYSIS})

    df = df.merge(raw, how='left', on=MISSION_ID_ANALYSIS)
    df = add_analgesic_administrations(df)
    df = add_referring_institution(df)

    # Override the curated equivalents with the unit-correct parse.
    df = add_parsed_doses(df)
    df[opioid_equivalent_column(DoseSource.BY_HEMS)] = (
        df['fentanyl_by_hems_parsed'] + df['morphine_by_hems_parsed'] * MORPHINE_MG_TO_FENTANYL_MCG
    )
    df[opioid_equivalent_column(DoseSource.TOTAL)] = (
        df[opioid_equivalent_column(DoseSource.BY_HEMS)]
        + df['fentanyl_preexisting_parsed']
        + df['morphine_preexisting_parsed'] * MORPHINE_MG_TO_FENTANYL_MCG
    )
    df[ketamine_column(DoseSource.BY_HEMS)] = df['ketamine_by_hems_parsed']
    df[ketamine_column(DoseSource.TOTAL)] = (
        df['ketamine_by_hems_parsed'] + df['ketamine_preexisting_parsed']
    )

    return df
