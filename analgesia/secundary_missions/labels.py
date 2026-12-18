"""Presentation layer: one display name per model variable.

Shared by every table and figure so the same variable never appears under two
names across the manuscript.
"""

VARIABLE_LABELS = {
    # Patient
    'age': 'Patient age (years)',
    'male_patient': 'Male patient',
    'NACA': 'NACA score',
    'vas_scene': 'NRS at takeover',
    'case_trauma': 'Trauma (vs medical)',
    'case_neuro': 'Neuro (vs medical)',

    # Physician
    'male_physician': 'Male physician',
    'physician_age': 'Physician age (years)',
    'physician_anesthesiologist': 'Physician anesthesiologist',
    'physician_intensivist': 'Physician intensivist',
    'physician_internist': 'Physician internist',

    # Mission
    'mission_duration': 'Mission duration (minutes)',
    'night_mission': 'Night mission',
    'winter_season': 'Winter season',

    # Treatment
    'any_opiate_dose': 'Opioid dose by HEMS (mcg fentanyl equivalents)',
    'any_ketamine_dose': 'Ketamine dose by HEMS (mg)',
    'n_analgesic_administrations': 'Analgesic administrations (n)',
    'opiate_ketamine_combination': 'Opioid + ketamine combination',
    'no_analgesic_by_hems': 'No analgesic by HEMS',
    'no_analgesic_by_referring_hospital': 'No analgesic by referring hospital',
    'venous_access_preexisting': 'Venous access in situ at takeover',
}


def label(variable: str) -> str:
    return VARIABLE_LABELS.get(variable, variable)
