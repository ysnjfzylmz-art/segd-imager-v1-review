"""Joint, channel-by-channel QC of the wired geophone measurements."""
from collections import Counter

from segd_imager.qc.sensor_qc import SCHEMA, classify


_CONTRACT = SCHEMA['joint_measurements']
COMBINATION_ALGORITHM_VERSION = _CONTRACT['algorithm_version']
COMBINATIONS = {name: tuple(keys) for name, keys in _CONTRACT['combinations'].items()}
COMBINATION_LABELS = {
    'tilt_resistance': 'Tilt & Resistance',
    'tilt_leakage': 'Tilt & Leakage',
    'leakage_resistance': 'Leakage & Resistance',
    'tilt_leakage_resistance': 'Tilt & Leakage & Resistance',
}


def new_combo_counts(rules):
    """Activate a combination only when each measurement has a limit."""
    return {name: Counter() for name, keys in COMBINATIONS.items()
            if all(key in rules and any(bound is not None for bound in rules[key]) for key in keys)}


def common_failure_status(members):
    """Classify coincidence of threshold violations in one receiver observation."""
    if 'pass' in members and 'fail' in members:
        return 'partial'
    if 'unknown' in members:
        return 'unknown'
    return members[0]


def count_combinations(counts, values, rules):
    """Count one eligible channel using the existing inclusive limit decisions."""
    if not counts:
        return
    outcomes = {key: classify(values, {key: rules[key]})
                for key in ('tilt_pct', 'resistance_ohm', 'leakage_mohm') if key in rules}
    count_combination_outcomes(counts, outcomes)


def count_combination_outcomes(counts, outcomes):
    """Accumulate combination outcomes and return confirmed common failures for this trace."""
    common_failures = []
    for name, counter in counts.items():
        members = tuple(outcomes[key] for key in COMBINATIONS[name])
        outcome = 'fail' if 'fail' in members else 'unknown' if 'unknown' in members else 'pass'
        counter[outcome] += 1
        if common_failure_status(members) == 'fail':
            counter['common_fail'] += 1
            common_failures.append(name)
    return tuple(common_failures)


def combo_summary(counts, eligible):
    """Publish the channel denominator and distinguish inactive combinations."""
    return {name: dict(configured=name in counts, eligible=eligible,
                       **{status: counts.get(name, {}).get(status, 0)
                          for status in ('pass', 'fail', 'unknown', 'common_fail')})
            for name in COMBINATIONS}
