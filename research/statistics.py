"""Paired, question-level uncertainty estimates for end-to-end answer yield."""
import random


def _outcome(row):
    if row['status'] == 'error':
        return 0
    if row['status'] not in {'answered', 'abstained'} or row.get('correct') not in (0, 1):
        raise ValueError('Invalid scored response')
    return int(row['status'] == 'answered' and row['correct'] == 1)


def _index(rows):
    result = {}
    for row in rows:
        ident = row['question_id']
        if ident in result:
            raise ValueError('Duplicate question in paired comparison')
        result[ident] = _outcome(row)
    return result


def paired_yield_difference(candidate, baseline, resamples=2000, seed=42):
    """Bootstrap paired questions, counting errors and abstentions as no correct answer.

    The percentile interval is descriptive, not proof of generalization or a
    multiple-comparison-adjusted significance test.
    """
    a, b = _index(candidate), _index(baseline)
    if not a or a.keys() != b.keys():
        raise ValueError('Paired systems require the same nonempty question set')
    if resamples < 100:
        raise ValueError('Use at least 100 bootstrap resamples')
    differences = [a[q] - b[q] for q in sorted(a)]
    n = len(differences)
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(resamples))
    def percentile(p):
        index = p * (resamples - 1)
        low = int(index)
        high = min(low + 1, resamples - 1)
        return estimates[low] + (index - low) * (estimates[high] - estimates[low])
    return {'n_questions': n, 'difference': sum(differences) / n,
            'ci95': [percentile(0.025), percentile(0.975)],
            'candidate_only_correct': differences.count(1),
            'baseline_only_correct': differences.count(-1),
            'resamples': resamples, 'seed': seed}
