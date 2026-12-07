"""Read-only, RNG-free counts. Ignored targets are NOT silently treated as Noise."""
import numpy as np
import torch


@torch.no_grad()
def pseudo_counts(branch1, branch2, consensus, truth=None):
    p1, p2 = branch1['probability'], branch2['probability']
    assert p1.shape == p2.shape and p1.ndim == 2 and p1.shape[1] == 3
    assert torch.isfinite(p1).all() and torch.isfinite(p2).all()
    a, b = p1.argmax(1), p2.argmax(1)
    label = consensus['pseudo_label'].reshape(-1)
    high1, high2 = branch1['valid_mask'], branch2['valid_mask']
    accepted = consensus['valid_mask']
    disagree = a != b
    both = high1 & high2
    conflict = both & disagree
    counts = lambda value, mask: torch.bincount(value[mask].long(), minlength=3).cpu().tolist()
    all_points = torch.ones_like(accepted, dtype=torch.bool)
    result = {
        'points': len(label), 'batches': 1,
        'predicted_class_counts': counts(consensus['probability'].argmax(1), all_points),
        'accepted_class_counts': counts(label, accepted),
        'branch1_accepted_class_counts': counts(a, high1),
        'branch2_accepted_class_counts': counts(b, high2),
        'agreement_points': int((~disagree).sum().item()),
        'both_high_points': int(both.sum().item()),
        'both_high_conflict_points': int(conflict.sum().item()),
        # One accepted branch can conflict with the other low-confidence argmax.
        'cross_disagreement_opportunities': int(((high1 & disagree).sum() + (high2 & disagree).sum()).item()),
        'cross_accepted_opportunities': int((high1.sum() + high2.sum()).item()),
        'both_high_conflict_matrix': torch.bincount((a[conflict] * 3 + b[conflict]).long(), minlength=9).reshape(3, 3).cpu().tolist(),
    }
    if truth is not None:
        truth = truth.reshape(-1).long()
        assert truth.shape == label.shape and torch.all((truth >= 0) & (truth < 3))
        result['truth_class_counts'] = counts(truth, all_points)
        result['accepted_confusion'] = torch.bincount((truth[accepted] * 3 + label[accepted]).long(), minlength=9).reshape(3, 3).cpu().tolist()
    return result


def sum_counts(records):
    assert records
    assert all(set(record) == set(records[0]) for record in records)
    return {key: np.asarray([r[key] for r in records], dtype=np.int64).sum(axis=0).tolist() for key in records[0]}


def summarize(counts):
    out = dict(counts)
    divide = lambda a, b: float(a / b) if b else None
    accepted = sum(counts['accepted_class_counts'])
    out.update(acceptance_ratio=divide(accepted, counts['points']),
               agreement_ratio=divide(counts['agreement_points'], counts['points']),
               both_high_conflict_ratio=divide(counts['both_high_conflict_points'], counts['both_high_points']),
               cross_disagreement_ratio=divide(counts['cross_disagreement_opportunities'], counts['cross_accepted_opportunities']))
    if 'accepted_confusion' in counts:
        cm = np.asarray(counts['accepted_confusion'])
        assert cm.shape == (3, 3) and int(cm.sum()) == accepted
        out['accepted_precision'] = [divide(cm[i, i], cm[:, i].sum()) for i in range(3)]
        # Distinguish "has a pseudo label" from "has a correct pseudo label".
        out['truth_coverage'] = [divide(cm[i].sum(), counts['truth_class_counts'][i]) for i in range(3)]
        out['correct_truth_coverage'] = [divide(cm[i, i], counts['truth_class_counts'][i]) for i in range(3)]
    return out


def self_check():
    p1 = torch.tensor([[.99, .005, .005], [.005, .99, .005], [.01, .01, .98], [.8, .1, .1]])
    p2 = torch.tensor([[.99, .005, .005], [.005, .005, .99], [.01, .01, .98], [.8, .1, .1]])
    def branch(p):
        high = p.max(1).values >= .95
        return {'probability': p, 'valid_mask': high, 'pseudo_label': torch.where(high, p.argmax(1), -1)}
    p = (p1 + p2) * .5
    high = (p1.argmax(1) == p2.argmax(1)) & (p.max(1).values >= .95)
    consensus = {'probability': p, 'valid_mask': high, 'pseudo_label': torch.where(high, p.argmax(1), -1)}
    rng_before = torch.get_rng_state().clone()
    record = pseudo_counts(branch(p1), branch(p2), consensus, torch.tensor([0, 1, 1, 2]))
    assert torch.equal(rng_before, torch.get_rng_state())
    out = summarize(sum_counts([record, record]))
    assert out['accepted_class_counts'] == [2, 0, 2] and out['both_high_conflict_points'] == 2
    assert out['accepted_precision'] == [1., None, 0.] and out['truth_coverage'] == [1., .5, 0.]
    assert out['correct_truth_coverage'] == [1., 0., 0.]
    assert sum_counts([record]) == record
    print('PASS_PSEUDO_COUNT_CHECK: three classes, conflict, empty class, truth coverage, aggregation, RNG unchanged')


if __name__ == '__main__':
    self_check()
