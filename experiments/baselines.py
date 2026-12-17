"""Three simple, documented conventional baselines for har-actions-direct-v3:
1. Deterministic rule baseline (domain knowledge + development observations only)
2. Discrete Naive Bayes (adapted from Cook & Schmitter-Edgecombe 2009, Section 2.2)
3. First-order Markov Model (adapted from Cook & Schmitter-Edgecombe 2009, Section 2.2)
"""
import math
from knowledge import SENSORS
from protocol import ACTION_TO_CLASS, CLASS_IDS, require_public

CLASS_TO_ACTION = {cls: act for act, cls in ACTION_TO_CLASS.items()}
PREP_ITEMS = {'I01', 'I02', 'I03', 'I04', 'I05', 'I07'}
CULINARY_ITEMS = PREP_ITEMS | {'I06'}
KNOWN_SENSORS = {f'M{i:02}' for i in range(1, 27)} | {f'I{i:02}' for i in range(1, 9)} | {'D01', 'AD1-A', 'AD1-B', 'AD1-C', 'asterisk'}


def _decision(action, evidence):
    return {'action': action, 'arguments': {}, 'evidence': evidence[:2]}


def _nb_tokens(events):
    tokens = []
    for e in events:
        s, v = e['sensor'], e['value']
        if s not in KNOWN_SENSORS or SENSORS.get(s, {}).get('documented_identity') is False:
            tokens.append('<UNK>')
        elif s.startswith('AD'):
            tokens.append(f'{s}:reading')
        else:
            tokens.append(f'{s}:{v}')
    return tokens


def _nb_vocabulary():
    vocab = {'<UNK>'}
    for i in range(1, 27):
        vocab.add(f'M{i:02}:ON')
        vocab.add(f'M{i:02}:OFF')
    for i in range(1, 9):
        vocab.add(f'I{i:02}:PRESENT')
        vocab.add(f'I{i:02}:ABSENT')
    vocab.update({'D01:OPEN', 'D01:CLOSE', 'asterisk:START', 'asterisk:END', 'AD1-A:reading', 'AD1-B:reading', 'AD1-C:reading'})
    return sorted(vocab)


def _markov_states(events):
    """Map raw events to finite observable states with run-length compression on M* and AD1-*."""
    seq = []
    for e in events:
        s, v = e['sensor'], e['value']
        if s not in KNOWN_SENSORS or SENSORS.get(s, {}).get('documented_identity') is False:
            state = '<UNK>'
        elif s.startswith('AD'):
            state = s
        elif s.startswith('M'):
            if v != 'ON':
                continue
            state = f'{s}:ON'
        else:
            state = f'{s}:{v}'
        if s.startswith(('M', 'AD')) and seq and seq[-1] == state:
            continue
        seq.append(state)
    if not seq:
        for e in events:
            s = e['sensor']
            state = s if s in KNOWN_SENSORS else '<UNK>'
            if not seq or seq[-1] != state:
                seq.append(state)
    return seq


def _markov_alphabet():
    states = {'<UNK>', 'AD1-A', 'AD1-B', 'AD1-C', 'D01:OPEN', 'D01:CLOSE', 'asterisk:START', 'asterisk:END'}
    states.update(f'M{i:02}:ON' for i in range(1, 27))
    for i in range(1, 9):
        states.add(f'I{i:02}:PRESENT')
        states.add(f'I{i:02}:ABSENT')
    return sorted(states)


class DeterministicBaseline:
    """Explicit rule cascade from knowledge.py and 20 development episodes."""

    def fit(self, train_episodes):
        return self

    def predict(self, episode):
        require_public(episode)
        events = episode['events']
        sensors = {e['sensor'] for e in events}
        span_s = round(events[-1]['t'] - events[0]['t'], 2)
        item_values = {}
        for e in events:
            if e['sensor'].startswith('I'):
                item_values.setdefault(e['sensor'], set()).add(e['value'])
        absent_items = {s for s, vals in item_values.items() if 'ABSENT' in vals}
        culinary_observed = set(item_values) & CULINARY_ITEMS

        if 'asterisk' in sensors or ('I08' in sensors and not sensors & {'AD1-A', 'AD1-B', 'AD1-C'}):
            return _decision('RegisterPhoneCall', ['Rule 1: phone or phone book sensor observed.'])
        if ('AD1-A' in sensors and len(absent_items & PREP_ITEMS) >= 2) or ('I07' in absent_items):
            return _decision('RegisterCooking', ['Rule 2: stove burner with cooking items ABSENT or pot ABSENT.'])
        if 'I06' in absent_items or (
            'I03' in absent_items and not (absent_items & {'I07', 'I01', 'I04', 'I05'})
        ):
            return _decision('RegisterEatingAndMedication', ['Rule 3: medication container or single dining item ABSENT.'])
        if (culinary_observed and not (absent_items & CULINARY_ITEMS)) or (
            'AD1-A' not in sensors and 'I06' not in absent_items and span_s > 60.0
        ):
            return _decision('RegisterCleaning', [f'Rule 4: return-only items or span {span_s}s without stove.'])
        return _decision('RegisterHandWashing', [f'Rule 5: water or motion without cooking/phone items (span {span_s}s).'])


class DiscreteNaiveBayesBaseline:
    """Discrete frequency Naive Bayes adapted from Cook & Schmitter-Edgecombe (2009), Sec. 2.2."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.vocab = _nb_vocabulary()
        self.log_priors = {}
        self.log_likelihoods = {}

    def fit(self, train_episodes):
        total = len(train_episodes)
        class_counts = {c: 0 for c in CLASS_IDS}
        token_counts = {c: {w: 0 for w in self.vocab} for c in CLASS_IDS}
        class_totals = {c: 0 for c in CLASS_IDS}
        for ep in train_episodes:
            c = ep['activity']
            class_counts[c] += 1
            for tok in _nb_tokens(ep['events']):
                if tok not in token_counts[c]:
                    tok = '<UNK>'
                token_counts[c][tok] += 1
                class_totals[c] += 1
        v_size = len(self.vocab)
        for c in CLASS_IDS:
            self.log_priors[c] = math.log(class_counts[c] / total)
            denom = class_totals[c] + self.alpha * v_size
            self.log_likelihoods[c] = {
                w: math.log((token_counts[c][w] + self.alpha) / denom) for w in self.vocab
            }
        return self

    def predict(self, episode):
        require_public(episode)
        tokens = _nb_tokens(episode['events'])
        scores = {}
        for c in CLASS_IDS:
            ll = self.log_priors[c]
            lik = self.log_likelihoods[c]
            for tok in tokens:
                ll += lik.get(tok, lik['<UNK>'])
            scores[c] = ll
        best = max(sorted(CLASS_IDS), key=lambda c: scores[c])
        action = CLASS_TO_ACTION[CLASS_IDS[best]]
        return _decision(action, [f'Discrete Naive Bayes selected {CLASS_IDS[best]} over {len(tokens)} tokens.'])


class MarkovModelBaseline:
    """First-order Markov Model per activity adapted from Cook & Schmitter-Edgecombe (2009), Sec. 2.2."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.states = _markov_alphabet()
        self.log_priors = {}
        self.log_init = {}
        self.log_trans = {}

    def fit(self, train_episodes):
        total = len(train_episodes)
        k = len(self.states)
        class_counts = {c: 0 for c in CLASS_IDS}
        init_counts = {c: {s: 0 for s in self.states} for c in CLASS_IDS}
        trans_counts = {c: {s: {s2: 0 for s2 in self.states} for s in self.states} for c in CLASS_IDS}
        for ep in train_episodes:
            c = ep['activity']
            class_counts[c] += 1
            seq = _markov_states(ep['events'])
            s0 = seq[0] if seq[0] in init_counts[c] else '<UNK>'
            init_counts[c][s0] += 1
            for a, b in zip(seq, seq[1:]):
                sa = a if a in trans_counts[c] else '<UNK>'
                sb = b if b in trans_counts[c][sa] else '<UNK>'
                trans_counts[c][sa][sb] += 1
        for c in CLASS_IDS:
            self.log_priors[c] = math.log(class_counts[c] / total)
            init_denom = class_counts[c] + self.alpha * k
            self.log_init[c] = {s: math.log((init_counts[c][s] + self.alpha) / init_denom) for s in self.states}
            self.log_trans[c] = {}
            for s in self.states:
                row_sum = sum(trans_counts[c][s].values()) + self.alpha * k
                self.log_trans[c][s] = {
                    s2: math.log((trans_counts[c][s][s2] + self.alpha) / row_sum) for s2 in self.states
                }
        return self

    def predict(self, episode):
        require_public(episode)
        seq = _markov_states(episode['events'])
        scores = {}
        for c in CLASS_IDS:
            ll = self.log_priors[c]
            s0 = seq[0] if seq[0] in self.log_init[c] else '<UNK>'
            ll += self.log_init[c][s0]
            trans = self.log_trans[c]
            for a, b in zip(seq, seq[1:]):
                sa = a if a in trans else '<UNK>'
                sb = b if b in trans[sa] else '<UNK>'
                ll += trans[sa][sb]
            scores[c] = ll
        best = max(sorted(CLASS_IDS), key=lambda c: scores[c])
        action = CLASS_TO_ACTION[CLASS_IDS[best]]
        return _decision(action, [f'Markov Model selected {CLASS_IDS[best]} over {len(seq)} states.'])


BASELINES = {
    'deterministic': DeterministicBaseline,
    'naive_bayes': DiscreteNaiveBayesBaseline,
    'markov': MarkovModelBaseline,
}
