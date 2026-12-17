import json
import pytest
from baselines import BASELINES, _markov_states, _nb_tokens
from protocol import ACTION_TO_CLASS, parse


def _sample_public():
    return {
        'events': [
            {'t': 0.0, 'sensor': 'M17', 'value': 'ON'},
            {'t': 1.0, 'sensor': 'M17', 'value': 'OFF'},
            {'t': 2.0, 'sensor': 'M17', 'value': 'ON'},
            {'t': 3.0, 'sensor': 'AD1-B', 'value': '0.10'},
            {'t': 4.0, 'sensor': 'AD1-B', 'value': '0.25'},
            {'t': 5.0, 'sensor': 'I06', 'value': 'ABSENT'},
        ]
    }


@pytest.mark.parametrize('name', list(BASELINES))
def test_baselines_reject_private_metadata(name):
    train = [
        {'activity': a, 'events': _sample_public()['events']}
        for a in range(1, 6)
    ]
    model = BASELINES[name]().fit(train)
    bad = dict(_sample_public(), activity=4)
    with pytest.raises(ValueError, match='private metadata'):
        model.predict(bad)


@pytest.mark.parametrize('name', list(BASELINES))
def test_baselines_produce_strict_contract(name):
    train = [
        {'activity': 1, 'events': [{'t': 0.0, 'sensor': 'asterisk', 'value': 'START'}, {'t': 2.0, 'sensor': 'asterisk', 'value': 'END'}]},
        {'activity': 2, 'events': [{'t': 0.0, 'sensor': 'AD1-B', 'value': '0.2'}, {'t': 10.0, 'sensor': 'M17', 'value': 'ON'}]},
        {'activity': 3, 'events': [{'t': 0.0, 'sensor': 'AD1-A', 'value': '3.0'}, {'t': 1.0, 'sensor': 'I07', 'value': 'ABSENT'}]},
        {'activity': 4, 'events': [{'t': 0.0, 'sensor': 'I06', 'value': 'ABSENT'}, {'t': 5.0, 'sensor': 'M13', 'value': 'ON'}]},
        {'activity': 5, 'events': [{'t': 0.0, 'sensor': 'I01', 'value': 'PRESENT'}, {'t': 80.0, 'sensor': 'AD1-B', 'value': '0.3'}]},
    ]
    model = BASELINES[name]().fit(train)
    dec = parse(json.dumps(model.predict(_sample_public())))
    assert dec['action'] in ACTION_TO_CLASS


def test_nb_and_markov_handle_undocumented_sensor_without_thresholds():
    events = [
        {'t': 0.0, 'sensor': 'M17', 'value': 'ON'},
        {'t': 1.0, 'sensor': 'M17', 'value': 'ON'},
        {'t': 2.0, 'sensor': 'AD1-B', 'value': '0.21'},
        {'t': 3.0, 'sensor': 'AD1-B', 'value': '0.34'},
        {'t': 4.0, 'sensor': 'I09', 'value': 'PRESENT'},
    ]
    assert _nb_tokens(events) == ['M17:ON', 'M17:ON', 'AD1-B:reading', 'AD1-B:reading', '<UNK>']
    assert _markov_states(events) == ['M17:ON', 'AD1-B', '<UNK>']
