"""Streaming domain attributes, used only by specialized processing/Tasks."""
import math
from knowledge import ANALOG_MAPPING, ITEMS


def _sensor_label(sensor):
    if sensor in ITEMS:
        return f'{sensor} ({ITEMS[sensor]})'
    if sensor in ANALOG_MAPPING:
        return f'{sensor} ({ANALOG_MAPPING[sensor]})'
    if sensor == 'D01':
        return 'D01 (kitchen cabinet door)'
    if sensor == 'asterisk':
        return 'asterisk (phone use)'
    if sensor.startswith('M'):
        return f'{sensor} (PIR motion)'
    return f'{sensor} (undocumented item)'


class ADLState:
    def __init__(self):
        self.sensors = {}
        self.count = 0
        self.first = None
        self.last = None
        self.gaps = []
        self.motion_runs = []
        self.key_events = []
        self.analog_points = {}
        self.groups = {'phone': [], 'items': [], 'cabinet': [], 'analog': [], 'motion': []}

    def observe(self, event):
        t = event['t']
        s = event['sensor']
        v = event['value']
        if self.last is not None:
            self.gaps.append(t - self.last)
        if self.first is None:
            self.first = t
        self.last = t
        self.count += 1
        r = self.sensors.setdefault(
            s,
            {
                'count': 0,
                'first_t': t,
                'last_t': t,
                'last_observed': v,
                'counts': {},
                'transitions': [],
                'numeric': [],
                'numeric_first': None,
            },
        )
        changed = r['count'] == 0 or r['last_observed'] != v
        r['count'] += 1
        r['last_t'] = t
        r['last_observed'] = v
        t_short = round(t, 2)
        if s.startswith('AD'):
            try:
                n = float(v)
                if not math.isfinite(n):
                    raise ValueError('Nonfinite analog value')
                r['numeric'].append(n)
                if r['numeric_first'] is None:
                    r['numeric_first'] = {'t': t, 'value': n}
                ap = self.analog_points.setdefault(
                    s,
                    {'first': (t_short, n), 'peak': (t_short, n), 'last': (t_short, n), 'count': 0},
                )
                ap['count'] += 1
                ap['last'] = (t_short, n)
                if n > ap['peak'][1]:
                    ap['peak'] = (t_short, n)
                if s not in self.groups['analog']:
                    self.groups['analog'].append(s)
            except ValueError:
                raise ValueError('Invalid analog reading')
        else:
            r['counts'][v] = r['counts'].get(v, 0) + 1
            if s.startswith('M'):
                if s not in self.groups['motion']:
                    self.groups['motion'].append(s)
                if v == 'ON':
                    if self.motion_runs and self.motion_runs[-1]['sensor'] == s:
                        self.motion_runs[-1]['on_count'] += 1
                        self.motion_runs[-1]['t'][1] = t_short
                    else:
                        self.motion_runs.append({'sensor': s, 'on_count': 1, 't': [t_short, t_short]})
            else:
                gkey = 'phone' if s == 'asterisk' else ('cabinet' if s == 'D01' else 'items')
                if s not in self.groups[gkey]:
                    self.groups[gkey].append(s)
                if changed:
                    r['transitions'].append({'t': t, 'value': v})
                    self.key_events.append({'t': t_short, 'sensor': _sensor_label(s), 'value': v})

    def _build_key_timeline(self):
        timeline = [x.copy() for x in self.key_events]
        for s, ap in self.analog_points.items():
            label = _sensor_label(s)
            timeline.append({'t': ap['first'][0], 'sensor': label, 'checkpoint': 'first', 'value': ap['first'][1]})
            if ap['peak'] != ap['first'] and ap['peak'] != ap['last']:
                timeline.append({'t': ap['peak'][0], 'sensor': label, 'checkpoint': 'peak', 'value': ap['peak'][1]})
            if ap['count'] > 1:
                timeline.append(
                    {'t': ap['last'][0], 'sensor': label, 'checkpoint': 'last', 'value': ap['last'][1], 'readings': ap['count']}
                )
        timeline.sort(key=lambda x: x['t'])
        return timeline

    def _between_messages(self):
        if not self.gaps:
            return {'min': None, 'max': None, 'mean': None}
        return {
            'min': round(min(self.gaps), 4),
            'max': round(max(self.gaps), 4),
            'mean': round(sum(self.gaps) / len(self.gaps), 4),
        }

    def decision_attributes(self):
        """Compact, semantically enriched derived attributes for OpenEDA PlanningLayer."""
        non_motion = {}
        for s, r in sorted(self.sensors.items()):
            if s.startswith('M'):
                continue
            d = {
                'message_count': r['count'],
                'first_s': round(r['first_t'], 2),
                'last_s': round(r['last_t'], 2),
                'last_value': r['last_observed'],
            }
            if r['numeric']:
                ns = r['numeric']
                d['numeric'] = {
                    'min': min(ns),
                    'max': max(ns),
                    'mean': round(sum(ns) / len(ns), 4),
                    'threshold': None,
                }
            else:
                d['observed_value_changes'] = len(r['transitions']) - 1
                if len(r['transitions']) > 1:
                    d['between_value_run_observations_s'] = [
                        round(b['t'] - a['t'], 2) for a, b in zip(r['transitions'], r['transitions'][1:])
                    ]
            non_motion[_sensor_label(s)] = d
        return {
            'observation_span_s': round((self.last or 0) - (self.first or 0), 2),
            'message_count': self.count,
            'between_messages_s': self._between_messages(),
            'observed_sensor_groups': {k: v.copy() for k, v in self.groups.items()},
            'key_timeline': self._build_key_timeline(),
            'motion_trajectory': [{'sensor': x['sensor'], 'on_count': x['on_count'], 't': x['t'].copy()} for x in self.motion_runs],
            'non_motion_sensors': non_motion,
        }

    def snapshot(self):
        result = {}
        for s, r in sorted(self.sensors.items()):
            d = {
                'message_count': r['count'],
                'first_observation_s': r['first_t'],
                'last_observation_s': r['last_t'],
                'last_observed_value': r['last_observed'],
            }
            if r['numeric']:
                ns = r['numeric']
                mean = sum(ns) / len(ns)
                d['numeric'] = {
                    'first': r['numeric_first'],
                    'last': {'t': r['last_t'], 'value': ns[-1]},
                    'min': min(ns),
                    'max': max(ns),
                    'mean': round(mean, 8),
                    'population_sd': round((sum((n - mean) ** 2 for n in ns) / len(ns)) ** 0.5, 8),
                    'threshold': None,
                    'weighting': 'unweighted observed readings; not time weighted',
                }
            else:
                d['message_counts_by_value'] = r['counts'].copy()
                if r['transitions']:
                    d['ordered_value_runs'] = [x.copy() for x in r['transitions']]
                    d['observed_value_changes'] = len(r['transitions']) - 1
                    d['between_value_run_observations_s'] = [
                        round(b['t'] - a['t'], 6) for a, b in zip(r['transitions'], r['transitions'][1:])
                    ]
            result[s] = d
        return {
            'observation_span_s': round((self.last or 0) - (self.first or 0), 6),
            'message_count': self.count,
            'between_messages_s': self._between_messages(),
            'observed_sensor_groups': {k: v.copy() for k, v in self.groups.items()},
            'key_timeline': self._build_key_timeline(),
            'motion_trajectory': [{'sensor': x['sensor'], 'on_count': x['on_count'], 't': x['t'].copy()} for x in self.motion_runs],
            'sensors': result,
            'missing_readings_are_not_negative_evidence': True,
            'last_observed_is_not_assumed_current': True,
        }
