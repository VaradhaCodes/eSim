"""A study: what Design Lab was asked, saved beside the project.

The dock and the command line both work from one plain dictionary, stored
as ``<project>/design_lab/study.json``.  It names the netlist, the parts
that may vary with their series and tolerance, the node to read, the
sweep, the specs and the seed.  Nothing in it is computed, so it is small,
readable in a diff and safe to edit by hand.

This module also turns that dictionary into the objects the analyses take
(``Circuit``, ``Sweep``, ``Spec``, catalogues, tolerances), so the dock and
the command line cannot drift apart.
"""
import json
import os
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np

from .analyses import Tolerance
from .catalog import series_values
from .engine import Circuit, Sweep
from .measure import Measurement, Spec
from .netlist import Deck, read_netlist

SCHEMA_VERSION = 1
FOLDER = 'design_lab'
FILE = 'study.json'

# Defaults a student would recognise: resistors come in E24 at 1 %,
# capacitors in E12 at 5 %, inductors in E12 at 10 %.
_DEFAULTS = {
    'resistor': ('E24', 0.01), 'capacitor': ('E12', 0.05),
    'inductor': ('E12', 0.10),
}
UNITS = {'resistor': 'Ω', 'capacitor': 'F', 'inductor': 'H'}
_PREFIXES = [(1e9, 'G'), (1e6, 'M'), (1e3, 'k'), (1.0, ''), (1e-3, 'm'),
             (1e-6, 'µ'), (1e-9, 'n'), (1e-12, 'p'), (1e-15, 'f')]


class StudyError(ValueError):
    """The study cannot be run as written; the message says what to fix."""


def engineering(value: float, unit: str = '') -> str:
    """Format ``value`` the way parts are labelled: 33 kOhm, 120 nF."""
    if value == 0 or not np.isfinite(value):
        return '%g %s' % (value, unit)
    for scale, prefix in _PREFIXES:
        if abs(value) >= scale * 0.9999995:
            return ('%.4g %s%s' % (value / scale, prefix, unit)).strip()
    return ('%.4g %s' % (value, unit)).strip()


def study_path(project_dir: str) -> str:
    """Where a project's study is stored."""
    return os.path.join(project_dir, FOLDER, FILE)


def find_netlist(project_dir: str, stem: Optional[str] = None
                 ) -> Optional[str]:
    """The project's main netlist.

    eSim names it after the project: pass that name as ``stem`` and only
    ``<stem>.cir.out`` will do.  Without it, the folder's name is tried,
    then the only ``.cir.out`` in the folder.
    """
    if not os.path.isdir(project_dir):
        return None
    if stem:
        named = os.path.join(project_dir, stem + '.cir.out')
        return named if os.path.isfile(named) else None
    stem = os.path.basename(os.path.normpath(project_dir))
    preferred = os.path.join(project_dir, stem + '.cir.out')
    if os.path.isfile(preferred):
        return preferred
    found = sorted(name for name in os.listdir(project_dir)
                   if name.endswith('.cir.out'))
    return os.path.join(project_dir, found[0]) if len(found) == 1 else None


def default_study(deck: Deck, project_dir: str) -> Dict[str, Any]:
    """A study with sensible starting values for ``deck``."""
    stem = os.path.basename(deck.path)[:-len('.cir.out')]
    fast = stem + '_ideal.cir.out'
    probes = list(deck.probes)
    reference = 'in' if 'in' in probes else ''
    outputs = [node for node in probes if node != reference]
    sweep = {'start': 1.0, 'stop': 1000.0, 'points': 101}
    tokens = (deck.analysis or '').lower().split()
    if len(tokens) == 5 and tokens[:2] == ['.ac', 'lin']:
        try:
            sweep = {'points': max(3, int(tokens[2])),
                     'start': _frequency(tokens[3]),
                     'stop': _frequency(tokens[4])}
        except ValueError:
            pass
    parts = []
    for part in deck.parts:
        series, tolerance = _DEFAULTS[part.kind]
        parts.append({
            'name': part.name, 'vary': True, 'series': series,
            'low': part.value / 100.0, 'high': part.value * 100.0,
            'tolerance': tolerance, 'distribution': 'uniform'})
    return {
        'schema_version': SCHEMA_VERSION,
        'netlist': os.path.basename(deck.path),
        'fast_netlist': fast if os.path.isfile(
            os.path.join(project_dir, fast)) else '',
        'output': outputs[0] if outputs else '',
        'reference': reference, 'sweep': sweep, 'parts': parts,
        'specs': [], 'seed': 0,
    }


def reconcile(study: Dict[str, Any], deck: Deck) -> Dict[str, Any]:
    """Make a saved study fit the netlist it is opened with.

    The study follows the project's netlist, never the other way round:
    its ``netlist`` becomes ``deck``'s file, rows for parts the netlist
    no longer has are dropped, parts it has gained get default rows, and
    a saved design keeps only the parts that still exist.
    """
    known = {part.name: part for part in deck.parts}
    study['netlist'] = os.path.basename(deck.path)
    rows = [row for row in study.get('parts', []) if row['name'] in known]
    listed = {row['name'] for row in rows}
    for part in deck.parts:
        if part.name not in listed:
            series, tolerance = _DEFAULTS[part.kind]
            rows.append({
                'name': part.name, 'vary': True, 'series': series,
                'low': part.value / 100.0, 'high': part.value * 100.0,
                'tolerance': tolerance, 'distribution': 'uniform'})
    study['parts'] = rows
    if 'design' in study:
        study['design'] = {name: value
                           for name, value in study['design'].items()
                           if name in known}
    return study


def _frequency(token: str) -> float:
    """A frequency as eSim writes it in an analysis card: ``100KHz``."""
    from .netlist import parse_value
    return parse_value(token.lower().replace('hz', ''))


def load_study(project_dir: str) -> Optional[Dict[str, Any]]:
    """Read the saved study, or return None when there is none."""
    path = study_path(project_dir)
    if not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as handle:
        study = json.load(handle)
    if study.get('schema_version') != SCHEMA_VERSION:
        raise StudyError('%s was written by a different version of Design '
                         'Lab (schema %r)' % (path,
                                              study.get('schema_version')))
    return study


def save_study(project_dir: str, study: Dict[str, Any]) -> str:
    """Write the study atomically and return its path."""
    path = study_path(project_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    study = dict(study, schema_version=SCHEMA_VERSION)
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(path),
                                         suffix='.tmp')
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            json.dump(study, stream, indent=2, ensure_ascii=False)
            stream.write('\n')
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return path


# -- from the dictionary to the objects the analyses take ---------------
def varied(study: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The parts the study varies, in table order."""
    chosen = [part for part in study['parts'] if part.get('vary', True)]
    if not chosen:
        raise StudyError('Tick at least one part to vary.')
    return chosen


def build_circuit(study: Dict[str, Any], project_dir: str,
                  fast: bool = False) -> Circuit:
    """The study's circuit; the fast model if asked for and present."""
    name = study.get('fast_netlist') if fast else None
    name = name or study['netlist']
    path = os.path.join(project_dir, name)
    if not os.path.isfile(path):
        raise StudyError('The netlist %s is missing.' % name)
    if not study.get('output'):
        raise StudyError('Choose the node to measure.')
    return Circuit(read_netlist(path),
                   vary=[part['name'] for part in varied(study)],
                   outputs=[study['output']],
                   reference=study.get('reference') or None)


def build_sweep(study: Dict[str, Any]) -> Sweep:
    """The study's sweep, with a readable error if it is not usable."""
    sweep = study['sweep']
    try:
        return Sweep(float(sweep['start']), float(sweep['stop']),
                     int(sweep['points']))
    except (ValueError, KeyError, TypeError) as exc:
        raise StudyError('The sweep is not usable: %s.' % exc)


def build_specs(study: Dict[str, Any]) -> List[Spec]:
    """The study's specs, checked against its sweep."""
    if not study.get('specs'):
        raise StudyError('Add at least one goal: what must the circuit '
                         'do?')
    grid = build_sweep(study).grid()
    specs = []
    for row in study['specs']:
        try:
            high = row.get('high')
            measurement = Measurement(
                row['kind'], float(row['low']),
                None if high in (None, '') else float(high))
            spec = Spec(row.get('name') or measurement.label, measurement,
                        row['comparison'], float(row['limit']),
                        float(row.get('scale', 1.0)))
        except (ValueError, KeyError, TypeError) as exc:
            raise StudyError('Goal "%s" is not usable: %s.' % (
                row.get('name', '?'), exc))
        for frequency in (measurement.low, measurement.high):
            if frequency is not None and not np.any(
                    np.isclose(grid, frequency, rtol=1e-9, atol=0.0)):
                nearest = grid[np.argmin(np.abs(grid - frequency))]
                raise StudyError(
                    'Goal "%s" reads %g Hz, which is not one of the '
                    'frequencies simulated (nearest: %g Hz). Change the '
                    'goal, or the frequencies under Analysis settings.' % (
                        spec.name, frequency, nearest))
        specs.append(spec)
    return specs


def describe_goal(spec: Dict[str, Any]) -> str:
    """A stored goal as a sentence: "stay below -20 dB from 49.5 to
    50.5 Hz"."""
    side = {'<=': 'stay below', '>=': 'stay above'}[spec['comparison']]
    if spec.get('kind') == 'band_ripple_db':
        side = ('vary by less than' if spec['comparison'] == '<='
                else 'vary by more than')
    high = spec.get('high')
    where = ('at %g Hz' % spec['low'] if high in (None, '')
             else 'from %g to %g Hz' % (spec['low'], high))
    return '%s %g dB %s' % (side, spec['limit'], where)


def build_tolerances(study: Dict[str, Any]) -> List[Tolerance]:
    """One tolerance per varied part."""
    try:
        return [Tolerance(float(part['tolerance']),
                          part.get('distribution', 'uniform'))
                for part in varied(study)]
    except ValueError as exc:
        raise StudyError('A tolerance is not usable: %s.' % exc)


def build_catalogues(study: Dict[str, Any]) -> List[np.ndarray]:
    """For every varied part, the standard values it may take."""
    tables = []
    for part in varied(study):
        try:
            tables.append(series_values(part['series'], float(part['low']),
                                        float(part['high'])))
        except ValueError as exc:
            raise StudyError('Part %s: %s.' % (part['name'], exc))
    return tables
