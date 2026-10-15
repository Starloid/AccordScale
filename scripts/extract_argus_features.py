"""PCAP/Argus -> ra comma CSV -> canonical token-preserving CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import re
try:
    from .argus_fields import DEFAULT_FIELDS, HEADER_ALIASES
except ImportError:
    from argus_fields import DEFAULT_FIELDS, HEADER_ALIASES


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_fields(fields):
    if (not isinstance(fields, list) or not fields or any(not isinstance(f, str) for f in fields)
            or len(set(fields)) != len(fields) or any(f not in DEFAULT_FIELDS for f in fields)):
        raise ValueError('fields must be a unique nonempty subset of preserved field names')
    return fields


def validate_metadata(path, rows):
    """Metadata is supplied by the caller, never guessed from packet contents."""
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'row_index', 'label', 'client_id', 'group_id', 'split'}
        if (reader.fieldnames is None or not required.issubset(reader.fieldnames)
                or len(set(reader.fieldnames)) != len(reader.fieldnames)):
            raise ValueError('metadata needs unique row_index,label,client_id,group_id,split columns')
        count = 0
        for count, row in enumerate(reader, 1):
            if (None in row or any(row.get(k) is None or not row[k].strip() for k in required)
                    or row['row_index'] != str(count - 1) or row['label'] not in ('0', '1')
                    or row['split'] not in ('train', 'select', 'calibration', 'test', 'validation')):
                raise ValueError('metadata alignment, label or split mismatch')
        if count != rows:
            raise ValueError('metadata row count differs from extracted flow rows')
    return dict(rows=count, sha256=sha256(path), copied=False)


def canonical_header(value):
    normalized = re.sub(r'[^a-z0-9]+', '_', value.strip().lower()).strip('_')
    return HEADER_ALIASES.get(normalized, normalized)


def csv_to_csv(source, destination, fields=None):
    """Validate ordered headers and preserve CSV values except outer whitespace."""
    fields = validate_fields(DEFAULT_FIELDS if fields is None else fields)
    stats = dict(rows=0, missing_fields={f: 0 for f in fields}, header_validated=False)
    with Path(source).open(encoding='utf-8', newline='') as inp, \
            Path(destination).open('x', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        for row in csv.reader(inp, strict=True):
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            row = [value.strip() for value in row]
            if not stats['header_validated']:
                if [canonical_header(v) for v in row] != fields:
                    raise ValueError('ra CSV header/order differs from requested fields')
                stats['header_validated'] = True
                writer.writerow(fields)
                continue
            if len(row) != len(fields):
                raise ValueError('ra CSV row field count differs from requested fields')
            writer.writerow(row)
            stats['rows'] += 1
            for field, value in zip(fields, row):
                stats['missing_fields'][field] += int(value == '')
    if not stats['rows']:
        raise ValueError('no flow rows in ra CSV')
    return stats


def run_tool(command, stdout_path, stderr_path, timeout):
    with stdout_path.open('xb') as out, stderr_path.open('xb') as err:
        completed = subprocess.run(command, stdout=out, stderr=err, timeout=timeout, check=False)
    if completed.returncode:
        raise RuntimeError(f'external tool exited {completed.returncode}; see {stderr_path.name}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--pcap', type=Path)
    inputs.add_argument('--argus', type=Path)
    inputs.add_argument('--csv', type=Path, help='canonicalize existing ra comma CSV with header')
    parser.add_argument('--output-dir', type=Path, required=True, help='new private output directory')
    parser.add_argument('--argus-bin', default='argus')
    parser.add_argument('--ra-bin', default='ra')
    parser.add_argument('--fields', type=Path, help='JSON array of preserved field names')
    parser.add_argument('--metadata', type=Path, help='separate row-aligned metadata CSV; not copied')
    parser.add_argument('--timeout', type=float, default=300)
    args = parser.parse_args(argv)
    if not 0 < args.timeout < float('inf'):
        parser.error('timeout must be finite and positive')
    source = (args.pcap or args.argus or args.csv).resolve(strict=True)
    fields = validate_fields(json.loads(args.fields.read_text(encoding='utf-8')) if args.fields else DEFAULT_FIELDS)
    dest = args.output_dir.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', input_sha256=sha256(source), fields=fields,
                    commands=[], data_publication_authorized=False, metadata=None)
    try:
        extracted = args.csv
        if extracted is None:
            argus = args.argus
            if argus is None:
                argus = dest / 'flows.argus'
                command = [args.argus_bin, '-r', str(source), '-w', str(argus)]
                manifest['commands'].append(command)
                run_tool(command, dest/'argus.stdout.log', dest/'argus.stderr.log', args.timeout)
                if not argus.is_file() or argus.stat().st_size == 0:
                    raise RuntimeError('Argus did not produce a nonempty output')
            extracted = dest/'ra.csv'
            command = [args.ra_bin, '-r', str(argus.resolve()), '-c', ',', '-s', *fields]
            manifest['commands'].append(command)
            run_tool(command, extracted, dest/'ra.stderr.log', args.timeout)
        manifest['format'] = 'ra_comma_csv'
        stats = csv_to_csv(extracted, dest/'features.csv', fields)
        manifest.update(stats=stats, csv_sha256=sha256(dest/'features.csv'))
        if args.metadata:
            manifest['metadata'] = validate_metadata(args.metadata, stats['rows'])
        manifest['status'] = 'completed'
    except Exception as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (dest/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(status=manifest['status'], rows=stats['rows'], fields=len(fields))))


if __name__ == '__main__':
    main()
