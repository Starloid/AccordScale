# Data contract and public data inventory

**No real data are included.** Keep extraction inputs, Argus outputs, CSVs,
metadata and logs private. This package does not provide anonymization.
Synthetic numeric arrays and tiny CSV strings embedded in tests/examples are the only
sample data in the public source. Store private validation inputs outside this folder.

## Extraction fidelity

The extractor calls Argus with `-r INPUT -w OUTPUT`, then ra with
`-r ARGUS -c , -s FIELDS...`. It uses Python's
CSV reader/writer (not string splitting), preserving quoted delimiters and empty
fields. Recognized display headers are mapped to canonical field names. Header order and every row's field count must match exactly.

CSV rows are not filtered by protocol: record order and management tokens, if emitted,
are retained. The header is never a data row.
Missing cells remain empty strings; outer whitespace is stripped;
internal spaces, literal zero and other tokens are preserved. No numeric coercion,
unit conversion, attack inference or label repair occurs in the extraction step.
Malformed CSV fails with partial files preserved.

The downstream Common-FS adapter must provide declared native numeric values and
pre-encoded one-hot columns. It must explicitly map its missing tokens to NaN;
do not silently interpret malformed text as zero. Paper units include seconds for
`dur`, `tcprtt`, `synack`; packets for packet counts; bytes for byte counts;
packets/second for `rate`; bits/second for `load`; bytes/packet for `smeansz`/`dmeansz`;
hops for `dhops`; percentage for `ploss`. No automatic conversion to other units is made.
QoS codes and TCP option tokens are categorical, not continuous scalar measurements.

## Separate metadata

`--metadata` accepts CSV columns `row_index,label,client_id,group_id,split` (additional
audit columns may exist but never enter features). `row_index` is the zero-based order
of emitted CSV data rows after header removal. Rows must match exactly;
labels must be user-supplied binary `0` (normal) / `1` (attack). Accepted split values:
`train`, `select`, `calibration`, `test`, `validation`.

An example contract, not a real record:

```csv
row_index,label,client_id,group_id,split
0,0,client-a,group-a,train
```

Metadata alignment by row index does not prove correct labeling or leakage-free
splitting. Users must preserve provenance and group ownership, use only Local Train
for fitting, and prevent related groups crossing incompatible split/client boundaries.

## Before any future data release

Before sharing data, establish source redistribution rights, consent, sensitive
identifiers/payload risk, metadata linkage risk, size and the exact file inventory.
Removing IP columns alone does not establish anonymization.
