# AccordScale: Feature Skew Mitigation in Slice-Based FL-IDS

## Publication

**AccordScale: Feature Skew Mitigation in Slice-Based FL-IDS**

Published in **IEEE Access**, vol. **14**, pp. **175670-175689**, **2026**.

Authors: **Min-Gyu Kim** and **Jonghyun Kim**.

- [IEEE Xplore article](https://ieeexplore.ieee.org/document/11783333)
- DOI: [10.1109/ACCESS.2026.3752176](https://doi.org/10.1109/ACCESS.2026.3752176)

## Citation

If you use AccordScale in your research, please cite the associated article.
Citation metadata is available in [CITATION.cff](CITATION.cff) and
[CITATION.bib](CITATION.bib). The DOI above identifies the article, not a software release.

## SliceSecure dataset reference

The paper uses the SliceSecure dataset introduced in
[SliceSecure: Impact and Detection of DoS/DDoS Attacks on 5G Network Slices](https://doi.org/10.1109/FNWF55208.2022.00117),
IEEE Future Networks World Forum (FNWF), 2022.

## Overview

Train-only, client/server preprocessing for a user-supplied federated learning environment.
This package provides **preprocessing and input preparation, not full IDS performance reproduction**.
It contains no networking, Flower deployment, Docker image, model training, aggregation,
baseline comparison, hyperparameter search, or full paper experiment runner.

## Quick start

Python 3.10+; NumPy and scikit-learn (see `requirements.txt`). The extraction CLI uses
only the Python standard library; external Argus and ra are needed for binary inputs.
Run these commands from the repository root in a separate environment:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python examples/client_server_flow.py
```

The example uses synthetic inputs and three clients. No real dataset is bundled.
Expected: one active numeric coordinate, unchanged categorical coordinates, and
successful JSON state restoration. It does not train an IDS model.

## Layout and workflow

```text
accordscale/       client fitting/transforms, server policy, profile/schema validation
scripts/           optional Argus input preparation (standard library)
examples/          runnable synthetic client/server exchange
configs/paper.json paper schema and expected activation reference
data/README.md     caller-owned Common-FS, metadata, units and privacy contract
tests/             synthetic unit tests; no external tools needed
```

| Stage | Owner / entry point | Result |
| --- | --- | --- |
| Optional capture extraction | `scripts/extract_argus_features.py` | Private CSV and provenance manifest |
| Common-FS and splits | Your data pipeline | Ordered matrix, Train labels/groups, frozen vocabulary |
| Local Train fitting | `Client.fit_train` | Local state and JSON-compatible profile |
| Shared policy | `aggregate` on declared roster | Active coordinates and median references |
| Fixed transformation | `Client.bind`, then `transform` | Inputs for your existing FL system |

The 88 extraction fields are **not** the 25 paper model coordinates. Feature
selection, vocabulary construction and client/split assignment remain caller-owned.
See [the runnable example](examples/client_server_flow.py) for concrete API arguments.

## Client/server contract

1. Agree on an ordered `Schema` and the complete participating client roster.
2. Each `Client.fit_train(..., role='train')` fits local preprocessing and returns a profile.
3. Serialize profiles with `json.dumps(profile, allow_nan=False)` and deliver them using
   your own communication layer. Call `aggregate(profiles, expected_clients)` on the server.
4. Deliver its JSON policy; call `client.bind(policy, expected_clients=roster)` locally.
5. Call `client.transform(values, feature_names=schema.names)` on every subsequent split.
   No labels are required for transformation. Do not refit on held-out inputs.

The server rejects missing, duplicate and unexpected clients and mismatched feature
order, kinds, transforms or dtypes. Profiles contain only schema/participant identity,
per-numeric-coordinate gaps, and two-class support row/group counts. Raw flows,
individual labels and group IDs remain local. These summaries are NOT a differential
privacy or secure aggregation mechanism; use authenticated transport and protect them.
Client binding detects accidental stale/mismatched profiles, not a malicious server.

### Numeric calculation

For every declared numeric coordinate, each client computes:

```text
gap = mean(LocalStd[all attack Train rows]) - mean(LocalStd[all normal Train rows])
```

Original numeric zero and missing values are excluded **only from support counts**,
not from either class mean or scaler fitting. A coordinate is active only when **all**
declared clients have a common gap sign, absolute gap at least 0.1, and each class has
at least 50 supported rows and 10 distinct supported groups. The reference is the
median gap across clients; local gain is `clip(reference / local_gap, 0.5, 2.0)`.
Inactive and categorical gains are one. No active feature list is forced.

### Input semantics

- Input is a two-dimensional NumPy array in the exact declared order and dtype.
  Native numeric missing values are `NaN`; infinities are rejected.
- Numeric columns use the declared `identity` or nonnegative `log1p` transform once,
  missing values are imputed to zero, then Local Train StandardScaler statistics are
  applied (population variance; constant features use scale one).
- Original zeros remain zero before centering. They generally become nonzero after
  standardization. They must NOT be restored to zero afterward. Standardized zeros
  remain zero under the multiplicative correction.
- One-hot coordinates must already be encoded with a frozen, user-supplied vocabulary.
  This package does not discover Common-FS, infer types, fit a categorical vocabulary,
  select rows, construct client partitions or split data.
- Preserve original categorical token semantics, especially internal spaces in TCP
  option tokens. Do not replace an exactly-one category with a multi-hot flag encoding.
- Metadata (source, client, label, group, split, session identifiers, IP and ports) must
  not be model features. A basic name denylist is only a guardrail, not a semantic audit.
- `fit_prepared_train` / `transform_prepared` are explicit adapters for already
  transformed, zero-imputed matrices, not standardized matrices. The fitting adapter
  additionally requires the original numeric zero-or-missing mask. Never log twice.
- Statistics use float64. To preserve the paper learning-input path, LocalStd is cast
  to float32 before float64 gain multiplication, and output is float32. Input schema
  dtype is checked rather than silently coerced.

Save local state as JSON using `client.to_dict()`; restore with `Client.from_dict(...)`.
Protect this state locally. It contains preprocessing statistics, not training rows.
State validation is not cryptographic authentication; store it in a trusted location.

## Paper configuration

`configs/paper.json` declares the paper's 5-client, 25-coordinate schema, with **15
numeric candidates and 10 one-hot coordinates**. It records seven expected active
features (`dur`, `spkts`, `rate`, `pkts`, `sbytes`, `dhops`, `smeansz`) for equivalence
testing only. Different data can activate a different set. Core code has no fixed
client count, feature dimension or Train row count.

The paper schema must be paired with its original Common-FS vocabulary and upstream
semantic normalization. Merely selecting similarly named CSV columns is not equivalent.
No general performance or multi-seed validation claim is made by this extraction.

## Argus input preparation

See `data/README.md` for token, metadata and privacy contracts.

```sh
python scripts/extract_argus_features.py --pcap PRIVATE/sample.pcap --argus-bin /path/to/argus --ra-bin /path/to/ra --output-dir outputs/pcap-check
python scripts/extract_argus_features.py --argus PRIVATE/sample.argus --ra-bin /path/to/ra --output-dir outputs/argus-check
python scripts/extract_argus_features.py --csv PRIVATE/ra.csv --output-dir outputs/csv-check
```

Optional `--fields fields.json` accepts a JSON array of canonical fields, e.g.
`["dur", "spkts", "proto", "tcpopt"]`. Default: the preserved 88-field schema.
Optional `--metadata PRIVATE/metadata.csv` validates row-aligned metadata separately;
it is neither copied nor injected into feature CSV. Labels are never inferred.
Output directories must be new; partial outputs and stderr logs survive failures.
The binary path uses `argus -r ... -w ...`, then `ra -r ... -c , -s ...`.
Use trusted executable paths.

Successful PCAP outputs are `flows.argus`, raw `ra.csv`, canonical `features.csv`,
tool logs, and `manifest.json` (commands, input/output hashes, row/field statistics).
Existing-Argus input skips the sensor step. Existing-CSV input only canonicalizes.
All outputs, local states and manifests are private, including synthetic extraction tests.
Each row must have exactly the requested number of fields. Recognized display
headers are mapped to canonical names in order; unknown/reordered headers fail.
### External tools

Install Argus (sensor) and Argus clients (`ra`) separately using their official
instructions. Extraction was verified with 5.0.0; use a matching sensor/client
pair and verify fields and tokens on a small local input before changing versions.
Linux distributions may package `argus-server` and `argus-clients`; package versions
must be checked. Windows users need an appropriate supported build/environment and
must run this script in the same environment as the executables. No Docker is required
or distributed.

Official instructions: [Getting Argus](https://openargus.org/getting-argus) and
[Argus clients](https://github.com/openargus/clients). Argus binaries and their source
are not bundled and retain their own licenses. Record `argus -V` and `ra -V` alongside
your private validation results; executable paths/commands are recorded in the manifest.

## Validation

Verified on Python 3.12.9, NumPy 2.1.2 and scikit-learn 1.5.2:

- 15 unit tests and the synthetic client/server example passed.
- Frozen paper Train inputs reproduced 15 numeric candidates and seven active
  features; all five clients' standardized and final arrays matched the reference exactly.
- Argus/ra 5.0.0 processed an offline synthetic PCAP (four packets, two flows,
  88 fields). PCAP and existing-Argus routes produced identical final CSV files.

These are preprocessing checks, not IDS performance validation. The binary-tool
check covers a small synthetic capture, not all protocols or real datasets.
Other dependency versions within the declared ranges have not been tested.

## Data and license

Only synthetic examples and unit-test fixtures are included. Keep captures,
extracted data, metadata, logs and fitted client state private; see
[data handling](data/README.md). Argus binaries are not bundled.

Code license: [MIT](LICENSE).
