# DH-STGN Task 6 tensor input contract

Task 6 reads the accepted `dhstgn-data-rstgcn-v1` release for the RSTGCN September 2024 retrospective benchmark. The adapter checks the frozen model input contract and graph schema hashes before use. The contract JSON records exact feature and mask order. Category vocabularies come from the hash-pinned Task 5 contract and retain index zero for unknown node categories. [Task 6 contract JSON](tensor_input_contract.json) · [Frozen contract](../data_audit/model_input_contract.json)

## Graph inputs

| Store | Numerical tensor | Shape |
| --- | --- | --- |
| `train_node` | `x` | `[N_train, 96]` |
| `station_node` | `x` | `[N_station, 101]` |
| `station_node → connected_to → station_node` | `edge_attr` | `[E, 5]` |
| `train_node → latest_observed_at → station_node` | `edge_attr` | `[E, 5]` |
| `train_node → scheduled_to_visit → station_node` | `edge_attr` | `[E, 12]` |
| `station_node → observed_train → train_node` | `edge_attr` | `[E, 5]` |
| `station_node → scheduled_train → train_node` | `edge_attr` | `[E, 12]` |
| `train_node → potential_interaction → train_node` | `edge_attr` | `[E, 12]` |

`TensorAdapter.from_loader(loader).convert(snapshot)` returns a `GraphInput` with `graph`, `identity` and the frozen contract hash. The PyG graph always contains both node types and all six relations, including empty stores. `x` and `edge_attr` are contiguous `float32` copies of the frozen values. Every relation has an `int64` `edge_index` of shape `[2, E]` in source and destination local order. Parallel scheduled occurrences retain row order and `scheduled_visit_id` in both directions.

Categorical fields are separate one-dimensional `int64` tensors named `category_<field>`. Node identities, graph-local positions and scheduled-visit IDs are indices or metadata. They are excluded from the numerical feature matrices. The production train store carries a stable `service_index` and the CPU metadata carries both candidate-run and service strings. Different candidate runs may share a service. `identity.global_to_local` maps stable node keys to local tensor rows.

`presence` is a boolean vector on node stores. `validity`, `missing` and `binary` are boolean matrices in the documented order. The frozen numerical matrices retain their original missing-indicator and binary channels. Station calendar missingness is available via `missing`; the station `validity` matrix follows the subset exposed by the loader. The topology `valid_topology_distance` is in the `connected_to` binary mask.

## Queries and supervision

Call `SupervisionAdapter(loader).issue(graph_input)` for issued train queries and then `retrieve(queries)` for retrospective targets. `TensorRows` exposes aligned tensors by field name and retains text and datetime metadata on the CPU.

| Rows | Identity and references | Targets and masks |
| --- | --- | --- |
| Train issues | `sample_id`, family, cutoff, split, candidate run, service, `target_schedule_row`, target station and `station_step` | Run and station local indices for gathering graph representations |
| Train supervision | One row per issued query in the supplied order | Reported arrival and departure in minutes as `float32`, severe delay as `bool`, individual validity masks, separate reported-departure validity and independent-provenance flags |
| Station supervision | View, station, cutoff, hour horizon and target interval | Reported mean arrival delay in minutes as `float32`, boolean availability and `int64` cohort count |
| Hierarchical groups | `(view, split, cutoff_hour, horizon_hours, target_hour, station_code)` and `station_target_index` | Complete and partial alignment masks, coverage ratio, full station cohort count and matched query and visit counts |
| Hierarchical members | Exact `sample_id`, source row, `group_index` and `train_target_index` | Realized membership for compatible station and train rows |

Train `station_step` counts upcoming scheduled visits. Station horizons count 1–3 hours and each target is the interval `[cutoff + (h−1) hours, cutoff + h hours)`. Event-driven issues provide train supervision. Hourly issues support both actual-hour and scheduled-hour station views, with only whole in-split intervals. Context supplies graph history and no supervised targets. Hierarchical retrieval requires the issued train queries referenced by the requested cohorts. Full-cohort eligibility uses the complete alignment mask.

Unavailable scalar targets use finite zero or false placeholders with a false mask. Gather or select valid rows before computing a loss. `masked_pairs` performs this selection and returns empty tensors if no target is available. Reported departure remains a separate supplied label, with independent provenance false throughout the release. Realized outcomes and members have no graph feature or relation.

## Temporal history and independent batches

`TemporalAdapter(loader, adapter.contract).get(cutoff, specification)` returns separate `recent`, `daily`, `weekly` and `event` branches. Each branch has chronological signed `int64` minute offsets, `float32` station history `[T, N_station, 101]` and train history `[T, N_aligned_run, 96]`. The station and candidate-run axes use stable keys and boolean presence. Absent cells are zero with false presence. Event intervals retain their actual spacing. Empty branches retain their typed axes with `T = 0`. History lengths come from the caller.

`batch_samples` collates independent `GraphSample` objects. PyG offsets edge endpoints by preceding counts of each source and destination type. The adapter offsets query node gathers and supervision row references explicitly. Global keys, sample IDs and visit IDs retain their original values. Use PyG node `batch` and `ptr` and the sidecar `sample_index` to identify the contributing sample. Batched train targets have a `query_index` into the batched query table. Group `station_target_index` and member `group_index` and `train_target_index` refer to their respective batched tables. Supervised batching enforces a shared chronological split.

Graph, supervision, temporal and batched containers support `.to(device)` while keeping text and datetime metadata on the CPU. CPU transfer was exercised. An unavailable CUDA request raises an explicit error. CUDA transfer and execution await the approved GPU environment.

## Local entry point

```python
from pathlib import Path

from src.graph_construction.graph_loader import GraphLoader
from src.learning.data.batching import GraphSample, batch_samples
from src.learning.data.supervision_adapter import SupervisionAdapter
from src.learning.data.tensor_adapter import TensorAdapter

root = Path.cwd()
loader = GraphLoader(root / "data/graphs/rstgcn_v1", root)
adapter = TensorAdapter.from_loader(loader)
inputs = adapter.convert(loader.get_graph_snapshot(11580))
targets = SupervisionAdapter(loader)
queries = targets.issue(inputs)
sample = GraphSample(inputs, queries, targets.retrieve(queries))
batch = batch_samples([sample]).to("cpu")
```
