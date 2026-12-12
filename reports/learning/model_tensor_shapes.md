# DH-STGN model tensor shapes

These shapes specify the proposed Task 7 model. Input inventory and ordering come from the accepted Task 5 and Task 6 contracts. \(N_T,N_S,E_r\) denote current train runs, stations and edge instances of relation \(r\). \(N_U\) denotes the union of historical candidate runs and \(L_b\) the number of supplied positions in branch \(b\). \(Q_T,Q_S\) count train and station queries. [Frozen input contract](../data_audit/model_input_contract.json) · [Accepted adapter contract](tensor_input_contract.json)

## Input and history

| Input | Shape and type | Use |
| --- | --- | --- |
| Train numeric | \([N_T,96]\) FP32 | Frozen order, including 46 missing indicators and 4 binary fields |
| Station numeric | \([N_S,101]\) FP32 | Frozen order, including 43 missing indicators and 15 binary fields |
| Train validity, missing, binary | \([N_T,46],[N_T,46],[N_T,4]\) bool | Sidecars |
| Station validity, missing, binary | \([N_S,39],[N_S,43],[N_S,15]\) bool | Calendar missingness accounts for the difference |
| Node presence | \([N_v]\) bool | Masks all biased transforms on absent rows |
| Categories | One \([N_v]\) int64 tensor per field | Embedding row indices |
| Numeric histories | \([L_b,N_U,96]\) and \([L_b,N_S,101]\) FP32 | Slice the train union to current runs for independent temporal processing |
| History presence and offsets | \([L_b,N_U]\), \([L_b,N_S]\) bool and \([L_b]\) int64 | Valid positions and actual elapsed minutes |
| Historical categories | One \([L_b,N_v]\) int64 tensor per field after same-ID gather | Obtain from corresponding underlying snapshots |
| Train and station concatenation | \([N_T,152]\), \([N_S,173]\) FP32 | \(96+32+8+8+8\), \(101+32+3(8)+8+8\) |
| Projected current nodes and history | \([N_v,128]\), \([L_b,N_v,128]\) FP32 | Separate node-type projections shared over time |

| Categorical table | Known classes | Rows including unknown | Width | Parameters |
| --- | ---: | ---: | ---: | ---: |
| Train service | 3,493 | 3,494 | 32 | 111,808 |
| Train current station | 4,577 | 4,578 | 8 | 36,624 |
| Station code | 4,735 | 4,736 | 32 | 151,552 |
| Station zone | 17 | 18 | 8 | 144 |
| Station weekday | 7 | 8 | 8 | 64 |
| Station hour | 24 | 25 | 8 | 200 |
| Node type | 2 | 2 | 8 | 16 |

The frozen unknown ID is zero for the first six tables. Its row is allocated and starts at zero, and can learn when an unknown appears in training. Train run identity is alignment metadata. Node masks, IDs and categorical indices keep their released roles. The elapsed position map is a separate \(3\to8\) affine shared over node types and temporal positions.

| Relation | Source → destination | Edge index | Numeric \(a_e\) | Validity / missing / binary widths | Encoded \(g_e\) |
| --- | --- | --- | --- | --- | --- |
| connected_to | station → station | \([2,E_r]\) | \([E_r,5]\) | 2 / 2 / 1 | \([E_r,32]\) |
| latest_observed_at | train → station | \([2,E_r]\) | \([E_r,5]\) | 2 / 2 / 1 | \([E_r,32]\) |
| scheduled_to_visit | train → station | \([2,E_r]\) | \([E_r,12]\) | 5 / 5 / 2 | \([E_r,32]\) |
| observed_train | station → train | \([2,E_r]\) | \([E_r,5]\) | 2 / 2 / 1 | \([E_r,32]\) |
| scheduled_train | station → train | \([2,E_r]\) | \([E_r,12]\) | 5 / 5 / 2 | \([E_r,32]\) |
| potential_interaction | train → train | \([2,E_r]\) | \([E_r,12]\) | 5 / 5 / 2 | \([E_r,32]\) |

Both scheduled directions have separate \([E_r]\) int64 visit IDs and step indices. Keep rank and width at \(E_r=0\). Edge indices are int64, attributes FP32 and masks bool.

## Network and output shapes

| Operation | Principal shapes |
| --- | --- |
| SHGT Q/K/V | Per-type Q \([N_v,4,32]\). Relation K and V \([N_{\mathrm{src}(r)},4,32]\), gathered by edge instance. |
| SHGT edge projections | Scores \([E_r,4]\), additive edge values \([E_r,4,32]\), combined logits and weights \([E_r,4]\). |
| SHGT reduction | Per-destination heads \([N_v,4,32]\), output \([N_v,128]\), FFN intermediate \([N_v,256]\). |
| Regular GD-TCN | Per branch represented for convolution as \([N_v,128,L_b]\). Each filter, gate and layer output retains that shape. |
| Event branch | Per-node state \([N_v,128]\). Present-event affine input \([N_v,257]\) from current input, decayed state and one elapsed scalar. |
| Branch combination | \([N_v,4,128]\) branch outputs, \([N_v,4]\) scores and masks, \([N_v,128]\) temporal output. |
| Spatial-temporal fusion | \([N_v,256]\) gate input and \([N_v,128]\) gate and fused output. |
| Hierarchical fusion | Direction-specific source and destination projections \([N_v,64]\), relation edge term \([E_r,64]\), scalar logits \([E_r]\), messages and updated nodes \([N_v,128]\). |
| Query embeds and MLPs | Independent \(3\times8\) tables for steps and horizons. Concatenations \([Q_T,276]\), \([Q_S,136]\). MLP outputs \([Q_T,128]\), \([Q_S,128]\). |
| Arrival, station and severe heads | \([Q_T,3]\), \([Q_S,3]\), \([Q_T,1]\). |
| Departure head | Per train query, scalar scheduled/actual/residual dwell, delay distribution and timing outputs with validity flags. Future adaptive MLP \(128\to64\to4\) gives \([Q_T,4]\) conditional parameters. |
| Hierarchical supervision | For \(J\) groups and \(M\) exact matches, group and station references \([J]\), member-to-group and member-to-train references \([M]\), masks \([J]\), predictions and losses \([J]\) after segment reductions. |

The two graph types and all six relations remain present even when their axes are empty. Graph batching concatenates per-type current rows and offsets endpoints and supervision references separately. Temporal branches align within each graph sample. Padding across samples is masked and never identifies different candidate runs or valid zeros. Forecast keys, unnormalized dwell metadata and membership remain separate from numerical model inputs. Complete parameter formulas and counts are in the feasibility report. [Parameter and resource tables](complexity_and_feasibility.md)
