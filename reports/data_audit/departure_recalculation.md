# DH-STGN departure delay recalculation

10 December 2026 · Read-only dataset experiment · Review pending

**Independent departure-delay supervision cannot be recovered from the released clocks.** On all **1,282,325** observations, arrival delay and departure delay have the same residue modulo 1,440 minutes. Scheduled and actual dwell also have identical residues on every row. Direct clock subtraction produces 1,908 apparent differences, all exactly one day. The release gives a train/date key and four clocks of day. It supplies no separate calendar date for any of those clock fields. [Machine-readable results and hashes](./departure_recalculation.json)

## Calculation and scope

The scan used the local observation CSV stored as `data/raw/stations_zones_mapping.json`. All records had four parseable clocks and both numeric labels. Convert each clock to minutes since midnight. The letters `S` and `A` below denote the scheduled and actual clock fields.

| Quantity | Direct clock subtraction |
|---|---|
| Arrival delay | `A_arrival − S_arrival` |
| Departure delay | `A_departure − S_departure` |
| Scheduled dwell | `S_departure − S_arrival` |
| Actual dwell | `A_departure − A_arrival` |

For each quantity also calculate `direct subtraction mod 1,440`, in the range 0–1,439. This is the clock-of-day residue and is the smallest compatible duration under a nonnegative assumption. Direct differences can be negative when clocks straddle midnight or when an event occurs early. Only a verified difference between calendar days would determine the integer number of days to add to the direct result. The calculation assigns no event dates, treats the source date as a key, and compares original labels both numerically and modulo 1,440. Only aggregate results and bounded examples were saved.

## Delay and dwell equality

| Comparison | Identical | Distinct |
|---|---:|---:|
| Original arrival vs departure labels | 1,282,325 | 0 |
| Direct arrival vs departure clock subtraction | 1,280,417 | 1,908 |
| Arrival vs departure delay modulo one day | **1,282,325** | **0** |
| Direct scheduled vs actual dwell subtraction | 1,280,417 | 1,908 |
| Scheduled vs actual dwell modulo one day | **1,282,325** | **0** |

The signed difference `direct departure delay − direct arrival delay` equals `direct actual dwell − direct scheduled dwell` on every row. It is −1,440 minutes on **1,488 rows**, +1,440 on **420 rows**, and zero on the rest. The same observation can produce opposite signs for the direct arrival and departure differences when only one of the paired clock comparisons crosses the midnight boundary. These are arithmetic effects of the clocks, with no remaining within-day dwell variation. If both actual and scheduled dwell are assumed shorter than 24 hours, they are equal in all rows. The release cannot verify either dwell's elapsed whole-day component.

Direct subtraction gives 26,049 negative arrival differences and 27,117 negative departure differences. It gives 795 negative scheduled dwells and 1,863 negative actual dwells. These raw signs alone cannot establish early running or negative elapsed dwell. Scheduled and actual dwell residues each range from 0 to 1,112 minutes. Both are zero on 114,927 rows and positive on 1,167,398. Thus dwell varies across visits, while there is no measurable change between scheduled and actual dwell at any given visit at the recorded minute precision modulo a day.

## Comparison with original labels

| Clock-based comparison | Arrival labels matched | Departure labels matched |
|---|---:|---:|
| Direct difference equals the numerical label | 1,196,883 | 1,195,827 |
| Residue equals the numerical label | 1,222,878 | 1,222,878 |
| Residue agrees with the label modulo 1,440 | 1,223,063 | 1,223,063 |

The **59,262** incongruent rows all have `0` in both delay labels and a one-minute later clock for both arrival and departure. A shared one-minute discrepancy does not supply a distinct departure label. Its source convention remains unverified. For the other **185** rows where the residue differs from the numerical label, both reported delays are at least 24 hours and still agree with the clocks modulo one day. The recorded delay has a whole-day component of one day on 181 rows, two days on one row, and three days on three rows. These whole days come from the original labels. Using them to lift the clock residues would reproduce reported values and would not independently verify those durations.

### Representative observations

All times below are displayed as raw clocks. Dates are source keys. A pair in a delay column gives arrival/departure in minutes. A pair in the dwell residue column gives scheduled/actual dwell in minutes.

| Train, date key, station | Scheduled → actual arrival and departure | Direct delays | Delay residues | Dwell residues | Reported delays |
|---|---|---:|---:|---:|---:|
| `12303`, `2024-09-02`, `BWN` | Arrival 09:05 → 09:20 AM. Departure 09:08 → 09:23 AM. | 15 / 15 | 15 / 15 | 3 / 3 | 15 / 15 |
| `14208`, `2024-09-26`, `MB` | Arrival 11:12 → 11:52 PM. Departure 11:20 PM → 12:00 AM. | 40 / −1,400 | 40 / 40 | 8 / 8 | 40 / 40 |
| `19611`, `2024-09-05`, `RE` | Arrival 11:58 PM → 12:01 AM. Departure 12:01 → 12:04 AM. | −1,437 / 3 | 3 / 3 | 3 / 3 | 3 / 3 |
| `12303`, `2024-09-02`, `HWH` | Both clocks change from 08:00 to 08:01 AM. | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 |
| `14164`, `2024-09-06`, `MTC` | All four clocks read 07:00 PM. | 0 / 0 | 0 / 0 | 0 / 0 | 1,440 / 1,440 |
| `13484`, `2024-09-22`, `BNDP` | Arrival 10:55 → 11:11 AM. Departure 10:57 → 11:13 AM. | 16 / 16 | 16 / 16 | 2 / 2 | 4,336 / 4,336 |

On multi-day journeys, a stop's event dates can differ from the run key even when none of its four clocks crosses midnight within the record. The earlier dated-schedule audit assigned candidate day offsets 0 through 3 and found 29,462 negative consecutive travel gaps under that method, compared with 28,606 under the static schedule. This experiment avoids imposing either timeline. Agreement of the clock residues cannot validate calendar assignment or fix a negative candidate cross-stop gap. [Task 1B timestamp investigation](./critical_investigation.md#3-date-semantics-order-and-physical-plausibility)

## Verification against the official nested release

The pinned official archive at commit `160da04cd3b5dd72588b6cc72b08e84e0b7210b4` was read in memory. Its archive SHA-256 and the hash of the nested member `train_delays_Sep2024.json` matched the previous provenance audit. The same four independent clock subtractions were computed from all nested stops. A separate join on train number, normalized source date key, and station code matched all **1,282,325** records with four identical clock fields and equivalent original delay values. The nested scan reproduced all equality counts, the ±1,440-minute breakdown, and the one-minute and whole-day label comparisons. The nested format supplied the same six clock/label values at each stop. [Official archive](https://github.com/KoyenaChowdhury/RSTGCN/blob/160da04cd3b5dd72588b6cc72b08e84e0b7210b4/Indian-Railway-Network-and-Delays.zip) · [Hash and record-join evidence](./departure_recalculation.json)

All five local raw SHA-256 hashes matched before and after execution and matched the Task 1B checkpoint. The experiment supports keeping the independently supervised departure label masked for RSTGCN. Source evidence with attributable departure event dates and measurement provenance would be needed to establish a distinct target. This finding is ready for review before any architecture or training decision.
