# Unified dwell-time and departure delay estimation

The departure head retains the same output contract in both operating modes. It reuses the train query representation and the approved scheduled occurrence. Its timing calculation is a physical identity and its reuse as a configurable prediction mechanism is an engineering contribution. [Architecture](../../ARCHITECTURE.md) · [Mathematical design](mathematical_design.md)

## Timing and applicability

Let \(S_A,S_D,A_A,A_D\) be scheduled and independent actual arrival and departure times on a dated or supported unwrapped candidate clock. Define \(W_s=S_D-S_A\), \(W_a=A_D-A_A\), \(\delta W=W_a-W_s\), \(D_A=A_A-S_A\) and \(D_D=A_D-S_D=D_A+\delta W\).

\[
\widehat D_D=\widehat D_A+\widehat W_a-W_s,\qquad
\mathrm{ETA}=S_A+\widehat D_A,\qquad
\mathrm{ETD}=\mathrm{ETA}+\widehat W_a=S_D+\widehat D_D.
\]

Use minutes as the arithmetic unit and retain the range of real-valued signed deviations. A shorter actual stop makes \(\delta W<0\); nonnegative \(W_a\) is still required. Early departures are neither clamped nor asserted permissible. Any later operational no-early-departure rule belongs to a separately justified scenario policy. Zero-duration scheduled or actual stops are valid if independently evidenced.

The issue interface supplies candidate scheduled arrival, target occurrence and raw scheduled dwell. A future implementation can read \(\texttt{static/train_route_templates.parquet}\) by \(\texttt{target_schedule_row}\) for terminal state, route validity and candidate arrival/departure offsets. Require consistent occurrence identity, nonnegative ordered offsets, agreement of the offset difference with finite raw \(W_s\) when both are present, and an applicable departure. The scheduled graph edge's \(\texttt{scheduled_time_valid}\) and dwell missing indicator support validation, but normalized dwell is never used in timestamp arithmetic. Terminal status belongs to the **target** visit. Use its applicable route flag rather than inferring from the train's current position. Absolute historical timing and publication provenance are unverified in the frozen data. Label any returned dates as candidate timestamps. Clock-only or ambiguous order remains unanchored. Do not add one day to fix an inversion.

| Gate | Source in RSTGCN mode | Use |
| --- | --- | --- |
| Scheduled dwell valid | Raw query dwell, matching occurrence, compatible nonnegative schedule offsets | Required for the nominal actual-dwell value and timing arithmetic |
| Reported arrival valid | \(\texttt{arrival_mask}\) | Arrival scoring |
| Reported departure valid | \(\texttt{valid_reported_departure_label}\) and \(\texttt{departure_mask}\) | Score supplied labels in the same units, with redundancy disclosed |
| Independent arrivals/departures | \(\texttt{independent_departure_provenance}\) is false; no verified paired independent provenance | Enables future independent-pair objectives only |
| Independent dwell valid | False in RSTGCN. Future gate requires two independently verified dated endpoints in correct order | Activates dwell training on paired observations |
| Predicted departure timestamp valid | Applicable target departure, scheduled validity and supported timing anchor | Governs ETD availability; separate from reported-delay availability |
| Terminal/non-applicable | Match target \( \texttt{is_destination}\) and route validity | Mask dwell/ETD for a terminal or unsupported departure |

When a valid reported delay is available on a row with unavailable timing, RSTGCN's reported-delay forecast and score may still use the deterministic residual assumption. The separately masked dwell duration and ETD remain unavailable. Terminal rows follow the same distinction for reported metrics and have no physical ETD. A valid anchor for arrival on its own can still produce a candidate ETA. The design uses no outcome to decide prediction-time applicability or to fill raw timing fields.

## Reported-delay mode for RSTGCN

The frozen release reports identical arrival and departure labels on all 1,282,325 observations. This establishes redundancy of the supplied labels, while independent physical dwell residual remains unidentifiable. Set \(\widehat W_a=W_s\) on valid applicable schedules and the model residual to deterministic zero. The departure delay distribution is the arrival distribution pushed through \(D\mapsto D+0\). Its mean, variance and quantiles are therefore the same. No dwell network parameters participate. \(L_D=0\) and no gradient from duplicated departure labels enters training. Score reported departure separately on its frozen mask and flag its redundancy on the common eligible rows. Actual physical equality of dwell is unverified. [Dataset audit](../data_audit/FINAL_DATASET_AUDIT.md)

## Future adaptive mode

An approved future adapter can provide matched, independently verified timed observations and the previous mask distinctions. Within the existing departure head use a biased \(128\to64\to4\) MLP with GELU and dropout after the first layer. Outputs \((a_W,b_W,c_W,\beta_W)\) parameterize

\[
\begin{aligned}
p_W &= \sigma(12\tanh(a_W/12)),\\
\mu_W(d) &= 1.5+4.5\tanh(b_W/4.5)+\tanh(\beta_W)\tanh(d/60),\\
\sigma_W &= 0.1+1.15\sigma(c_W),\\
W_a\mid D_A=d &\sim p_W\delta_0+(1-p_W)\,{\rm LogNormal}(\mu_W(d),\sigma_W^2).
\end{aligned}
\]

This yields a nonnegative dwell with an explicit atom for zero, a conditional mean \((1-p_W)\exp(\mu_W(d)+\sigma_W^2/2)\), and a strictly positive mean unless the positive component's weight is zero. For a point forecast use the marginal \(E[W_a]\) under the arrival distribution, or label any plug-in prediction \(E[W_a\mid D_A=\widehat D_A]\) as conditional. Both feed the same identity. Input context such as progress, congestion proxy, current and historical delay and timing is already represented through the fused states and scheduled edge. No unverified historical actual dwell is included.

Use one joint conditional likelihood factor \(p(W_a\mid D_A,q)\) on independent, valid paired rows with released timing precision and masks. For example, continuous verified dwell uses the mixture density/atom and rounded dwell uses its interval probabilities. Joint training also preserves the arrival likelihood. A future direct departure score can evaluate the predictive marginal without adding a second likelihood for the same deterministically related observation. Enable a positive weight for \(L_D\) only under a future independently supervised protocol. Retrain and validate on that approved data before use.

## Joint uncertainty

Draw a common \(D_A^{(k)}\) for each paired arrival/dwell sample, then draw \(W_a^{(k)}\mid D_A^{(k)}\). Compute \(D_D^{(k)}=D_A^{(k)}+W_a^{(k)}-W_s\). The exact CDF is
\[
F_{D_D}(x)=\int F_{W_a\mid D_A=d}(x-d+W_s)\,dF_{D_A}(d).
\]

An integral over the arrival atom and positive component or reproducible paired draws gives means, intervals and samples. The moment identity is
\[
E[D_D]=E[D_A]+E[\delta W],\qquad
\operatorname{Var}(D_D)=\operatorname{Var}(D_A)+\operatorname{Var}(\delta W)+2\operatorname{Cov}(D_A,\delta W).
\]

Use the law of total variance or moments of paired samples to avoid a cancellation-prone subtraction when computing variance. Train-attached arrival and departure share the same draw. Do not add marginal quantiles. This conditional model permits covariance without assuming its estimated relationship will generalize. In reported mode \(\delta W=0\) deterministically, so the covariance and residual variance are zero and no paired evaluation is needed.

## Bounds and validation

Unified arithmetic is \(O(Q_T)\) with no parameters. The future MLP adds \(128\cdot64+64+64\cdot4+4=8{,}516\) parameters and 8,448 multiply-accumulates per query. The scalar transforms are constant cost per query. Distribution sampling or quadrature with \(B\) fixed nodes is \(O(BQ_T)\). Exact empty, terminal and unsupported cases return validity masks before any arithmetic on missing timestamps. There is no extra encoder.

| Standalone case | Expected and checked result |
| --- | --- |
| Arrival +20 min, scheduled 5, actual 8 | Residual +3 min, departure +23 min |
| Arrival +20 min, scheduled 5, actual 2 | Residual −3 min, departure +17 min |
| Arrival +20 min, scheduled 5, actual 5 | Residual 0 min, departure +20 min |
| Arrival +1 min, scheduled 5, actual 0 | Valid signed departure −4 min for an applicable synthetic stop |
| Scheduled arrival 23:58, scheduled dwell 5, arrival delay 20, actual dwell 8 | Next-day scheduled departure 00:03 and ETD 00:26 |
| Dated endpoints separated by two days and five minutes | Difference 2,885 minutes without modulo truncation |
| Terminal or missing schedule | Timing output unavailable |
| No independent supervision | Reported mode has unit arrival gradient and no dwell gradient |
| Conditional positive component and zero dwell atom | Support is nonnegative, with sum-of-terms variance matching paired samples |

The checks use synthetic values. Independent actual dwell supervision, calendar timing accuracy and operational applicability remain open for future data. [Validation evidence](mathematical_design.json)
