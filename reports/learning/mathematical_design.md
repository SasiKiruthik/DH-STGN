# DH-STGN Learning & Prediction mathematical design

Task 7 specification for review, dated 11 December 2026. All dimensions and hyperparameters below are starting choices for experiments. The sole benchmark is the accepted and frozen RSTGCN September 2024 release. Its candidate clocks, targets, 35 production tables and split rules govern the proposed experiments. The architecture diagram remains authoritative. [Architecture](../../ARCHITECTURE.md) · [Frozen release](../../configs/data_layer_release.json) · [Initial model configuration](../../configs/model_design.yaml)

## 1. Input representation

Let \(t\) be the candidate cutoff in minutes, \(v\in\{T,S\}\) a node type, \(D=128\), \(K=4\), \(d_k=32\), and \(G=32\) the edge width. For a history snapshot at \(t'\leq t\), put \(l=t-t'\) and define

\[
\phi(l)=\big[\sin(2\pi l/1440),\ \cos(2\pi l/1440),\ \log(1+l)/\log(43201)\big],
\qquad e_l=W_l\phi(l)+b_l\in\mathbb R^8.
\]

The current snapshot uses \(l=0\). A learned 8-vector distinguishes each node type. Train inputs concatenate the 96 frozen numeric values, service and current-station embeddings of widths 32 and 8, type embedding and elapsed embedding. Station inputs use the 101 frozen numeric values, station code of width 32, zone, weekday and hour embeddings of width 8 each, type and elapsed embeddings. Concatenated widths are 152 and 173. The categorical vocabulary is the training-fitted table with index zero retained for unknown. Candidate run identity, service index and global station index are keys for joining, never additional learned identities. The train service category remains a distinct permitted embedding. [Exact tensor shapes](model_tensor_shapes.md)

\[
z_{v,i,t'}=[x_{v,i,t'};\operatorname{emb}_v(\operatorname{cat}_{i,t'});e_{\rm type}(v);e_l],\qquad
h^0_{v,i,t'}=m_{v,i,t'}\,\operatorname{LN}_v\!\big(\operatorname{GELU}(W_v z_{v,i,t'}+b_v)\big).
\]

Type-specific projections and LayerNorm parameters are shared over snapshots and both branches. Numeric masks already encoded in \(x\) are kept once. Presence is used as a post-bias mask and for alignment. Validity and identity sidecars stay available for checks and joins. Frozen normalization is used unchanged. For each edge instance \(e=(j,r,i)\), \(g_e=\operatorname{GELU}(W^E_r a_e+b^E_r)\in\mathbb R^{32}\) uses exactly the relation's frozen numeric columns. The scheduled step is embedded in the train query. Scheduled steps and occurrence keys remain available on both scheduled relations.

## 2. Sparse Heterogeneous Graph Transformer

Each of the two SHGT layers uses the six typed relations, including both directions of observed and scheduled train–station edges. Topology and interaction edges retain their original direction instances. With \(h_i\) the layer input and \(k\) the head,

\[
q_{ik}=W^Q_{v(i),k}h_i,\quad
k_{ejk}=W^K_{r,k}h_j,\quad v_{ejk}=W^V_{r,k}h_j,\quad
s_{ek}=q_{ik}^{\top}k_{ejk}/\sqrt{32}+(u^E_{r,k})^\top g_e+b_{r,k}.
\]

For each destination and head, let \(\mathcal I_i\) be all available incoming instances across relations and \(s^\star_{ik}=\max_{e\in\mathcal I_i}s_{ek}\). Compute

\[
\alpha_{ek}=\frac{\exp(s_{ek}-s^\star_{ik})}{\sum_{e'\in\mathcal I_i}\exp(s_{e'k}-s^\star_{ik})},
\qquad y_{ik}=\sum_{e=(j,r,i)\in\mathcal I_i}\alpha_{ek}\big(v_{ejk}+W^M_{r,k}g_e\big).
\]

Each \(q,k,v\) and message slice has width 32. Score vectors \(u^E_{r,k}\) have width \(G\), and \(W^M_{r,k}\) has shape \(32\times G\). Concatenate \(y_{ik}\) over heads. Biases belong to \(W^O\), feedforward and LayerNorm. Use

\[
f_i=\mathbf 1_{\mathcal I_i\ne\varnothing}(W^O_v[y_{i1};\ldots;y_{iK}]+b^O_v),\quad
a_i={\rm LN}_{v,1}(h_i+{\rm Drop}(f_i)),\quad
h_i'={\rm LN}_{v,2}\left(a_i+{\rm Drop}\!\left(W_{v,2}{\rm GELU}(W_{v,1}a_i+b_{v,1})+b_{v,2}\right)\right).
\]

The feedforward widths are \(128\to256\to128\), dropout is 0.1 and the final row is masked by presence if padding is used. Empty segments skip softmax and produce a zero message including the output bias. Independent graphs use disjoint destination segments after type-specific batching offsets. Parallel scheduled edges each contribute a score and message, even when their endpoints coincide. Gradients flow through edge scores, values, residual paths and projections. For a singleton segment the softmax weight is constant, so its score gradient is zero and its value gradient remains available. This path uses sparse indices and gives no dense \(N\times N\) tensor. Potential train interactions are schedule-based proxies.

## 3. Gated Dilated TCN and irregular history

Gather strictly earlier snapshots. For an hourly issue, recent history ends one hour earlier. For a nonhourly event issue it ends at the preceding full hour. Daily and weekly windows step backward from the cutoff's floor hour by multiples of 24 and 168 hours. Request up to one extra recent/event position from the loader and trim offsets \(\geq0\) before keeping the most recent requested count. Day and week branches already exclude the anchor hour. History may use earlier splits under their frozen cutoff-local rules. The temporal adapter emits numeric history and presence. Per-position categories are obtained from the same loader snapshots' categorical sidecars and aligned by the same keys. A current category never stands in for a historical category. [Task 6 temporal contract](tensor_input_contract.md)

| Branch | Maximum positions | Grid | Dilations | Receptive positions |
| --- | ---: | --- | --- | ---: |
| Recent | 12 | Hourly | 1, 2, 4 | 15 |
| Daily | 7 | Same grid hour, 24 h apart | 1, 2 | 7 |
| Weekly | 3 | Same grid hour, 168 h apart | 1 | 3 |
| Event | 8 | Indexed event cutoffs | Elapsed-time recurrence | Available prefix, up to 8 |

The three regular branches have distinct weights, shared across node types within each branch. Kernel size is 3. For each branch position \(j\), causal convolution \(c_{L}(h)_j=b+\sum_{a=0}^2 W_a h_{j-aL}\) uses zero left padding. With separate filter and gate weights,

\[
u_j=\tanh(c^{\rm filter}_L(h)_j)\odot\sigma(c^{\rm gate}_L(h)_j),\qquad
h'_j=m_j\,{\rm LN}\left(h_j+{\rm Drop}(u_j)\right).
\]

Masks are reapplied after each biased layer. The recent theoretical receptive field is \(1+(3-1)(1+2+4)=15\) positions. Keep the initial 12-position window with causal zero padding. Compare it with 15 positions in a sensitivity experiment using the same kernel, dilations and cutoff rules. Gaps from inactive runs contribute zero, while presence determines whether a position can be read out. The output is the last present row for the current node, or unavailable when none exists.

Bound each gather by its branch window. For each historical position, match and materialize only train rows whose candidate-run IDs occur in the current graph. Apply the same selection to numeric values, categorical sidecars and masks. Preserve the position grid, masked gaps and actual elapsed offsets. This restriction is equivalent to building the full history union and selecting current rows after encoding because the temporal encoder and branch weighting act independently for each node. Stations align by global station identity. Activation starts with the evidence available for that candidate run. A stale or terminal run is absent at affected positions. If the frozen loader reactivates it, earlier evidence for the same run may contribute through masked gaps. A different run of the same service starts its own history.

For event snapshots, \(s\in\mathbb R^D\) starts at zero. At each present event position, let \(\delta\) be the elapsed minutes since the previous present event for this node. Use \(\delta=0\) at its first present position. The per-channel decay \(r={\rm softplus}(\theta)>0\) is shared across types. Define

\[
s^-=\exp(-r\,\delta/60)\odot s,\quad a=[h^0;s^-;\log(1+\delta/60)],\quad
c=\tanh(W_ca+b_c),\quad z=\sigma(W_za+b_z),\quad
s'={\rm LN}\big(z\odot c+(1-z)\odot s^-\big).
\]

Absent positions emit zero and leave the stored state and last-present time unchanged. Their elapsed time is included in the next decay. The last present state is decayed to the query cutoff using its actual lag. No fixed-interval convolution is applied to events. For each available branch \(b\), score its readout \(u_{ib}\) using \(s_{ib}=w_b^\top u_{ib}+b_b\). Masked softmax sums to one over available branches and assigns zero elsewhere. Let \(T_i=\sum_b\alpha_{ib}u_{ib}\). If all four branches are unavailable, set \(T_i=h^0_{i,t}\) without evaluating a softmax over an empty set. Weekly evidence and present-run coverage are measured in the feasibility report.

A branch is available to a node when at least one selected position has a true presence mask. For each sample and node type, skip the branch projection, temporal encoder and branch scoring when all its presence entries are false. The skipped branch remains unavailable with zero weight and zero contribution. Preserve the current-input fallback for nodes with no available branch. In RSTGCN the weekly train slice is entirely masked and can be skipped, including train feature gathering for those weekly positions. Continue to gather and learn from weekly station history wherever present. The branch parameters remain shared across node types and receive gradients from available station history. Verify equivalence with dropout disabled or with identical dropout masks on the retained rows.

## 4. Fusion and forecast queries

For current spatial output \(S_i\), form \(\gamma_i=\sigma(W_v[S_i;T_i]+b_v)\) and
\(F_i={\rm LN}_v(\gamma_i\odot S_i+(1-\gamma_i)\odot T_i)\).
The gate is a type-specific \(256\to128\) affine map. Both branches have direct derivatives weighted by \(\gamma_i\) or \(1-\gamma_i\) plus gate derivatives. Initialize the gate bias at zero and monitor saturation and gradient norms during future experiments.

For each hierarchical direction independently, form coverage from the observed and scheduled edges in that direction. For bottom-up these are \(\texttt{latest_observed_at}\) and \(\texttt{scheduled_to_visit}\). For top-down use \(\texttt{observed_train}\) and \(\texttt{scheduled_train}\). Let \(d'\) index the direction. The attention width is 64, the value width is 128, and the direction-specific source and destination maps are shared over its two relations. Edge maps, value maps and scalar biases are relation-specific:

\[
\ell_e=w_{d'}^\top\tanh(A_{d'}F_j+B_{d'}F_i+C_r g_e)+b_r,\qquad
M_i=\sum_{e=(j,r,i)}{\rm softmax}_{e'\to i}(\ell_e)\,V_rF_j.
\]

\[
\tilde F_i={\rm LN}_{v(i)}\big(F_i+\sigma(W^G_{v(i)}[F_i;M_i]+b^G_{v(i)})\odot M_i\big).
\]

If a destination has no incoming instances in this direction, set \(M_i=0\) and return \(F_i\) directly. Both directions read the same original \(F\) and write their target type simultaneously. Fusion uses only cutoff-known relations and their attributes. Realized membership, availability, actual arrival/departure, realized lead and dwell, labels and target quality flags are accessible only in evaluation or loss sidecars. SHGT supplies general sparse relational updates before temporal fusion. This later block exchanges already fused states only across types, with direction-specific attention and adaptive residuals. A6–A8 remove one or both exchanges while keeping SHGT and the temporal pathway.

For a train query \(q\), gather \(\tilde F_T\) at the candidate-run local index and \(\tilde F_S\) at the target station local index. Join the forward scheduled edge by local source, local destination, \(\texttt{target_schedule_row}=\texttt{scheduled_visit_id}\) and step. The matching edge's 12 frozen attributes and the 8-dimensional learned stop-step embedding complete the \(276\)-vector input. Join a unique occurrence, preserving distinct queries when a route returns to the same station. A station query is the station representation plus an independent 8-dimensional hour-horizon embedding, width \(136\). Each query MLP has two biased affine layers, \(276\to128\to128\) or \(136\to128\to128\), with GELU and dropout after the first affine layer. Horizons are 1–3 next scheduled stop occurrences for trains and individual half-open intervals \([t+60(h-1),t+60h)\) for stations. The station interval requires the entire interval in the query split during supervision. Station issue grids depend on cutoff, station IDs and horizons. Target availability determines scoring only. Raw query dwell and candidate scheduled time are retained alongside the normalized edge for timing arithmetic.

## 5. Probabilistic heads

### Arrival and station delay

Arrival and station query vectors feed separate \(128\to3\) affine heads. With raw outputs \((a,b,c)\), use \(p=\sigma(12\tanh(a/12))\), \(\mu=3.5+5.5\tanh(b/5.5)\), \(\sigma_+=0.15+1.35\sigma(c)\). The positive component is a log-normal on minutes \(X_+ \sim {\rm LN}(\mu,\sigma_+^2)\). In the mixture \(X\), \(\Pr(X=0)=p\) and \(X=X_+\) with probability \(1-p\). Use \(\log p\) and \(\log(1-p)\) from paired log-sigmoids. Valid delays, including the frozen maximum 4,336 minutes, remain in the objective.

Let \(z(x)=(\log x-\mu)/\sigma_+\) for \(x>0\) and \(F_+(x)=\Phi(z(x))\), extending \(F_+=0\) on \(x\leq0\). The train observation model uses \(Y=\lfloor X+0.5\rfloor\) for the reported minute integer. It models the observed reporting scale and its atom without asserting the source's actual zero-rounding rule:

\[
\begin{aligned}
\log P(Y=0)&=\operatorname{logaddexp}\big(\log p,\ \log(1-p)+\log\Phi(z(0.5))\big),\\
\log P(Y=y>0)&=\log(1-p)+\log\!\left(\Phi(z(y+0.5))-\Phi(z(y-0.5))\right).
\end{aligned}
\]

Use log-CDF difference on the left or a crossing interval and log-survival difference on the right, where \(\log S(z)=\log\Phi(-z)\). Compute \(\log(\exp A-\exp B)=A+\log(-\operatorname{expm1}(B-A))\) for \(A>B\). Select stable branches before evaluating differences. Use FP32 or greater for kernels, including when future mixed precision is used elsewhere. Negative labels are outside this released target support and require an explicit future observation model if independently verified.

Test the production likelihood kernels for finite values and finite backward gradients at and near the permitted parameter extremes. Exercise the zero atom and the first positive minute, bins near the severe threshold, narrow bins in both tails, and valid extreme labels up to 4,336 minutes. Check the stable log-CDF and log-survival differences against a higher-precision reference. Cover masked inputs and rerun the checks for every device and precision intended for training.

Station observations remain fractional means in minutes. Relative to a zero atom plus Lebesgue measure on \((0,\infty)\), log-likelihood is \(\log p\) at zero and \(\log(1-p)-\log y-\log\sigma_+-\tfrac12\log(2\pi)-\tfrac12 z(y)^2\) at positive \(y\). Gather valid targets before taking any log. A station head describes delay conditional on a nonempty eligible station-hour, since the release masks hours without observations. The model has no separate train-count or target-availability head.

For either mixture use \(b_+=\exp(\mu+\sigma_+^2/2)\). The analytic latent mean and variance are

\[
m=(1-p)b_+,\qquad v=(1-p)b_+^2\{\operatorname{expm1}(\sigma_+^2)+p\}.
\]

This variance equals \(E[X^2]-m^2\) without subtraction of nearly equal large moments. The latent generalized quantile \(q(u)\) is zero for \(u\le p\), otherwise \(\exp[\mu+\sigma_+\Phi^{-1}((u-p)/(1-p))]\) for \(0<u<1\). Preserve the mass at zero. Train reported-scale quantiles use the smallest nonnegative integer \(k\) with \(F_X(k+0.5)\ge u\), equivalently \(\max(0,\lceil q(u)-0.5\rceil)\) with a CDF boundary check. Use the reported distribution \(Y\) to score train NLL, CRPS and held-out coverage and width of its nominal 90% interval at quantiles 0.05 and 0.95. Label any separately reported latent intervals and moments as summaries of \(X\), whose positive component is continuous. Station coverage and width use the 0.05 and 0.95 quantiles of the station head's zero-inflated continuous forecast.

Label point metrics by the statistic and scale they use, including the analytic latent mean used for model selection and the reported-scale median. If reported-scale train moments are needed, \(E[Y]=\sum_{k\ge1}\Pr(Y\ge k)\) and \(E[Y^2]=\sum_{k\ge1}(2k-1)\Pr(Y\ge k)\). They can be approximated offline by deterministic summation with residual tail bounds from the corresponding truncated log-normal moments. The hierarchy uses analytic latent train moments for tractable per-step supervision and reports the rounding approximation. This affects the mean by at most half a minute per visit and can affect variance.

### Departure and severe delay

The departure head permanently owns the unified dwell calculation. In RSTGCN reported-delay mode it adds the deterministic zero dwell residual and reuses the arrival distribution. A future verified dataset can activate the conditional dwell estimator within the same interface. The specification covers dated and relative timing, supervision masks, signed departures and joint uncertainty. [Unified dwell specification](unified_dwell_specification.md)

The severe head has a separate \(128\to1\) affine logit \(g\) and probability \(\sigma(g)\). The target is the frozen \(\mathbf1[Y\ge60]\). Its distribution-derived counterpart is
\(p_{\rm sev}^{\rm arr}=(1-p)\bar\Phi(z(59.5))\).
The half-minute threshold follows the observation model. Train the explicit head with BCE-with-logits and add \((\sigma(g)-p_{\rm sev}^{\rm arr})^2\) on the same valid rows, with gradients through both predictions. For a positive latent threshold \(d\) use \((1-p)\bar\Phi(z(d))\). Strict exceedance at zero is \(1-p\), and an inclusive threshold at zero has probability one.

## 6. Probability-aware hierarchical consistency

Use actual-hour complete groups only in the primary objective. Require a valid station target, positive full count, exact equality of matched unique visits and full count, and verified one-to-one membership with valid compatible train queries from the same cutoff and split. Skip partial, unmatched, empty and invalid groups. For a realized eligible group of \(n\) train visits,

\[
\bar m=\frac{\sum_j m_j}{n},\qquad
v_{\rm agg}=\frac{(1-\rho)\sum_j v_j+\rho(\sum_j\sqrt{v_j})^2}{n^2}.
\]

The covariance model is \(\operatorname{diag}(\sqrt v)((1-\rho)I+\rho\mathbf1\mathbf1^\top)\operatorname{diag}(\sqrt v)\). For \(0\le\rho\le1\) it is PSD since both summands are PSD. The reference \(\rho=0.1\) is a sensitivity setting. \(n=1\) returns its input variance for every \(\rho\). A future estimate can use forward-chaining out-of-fold training residuals standardized by their forecast scales and checked for calibration on training folds. In each complete multi-visit group, average the products over distinct standardized residual pairs. The sum of pair products is \(((\sum_j e_j)^2-\sum_j e_j^2)/2\), so it does not require dense pairs. Pool by underlying station-hour to reduce repeated-issue weight, check support and blockwise stability, then shrink towards the sensitivity value and constrain the estimate to \([0,1]\). Retain the sensitivity grid if multi-visit support or residual calibration is inadequate. The train-to-station aggregation weights physical visits equally inside a cohort.

\[
\ell_H=\operatorname{Huber}_1\!\left(
\frac{m_S-\bar m}{\sqrt{\operatorname{sg}(v_S+v_{\rm agg})+\epsilon}}\right)
+0.1\operatorname{Huber}_1\!\left(\log(v_S+\epsilon)-\log(v_{\rm agg}+\epsilon)\right),
\qquad\epsilon=1\ {\rm minute}^2.
\]

\(\operatorname{Huber}_1(z)=z^2/2\) for \(|z|\le1\) and \(|z|-1/2\) otherwise. Stop-gradient in the mean denominator prevents its variance term from directly learning to inflate the divisor. The separate log-variance penalty supplies uncertainty gradients. This denominator is a scale, not an estimate of the variance of a discrepancy between dependent forecasts. Use log-domain safeguards and nonnegative variances. Averages of marginal quantiles have no role in the loss.

Membership depends on realized arrivals. A train forecast gives a visit marginal at issuance, generally distinct from its distribution conditional on arriving in the specific hour. The station forecast describes the random realized cohort, conditional on positive supported count. Even full agreement with the released cohort cannot make these predictive distributions equivalent. This is a masked auxiliary regularizer. Monitor hierarchy loss and gradient magnitudes by horizon, report complete coverage and separate singleton from multi-train results. Compare individual task performance with and without the regularizer and use the scheduled-hour view as a separate sensitivity to realized cohort selection. [Diagnostics protocol](experimental_protocol.md#hierarchical-consistency-diagnostics)

## 7. Training objective and review

\[
L=1.0L_A+1.0L_S+0.0L_D+0.5L_C+\lambda_H(e)L_H+0.05L_P.
\]

Each task is reduced over valid rows using the training-only weights in the experimental protocol. Empty selections contribute zero with zero gradient. Warm-up of \(\lambda_H\) is zero for epochs 1–3, then 0.02, 0.04, 0.06, 0.08 and 0.1 at epochs 4–8, staying at 0.1 thereafter. A future verified adaptive dwell dataset can activate \(L_D\) on independent pairs without changing the prediction interface. [Experimental protocol](experimental_protocol.md) · [Initial training configuration](../../configs/training_initial.yaml)

The proposed contributions are the dynamic heterogeneous railway representation, edge-conditioned sparse spatial attention with multiscale causal history, adaptive bidirectional hierarchy, probability-aware cohort regularization, joint probabilistic tasks, extensible dwell estimation and the integrated railway application. Attention, gated dilated convolution, mixture distributions and the dwell timing identity are established mathematical techniques. Their proposed use in this design is an architectural or engineering contribution. A targeted literature comparison and controlled experiments are required to establish novelty or predictive superiority.

The Passenger Panel retains train and station delay, ETA/ETD, uncertainty, connection risk, alternative suggestions, attribution and delay propagation analysis. Connection success is a joint event: for scheduled times \(S^A,S^D\), incoming arrival delay \(D_A\), outgoing departure delay \(D_D\), and transfer requirement \(\tau\), estimate \(\Pr(S^D+D_D-S^A-D_A\ge\tau)\) using paired scenarios or state a dependence assumption and sensitivity. The miss probability is its complement. A marginal interval alone cannot identify this probability. Only cutoff-supported schedules can produce labeled candidate ETAs and ETDs. The Admin Panel retains monitoring, alerts, animated historical reconstruction, what-if disruptions, intervention analysis and rescheduling suggestions. Playback uses screened retrospective candidate events. Future simulated dwell can reuse the same arithmetic. Forecasts, simulated outcomes and observations need separate provenance. Intervention constraints and operational validation await later phases.

The consolidated evidence covers dimensions, counts, executable checks, resource estimates and remaining gates. [Tensor shapes](model_tensor_shapes.md) · [Feasibility and review evidence](complexity_and_feasibility.md) · [Machine-readable evidence](mathematical_design.json)
