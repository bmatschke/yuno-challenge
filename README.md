# Expected approvals for Meridian Mercado

**Request changes on the queued PR.** Its AUC of 1.000 comes from a provider response that identifies the label exactly. A pre-dispatch request cannot supply it.

**Shadow the replacement model and change when the service counts outcomes.** On 3,296 held-out Meridian cell-windows, the replacement reduced mean absolute error from 0.422 to 0.380 approvals versus a historical cell rate. Timing had a larger effect on paging. The same PIX attempts triggered 44 flags at window close and three after 20 minutes, with scores and threshold held fixed. Meridian’s actual paging rule and incident history were unavailable.

## Reproduce

Use Python 3.10–3.13 (tested with 3.13.15). Place the supplied `transactions.csv` in this directory. Its SHA-256 is `0014eccc05dd6e33544c38e4528c710bd39a2c5387c3fbeaad549d6ed2119fb6`. The original PR is included for comparison.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py transactions.csv
python audit.py transactions.csv
```

`run.py` writes the fitted pipeline to `results/approval_model.joblib` and CSVs with metrics, reliability bands, cell totals and individual window replays for all three models. `audit.py` reproduces the data checks, runs the submitted PR in a temporary directory, removes its suspect features one at a time and prints Nova’s routing comparison. To score new requests, load the artifact with joblib and call `approvals.score(model, requests)` with the columns in `approvals.REQUEST`. The extract and generated outputs stay local.

## ML Reasoning

### R1. Build the model

We fit a logistic regression to estimate each attempt’s probability of approval. It uses one-hot encoding for categories and L2 regularization to limit how much weight the model gives to sparse categories such as individual BINs.

#### Which attempts count as approvals?

Score each real attempt after routing and before dispatch. Count approvals in the five-minute UTC window when the attempt was created, keyed by merchant, country, method and provider.

- **Rows and scope.** From 67,769 rows, remove 337 exact duplicates and 500 test attempts to obtain 66,932 real attempts. All tests were $1 approvals for one Kubo payer. The loader checks uniqueness by attempt ID and by payment plus attempt number. Pool the three merchants to learn shared effects and report Meridian separately. Meridian has 14,961 BR attempts, 7,616 MX and zero CO. This extract cannot validate Meridian Colombia.
- **Retries.** Keep each real attempt once. Among resolved attempts, first, second and third attempts approved at 68.2%, 39.0% and 22.2%. Collapsing to the final payment outcome would hide failures seen by the service. Use `payment_id` to audit split overlap.
- **Label.** `APPROVED` is 1. `DECLINED` and `ERROR` are 0 because neither produced an approval, including the 1,180 real errors. `PENDING` has an unknown final label. There are 160 pending cards, some dating back to August 3, and 114 pending vouchers, all created in the last three days. The fit estimates approval from resolved, mature attempts. Selective non-resolution can bias it.
- **Outcome timing.** Use `updated_at` as the time the terminal status became visible, an assumption to verify against status events. Before validation, the maximum observed terminal delays from creation were 30 seconds for CARD, 19m59s for PIX and 72h for OXXO. Compare complete creation windows after close plus 1 minute, 20 minutes and 72 hours, respectively. Require the whole cohort to have aged, even when an individual outcome is already known. Among 161 immature vouchers at the extract boundary, 47 already approved and 114 were pending. Keeping only those early resolved vouchers would report 100% approval. Mature vouchers approved 2,250 of 4,120 (54.6%).
- **Missing outcomes in the replay.** A due window with any unknown outcome goes to a completion monitor. Exclude that entire window from exact count comparisons. Out of 11,102 real test attempts, 10,933 were due at the conservative snapshot cutoff of Oct 26 00:00 UTC. Of these, 56 pending cards affected 56 windows containing 67 attempts. The remaining 10,866 attempts form the primary test. Including incomplete due windows, total approvals lie between 7,073 and 7,129 against 7,113.64 expected. For Meridian the bounds are 2,515–2,531 against 2,502.47 expected. Even the lower bound exceeds Meridian’s forecast.

#### What the scorer can know

##### The 14 CSV columns used for prediction

The fitted model takes these 14 columns as inputs during both training and pre-dispatch scoring. The right column shows how the model represents them. The input list is defined in [approvals.py](approvals.py) as `REQUEST`.

| CSV columns used | How the model uses them and why |
|---|---|
| `merchant_id`, `country`, `payment_method`, `provider` | Known after routing. Use all four plus country × method × provider. In the initial fit, merchant rates range from 58.1% to 68.1%. CARD, PIX and OXXO rates are 61.7%, 89.3% and 53.8%. Provider effects describe the traffic actually routed there. |
| `bin6`, `card_brand`, `card_type`, `issuer_country` | Encode BIN as a string, brand and type as categories, and issuer location as domestic/foreign. All four are present on every initial-fit card and structurally absent on PIX/OXXO. Domestic cards approved at 67.0% versus 36.0% for foreign cards. Including BIN (450 real values) lowered validation count RMSE. |
| `amount_usd`, `installments`, `attempt_number`, `created_at` | Use request-time log USD amount with a separate card slope, installment and attempt categories, and six-hour UTC blocks. Initial-fit approval falls from 73.4% in the cheapest quartile to 56.4% in the most expensive. Single-installment attempts approved at 64.8% versus 59.8% for 12 installments. The 00–06 UTC block approved at 60.8% versus 65.4% in 12–18 UTC. Avoid absolute date as a fitted trend. |
| `payer_attempts_7d`, `payer_fail_share_7d` | Reconstructed both for all 67,432 unique attempts. Count the payer’s creations in the inclusive interval from seven days before scoring to one hour before scoring. Compute fail share only from those with a terminal outcome by that one-hour cutoff. Counts match exactly and shares match CSV rounding. Use log count, a missing-share indicator and a neutral fill of 0.5. In 322 rows with positive history the fail share is still unknown. |

##### The 11 CSV columns excluded from prediction

| CSV columns excluded | Other uses or reason for exclusion |
|---|---|
| `transaction_id`, `payment_id`, `payer_id`, `is_test`, `currency` | IDs serve deduplication, retry grouping and history lookup. Direct payer identity adds a memorization path, with 3,923 payers observed just once. Test status is an eligibility filter. Currency maps one-to-one to country here and amount is supplied in USD. |
| `is_3ds` | Omit until the event contract confirms this is the flag requested before dispatch. The initial fit has 10,840 true flags, all on cards. The extract gives no timestamp distinguishing a request from authentication completed downstream. |
| `status`, `updated_at`, `response_code`, `provider_latency_ms`, `payer_lifetime_approvals` | Use status and update time only to construct or audit outcomes. The response and latency arrive after dispatch. The lifetime count equals the payer’s **whole-extract** approvals on all 67,432 rows. For every singleton payer it gives away that attempt’s label. |

### R2. Evaluate the model in five-minute alert windows

#### Forward replay and calibration

Fit on Aug 3–Sep 27 (44,262 attempts), select on Sep 28–Oct 11 (11,061), refit on the first ten weeks (55,534) and freeze for Oct 12–25. All boundaries are UTC. Each cohort must be due by its split cutoff. A one-hour gap before validation and test exceeds the longest retry chain (57m28s). The run verifies zero shared payment IDs across fit/evaluation boundaries. Returning payers can recur as in production.

We tried three regularization strengths with and without BIN. Validation count RMSE selected `C=0.03` with BIN (0.4624, versus 0.4656 at the same strength without BIN). An unseen provider receives the learned merchant, country, method and attempt effects. Its unseen provider and route coefficients contribute zero. ORBITPAY first appeared on Oct 12. On its 699 complete test attempts the model expected 423.2 approvals and observed 407, a reason to shadow cold routes.

Both baselines use only final-fit labels. **Global** predicts the historical mean. **Cell** estimates each historical cell rate with 20 pseudo-attempts at the corresponding merchant/country/method rate and uses the global rate if the parent is unseen. For every nonempty test window, sum raw probabilities to get expected count E and sum labels to get observed count O. MAE and RMSE weight each window once. Bias is 100 × Σ(E−O) / Σ(attempts), in percentage points.

| Scope | Predictor | Expected | Observed | Bias (pp) | Count MAE | Count RMSE | Row Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Meridian, 3,296 windows | Global | 2,359.7 | 2,513 | −4.21 | 0.459 | 0.494 | 0.216 |
| | Cell | 2,482.5 | 2,513 | −0.84 | 0.422 | 0.477 | 0.203 |
| | Logistic | 2,491.6 | 2,513 | −0.59 | **0.380** | **0.452** | **0.182** |
| All, 9,902 windows | Global | 7,042.1 | 7,067 | −0.23 | 0.469 | 0.502 | 0.227 |
| | Cell | 7,047.1 | 7,067 | −0.18 | 0.445 | 0.489 | 0.218 |
| | Logistic | 7,074.2 | 7,067 | +0.07 | **0.398** | **0.460** | **0.194** |

Meridian’s MAE improvement over Cell was 0.043 approvals per window (95% interval 0.039–0.047, paired bootstrap of 14 UTC days). This quantifies variation within the observed routing regime.

**Meridian reliability.** Group each window by its predicted approval rate E/n. Within each band divide total expected and observed approvals by total attempts.

| Predicted window rate | Windows | Attempts | Predicted | Observed |
|---|---:|---:|---:|---:|
| 0–40% | 253 | 269 | 29.2% | 33.8% |
| 40–60% | 630 | 712 | 51.9% | 48.9% |
| 60–80% | 1,459 | 1,638 | 70.4% | 71.6% |
| 80–100% | 954 | 1,022 | 87.1% | 88.3% |

The overall Meridian bias hides overprediction on MX CARD/LUMEN (+2.98 pp) and underprediction on BR CARD/PAYNOVA (−1.81 pp). Nova MX OXXO is another weak slice (94.3 expected, 109 observed on 186 attempts). The generated cell and reliability CSVs include all slices and baselines.

#### What would have paged Priya?

Flag when the probability of O or fewer approvals is at most 5%, using the exact Poisson-binomial lower tail. This illustrative rule assumes conditionally independent attempts. Retries and shared providers can correlate outcomes. Each row below compares the same complete held-out Meridian windows at two observation times.

| Method | Attempts | Expected | Visible approvals at close | Approvals when due | Flags at close | Flags when due |
|---|---:|---:|---:|---:|---:|---:|
| CARD | 2,800 | 1,802.1 | 1,818 | 1,818 | 2 | 2 |
| PIX | 642 | 574.1 | 60 | 580 | 44 | 3 |
| OXXO | 199 | 115.4 | 0 | 115 | 0 | 0 |

After waiting for outcomes, Logistic flagged 5/3,296 Meridian windows (0.15%) and Cell flagged 3/3,296 (0.09%). The 95th percentile of E−O also rose from 0.71 to 0.79 approvals. Better average count estimates alone would not justify switching paging on. Under the model’s healthy, independent-attempt assumption, the expected number of 5% flags was 2.06 for Logistic. The true false-page rate needs incident adjudication.

**Sparse windows limit detection.** In 2,976 of 3,296 Meridian windows there was only one attempt. With a 1% threshold the model flagged one window. Even forcing *every attempt* to fail could trigger that rule in only 31 windows (0.94%). A quiet pager on this extract can miss a complete outage. Evaluate accumulated evidence across adjacent windows against an explicit detection-delay budget.

<a name="review-of-the-queued-pr"></a>

### R3. Review of pipeline_pr.py

**Request changes.** The findings below are ranked by impact. [Original PR](pipeline_pr.py) · [Reproducible demonstrations](audit.py)

| Rank | Severity / merge | Finding and verification |
|---|---|---|
| 1 | Critical · blocker | **Post-response leakage** (19, 33). `response_code == "00"` identifies all 43,723 approvals and zero other outcomes among unique attempts. Median card error latency is 30,000 ms versus 446 ms for approvals. The original PR actually scores **1.000 AUC and accuracy**. On its own split, omitting the code flag drops AUC to 0.743, then omitting latency drops it to 0.724. Calling its scorer pre-dispatch raises a missing-latency error. |
| 2 | Critical · blocker | **Encoding and scaling change with the batch** (32–37, 43, 50, 55). The PR fits encoders and mean amount before splitting, saves only the estimator, and fits transforms again on each scoring call. The same PAYNOVA attempt has provider code 2 and relative amount 3.128 in the training file, then 0 and 1.000 alone. Passing frozen PR encoders instead raises an unseen-label exception on ORBITPAY. Persist the entire transform with an explicit unknown-category path and check singleton/batch parity. |
| 3 | High · blocker | **Unsupported population and wrong denominator** (24–25). Complete-case filtering retains 17,039/67,769 rows, all CARD. Missing card fields remove every PIX and OXXO attempt. Missing history removes cold payers. The retained rows still include 503 test rows, 99 duplicate attempt IDs beyond their first occurrence, and 49 pending outcomes silently labeled zero. Restoring non-card rows also requires a voucher maturity policy. |
| 4 | High · blocker | **Future and related attempts enter evaluation** (43–44). Training reaches Oct 25 while evaluation starts Aug 3. Across the split, 672 payment IDs and 31 identical attempt IDs appear on both sides. ORBITPAY contributes 187 training rows and 52 test rows in the PR despite arriving only in the final fortnight. Use forward, label-mature splits and verify payment disjointness. |
| 5 | High · blocker | **No test of the quantity driving pages** (47–49). AUC measures ranking and accuracy thresholds individual rows. Both omit expected counts, calibration, late observations and alert burden. The 44-to-3 PIX replay above shows the operational cost even with fixed probabilities. |
| 6 | Medium · follow-up | **Arbitrary category order and missing context** (18–19, 35–37). Integer codes impose artificial ordered splits on nominal BINs and providers. Merchant and issuer country are absent despite the rate differences above. Compare nominal encodings and feature additions on forward validation after fixing the blockers. |

<a name="nova-travels-routing-request"></a>

### S1. A written answer to m_nova

Hi Nova team,

**We recommend keeping both providers for your Mexican card payments.** You’re right that PAYNOVA approved more of the attempts it received. Looking at attempts with a known outcome, PAYNOVA approved 2,955 of 4,623 (63.9%), while LUMEN approved 941 of 1,712 (55.0%).

The routing history helps explain that gap. Of the attempts sent to LUMEN, 74.1% used a foreign-issued or prepaid card. At PAYNOVA that share was just 4.2%. Take the largest group in your business, Mexican-issued cards that aren’t prepaid. LUMEN approved about 78 out of every 100 attempts in that group, and PAYNOVA approved 65. Moving all of those payments to PAYNOVA could cost you bookings.

When we give both providers the same mix of Mexican-issued and foreign-issued cards, also accounting for which cards are prepaid, the estimated rates are **58.3% for PAYNOVA and 70.6% for LUMEN**. The router may also have used information we can’t see in this extract. A small trial would tell us which provider actually helps more of your customers complete a booking.

We’d start with a small share of new payments that either provider can handle. Within each card group, we’d send the first attempt to a provider at random and keep the retry rules the same. Together we’d agree up front on how many payments to test, what gain in completed bookings would justify a change, and acceptable limits for fees, response times, timeouts and chargebacks. We’d stop early if customers were being harmed. If one provider delivers a clear gain within those limits, we’d gradually move more of that group’s payments to it and keep the other available as a backup.

#### Figures behind the recommendation

| Issuer / type | PAYNOVA attempts | PAYNOVA approval | LUMEN attempts | LUMEN approval |
|---|---:|---:|---:|---:|
| Domestic, non-prepaid | 4,429 | 65.2% | 443 | 77.7% |
| Domestic, prepaid | 54 | 61.1% | 355 | 62.8% |
| Foreign, non-prepaid | 131 | 25.2% | 857 | 42.1% |
| Foreign, prepaid | 9 | 33.3% | 57 | 22.8% |

The adjusted difference (PAYNOVA minus LUMEN) is −12.2 percentage points. Resampling whole payments gives a 95% interval from −16.1 to −8.3 points, covering sampling uncertainty only. Using first attempts alone gives adjusted rates of 62.2% and 73.7%, respectively. The foreign prepaid comparison rests on just nine PAYNOVA attempts.

For the trial, record each payment’s original assignment and its assignment probability. Compare first-attempt approvals and final paid bookings by that original assignment, including payments that later retry. Expand a segment only when the lower confidence bound clears the agreed minimum gain and the cost, reliability and fraud limits hold.

<a name="production-plan-and-next-evidence"></a>

### S2. A short production plan.

1. **Ship to shadow.** Version the request schema, history cutoff, transforms, categories, coefficients, model artifact and maturity policy together. Filter test traffic and verify request-time USD conversion. At dispatch record the score, model version, cell, event time and attempt ID. Replay online payloads offline and compare features and scores for cold routes, new BINs, missing history and mixed batches. The local run checks serialization and singleton/batch parity. Verify the history service’s event-time cutoff and lookback at startup.
2. **Every five minutes**, deduplicate by attempt ID, sum the stored scores per cell-window, join status events as of that call and reconcile counts when each method is due. Process a due window on the first tick after its deadline. Persist window state so retries of the job cannot send duplicate pages. Track late events, pending age and feed completeness separately so a stuck provider cannot quietly suppress alerts. Keep encoders, coefficients, baselines and thresholds frozen between versioned releases.
3. **Gate paging with Priya.** Join shadow flags to incident tickets and provider timelines. Measure false pages per merchant-week, confirmed incident recall and time to detection, with low-volume cells broken out. Compare five-minute thresholds and multi-window rules against agreed on-call and detection budgets on a later period. Until then keep the merchant-facing pager on its existing approved policy and use a rollback switch for any canary.
4. **With more time**, run rolling-origin tests across more provider launches and verified incidents. Model extra variation from correlated failures, check subgroup calibration and monitor volume mix, novel categories, missing history, outcome lag, observed-minus-expected counts and alert rate. Investigate persistent card pendings and obtain representative Meridian CO traffic. If immediate PIX or voucher monitoring is required, fit the probability of an approval *by the observation time* or monitor a separate immediate signal such as voucher issuance.
