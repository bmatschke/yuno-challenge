# Expected approvals for Meridian Mercado

**Request changes on the queued PR.** It scores 1.000 AUC because a provider response identifies the outcome. That response arrives after the service needs its prediction.

**Run the replacement on live traffic in shadow before enabling pages.** On Meridian’s held-out traffic it reduced mean absolute error from 0.422 to 0.380 approvals per five-minute window. Only 60 of 580 PIX approvals were visible at window close. The same scores triggered 44 flags at close and three after 20 minutes under an illustrative paging rule.

[Model and data](#r1-build-the-model) · [Alert evaluation](#r2-evaluate-the-model-in-five-minute-alert-windows) · [PR review](#r3-review-of-pipeline_prpy) · [Answer to Nova](#s1-a-written-answer-to-m_nova) · [Production plan](#s2-a-short-production-plan) · [Reproduce](#reproduce)

## ML Reasoning

### R1. Build the model

After routing selects a provider and before dispatch, the model predicts the probability that this attempt will be approved. It uses logistic regression with one-hot categories. L2 regularization limits the influence of rare BINs.

#### Which attempts count as approvals?

- **Traffic.** From 67,769 rows, remove 337 exact duplicates and 500 test attempts. Every test was a successful $1 payment by one Kubo payer. The remaining 66,932 attempts are unique by attempt ID and by payment plus attempt number. Train across merchants and evaluate Meridian separately. Its 14,961 BR and 7,616 MX attempts support those two markets. CO has no Meridian observations.
- **Retries.** Keep each attempt. Among resolved attempts, approval falls from 68.2% on the first try to 39.0% on the second and 22.2% on the third. A payment-level success label would hide earlier failures.
- **Target.** `APPROVED` counts as one approval. `DECLINED` and `ERROR` count as zero, including 1,180 real errors. `PENDING` is unknown and excluded from training. The 160 pending cards include attempts from August. Selective non-resolution can bias a model trained on known outcomes.
- **When labels are ready.** We treat `updated_at` as the time a terminal status became visible. Before validation, the longest observed delays from creation were 30 seconds for CARD, 19m59s for PIX and 72 hours for OXXO. We wait 1 minute, 20 minutes and 72 hours respectively **after the creation window closes**. This applies even to early successes. At the snapshot boundary, 47 vouchers in immature windows had approved and 114 were pending. Taking only the known outcomes would yield 100% approval, versus 54.6% across mature vouchers.

#### What the scorer can know

##### The 14 CSV columns used for prediction

| Request columns | How and why they enter the model |
|---|---|
| `merchant_id`, `country`, `payment_method`, `provider` | Use the chosen route, including country × method × provider. Initial training approval rates ranged from 58.1% to 68.1% across merchants and from 53.8% for OXXO to 89.3% for PIX. |
| `bin6`, `card_brand`, `card_type`, `issuer_country` | Encode BIN as a string, brand and type as categories, and issuer as domestic or foreign for cards. All four fields were present on every training card and absent on PIX/OXXO. Domestic cards approved at 67.0% versus 36.0% for foreign cards. Prepaid cards approved at 48.4% versus 64.2% for credit cards. |
| `amount_usd`, `installments`, `attempt_number`, `created_at` | Use log amount with a separate card slope, installment and attempt categories, and six-hour UTC blocks. Approval was 73.4% in the cheapest amount quartile and 56.4% in the most expensive. It also varied by installments (64.8% for one, 59.8% for twelve) and time (60.8% at 00–06 UTC, 65.4% at 12–18 UTC). |
| `payer_attempts_7d`, `payer_fail_share_7d` | Count prior attempts from seven days before creation through one hour before creation. Calculate fail share using outcomes known by that cutoff. Reconstructing both fields matched all 67,432 unique rows to CSV precision. Use log count and a missing-share indicator with a 0.5 fill. In 322 rows with positive history the share was still unknown. |

##### The 11 CSV columns excluded from prediction

| Columns | Role or reason for exclusion |
|---|---|
| `transaction_id`, `payment_id`, `payer_id` | Used for deduplication, retry grouping and history lookup. Direct payer identity invites memorization. The extract contains 3,923 single-attempt payers. |
| `is_test`, `currency`, `is_3ds` | Test status filters rows. Currency maps one-to-one to country and the request supplies a USD amount. The 10,840 positive 3DS flags in the initial fit lack a timestamp distinguishing an authentication request from its completion. Exclude the flag until its timing is confirmed. |
| `status`, `updated_at` | Construct the label and check its availability. |
| `response_code`, `provider_latency_ms` | Both arrive after dispatch. The response code alone reproduces the approval label. |
| `payer_lifetime_approvals` | Equals each payer’s total approvals across the **whole extract** on every unique row. For all 3,923 single-attempt payers it directly reveals the label. |

### R2. Evaluate the model in five-minute alert windows

#### Forward replay and calibration

| Stage | Attempt creation dates (UTC) | Eligible attempts | Use |
|---|---|---:|---|
| Train | Aug 3–Sep 27 | 44,262 | Fit six candidates |
| Validate | Sep 28–Oct 11 | 11,061 | Select regularization and whether to use BIN by window count RMSE |
| Refit | Aug 3–Oct 11 | 55,534 | Fit the selected model and both baselines, then freeze them |
| Test | Oct 12–25 | 10,866 | Replay future traffic once |

Each split uses only labels mature by its cutoff. A one-hour gap before validation and test exceeds the longest retry chain (57m28s). The run checks that payment IDs never cross an evaluation boundary. Validation selected `C=0.03` with BIN (RMSE 0.4624, versus 0.4656 without BIN at the same strength).

Of 11,102 real test attempts, 10,933 were due by Oct 26 00:00 UTC. The 56 windows with unknown outcomes accounted for 67 attempts. We excluded those whole windows from exact comparisons. Across **all due Meridian windows**, even assigning each unknown either outcome gives 2,515–2,531 approvals against 2,502.5 expected.

**Count accuracy.** For each five-minute UTC window and merchant/country/method/provider cell, sum the probabilities and compare with actual approvals. MAE weights each nonempty window equally. RMSE penalizes large misses more heavily. Both baselines use past data. Global uses the overall approval rate. Historical cell smooths its rate with 20 pseudo-attempts at the merchant/country/method rate, with a global fallback.

| Held-out traffic | Predictor | Expected | Observed | Count MAE | Count RMSE |
|---|---|---:|---:|---:|---:|
| Meridian · 3,296 windows | Global | 2,359.7 | 2,513 | 0.459 | 0.494 |
| | Historical cell | 2,482.5 | 2,513 | 0.422 | 0.477 |
| | Model | 2,491.6 | 2,513 | **0.380** | **0.452** |
| All merchants · 9,902 windows | Global | 7,042.1 | 7,067 | 0.469 | 0.502 |
| | Historical cell | 7,047.1 | 7,067 | 0.445 | 0.489 |
| | Model | 7,074.2 | 7,067 | **0.398** | **0.460** |

On Meridian, the model reduced MAE by 0.043 approvals per window (95% interval 0.039–0.047, resampling the 14 test days together across models). Most windows contain a single attempt. **On the 320 windows with multiple attempts**, the model still improved MAE from 0.573 to 0.543.

**Calibration.** Group Meridian windows by predicted approval rate, then divide total expected and observed approvals in each band by its attempt count.

| Predicted band | Attempts | Expected rate | Observed rate |
|---|---:|---:|---:|
| 0–40% | 269 | 29.2% | 33.8% |
| 40–60% | 712 | 51.9% | 48.9% |
| 60–80% | 1,638 | 70.4% | 71.6% |
| 80–100% | 1,022 | 87.1% | 88.3% |

The model underpredicted Meridian by 0.59 percentage points overall and overpredicted MX CARD/LUMEN by 2.98 points. ORBITPAY first appeared on Oct 12, so its provider and route coefficients contributed zero. On its 699 complete test attempts across merchants, the model expected 423.2 approvals and observed 407.

#### What would have paged Priya?

Priya’s actual rule and incident labels were unavailable. Our illustrative rule flags a window when the probability of seeing that few approvals or fewer is at most 5%. We use the exact Poisson-binomial lower tail. It assumes conditionally independent attempts, which retries and shared failures can violate.

| Meridian method | Expected approvals | Visible at close | Visible when due | Flags at close | Flags when due |
|---|---:|---:|---:|---:|---:|
| CARD | 1,802.1 | 1,818 | 1,818 | 2 | 2 |
| PIX | 574.1 | 60 | 580 | 44 | 3 |
| OXXO | 115.4 | 0 | 115 | 0 | 0 |

After waiting for outcomes, the model flagged **5 of 3,296 windows** and the cell baseline flagged **3**. Better count estimates alone would not justify paging. Incident review is needed to determine which flags were false.

**Would a longer window catch an outage?** We replayed 2,100 complete, nonempty Meridian cell half-hours at a 1% threshold. Each half-hour counts once if any check flags it.

| Outcomes in the same half-hours | Check every 5 min | Pool 30 min |
|---|---:|---:|
| Recorded approvals | 1 flagged | 2 flagged |
| Simulated sustained outage (every attempt fails) | 29 flagged | 178 flagged |

The simulation holds traffic and scores fixed. Pooling makes more sustained outages visible, at a cost of up to 25 extra minutes. Even pooled, only 178 of 2,100 half-hours had enough evidence to flag a total outage.

<a name="review-of-the-queued-pr"></a>

### R3. Review of pipeline_pr.py

**Request changes.** Findings are ranked by impact. Line numbers refer to the [original PR](pipeline_pr.py). [Reproduce the checks](audit.py).

1. **Critical · blocker — post-response features (19, 33).** Code `00` identifies all 43,723 approvals and zero other outcomes. Removing the code flag drops the PR’s AUC from 1.000 to 0.743. Removing latency too drops it to 0.724. Pre-dispatch scoring raises a missing-latency error. Remove both features.

2. **Critical · blocker — a score depends on its batch (32–37, 43, 50, 55).** Encoders and mean amount are fit before splitting and recomputed at scoring. The same PAYNOVA attempt changes provider code from 2 to 0 and relative amount from 3.128 to 1.000 when scored alone. The saved artifact contains only the estimator. Freeze the transforms and handle unseen categories. A frozen PR encoder raises on ORBITPAY.

3. **High · blocker — the PR changes the population (24–25).** Dropping rows with missing fields leaves 17,039 of 67,769 rows, all CARD. It loses cold payers, PIX and OXXO while retaining 503 test rows and 99 duplicate rows. It labels 49 pending outcomes as failures. Apply R1’s eligibility and maturity rules.

4. **High · blocker — the evaluation sees future and repeated attempts (43–44).** Training reaches Oct 25 while evaluation starts Aug 3. The two sides share 672 payment IDs and 31 identical attempt IDs. ORBITPAY even has 187 training rows in this split. Use a forward split and check payment overlap.

5. **High · blocker — the metrics cannot establish paging quality (47–49).** AUC and thresholded accuracy omit count calibration and outcome timing. In R2, the same PIX scores produced 44 flags or three depending on when approvals were counted. Replay the consumer’s windows before release.

6. **Medium · follow-up — nominal categories have an artificial order (18, 35–37).** Integer provider and BIN codes permit arbitrary ordered tree splits. Compare nominal encodings on forward validation and include merchant and issuer context, whose rates differ in R1.

<a name="nova-travels-routing-request"></a>

### S1. A written answer to m_nova

Hi Nova team,

**We’d keep both providers for your Mexican card payments.** You’re right that PAYNOVA approved 63.9% of the attempts it received (2,955 of 4,623), compared with 55.0% for LUMEN (941 of 1,712). The mix of cards each provider received matters. Foreign-issued or prepaid cards made up 74.1% of LUMEN’s traffic and just 4.2% of PAYNOVA’s.

Take your largest group, Mexican-issued cards that aren’t prepaid. LUMEN approved about 78 in every 100 attempts in that group. PAYNOVA approved 65. When we give both providers the same mix of domestic and foreign cards, accounting for prepaid status, the estimated rates are **70.6% for LUMEN and 58.3% for PAYNOVA**. A full switch could cost bookings. Other signals used by the router could still affect that comparison, and PAYNOVA saw only nine foreign prepaid attempts.

We’d test a small share of new payments that either provider can handle. Within each card group, we’d assign the first attempt at random and keep retry rules fixed. We’d compare approval and completed bookings by the original assignment. Together we’d set the sample size, the smallest gain worth switching for, and limits on fees, timeouts, latency and chargebacks. We’d stop on harm and expand a group only if even the low end of its estimated gain clears that bar and the limits hold. We’d keep a backup provider available.

The adjusted PAYNOVA-minus-LUMEN difference is −12.2 percentage points (95% interval −16.1 to −8.3, resampling whole payments). Using first attempts alone gives the same direction. The audit prints the count and rate for each group. [Routing analysis](audit.py)

<a name="production-plan-and-next-evidence"></a>

### S2. A short production plan.

- **At dispatch.** Run the replacement in shadow. Filter test traffic and store one immutable score, model version, cell and creation time per attempt ID. Freeze the feature schema, transforms, coefficients, historical baselines, thresholds and maturity rules at release.
- **Every five minutes.** Deduplicate events, sum stored probabilities per creation window, and count outcomes visible at that tick. Reconcile on the first tick when each method is due. Persist window and page IDs so job retries are idempotent. Monitor aging pending attempts and feed lag separately, including windows held for incomplete data.
- **Before paging.** Replay logged online requests through the training artifact and compare both features and probabilities. Include unseen BINs/providers, missing payer history and single-attempt batches. The local run checks singleton/batch and serialization parity. Verify request-time USD conversion, the history cutoff and terminal-status visibility against actual event logs.
- **After launch.** Track volume, new categories, calibration by cell and expected-minus-observed counts. With Priya, adjudicate shadow flags against incidents and review missed incidents too. Agree on false pages per merchant-week and time-to-detection limits before a canary. Roll back to the last approved policy if those limits are breached.

**With more time**, replay several historical cutoffs and confirmed outages, starting with slow PIX outcomes and provider launches. Test whether combining adjacent windows meets Priya’s detection budget under correlated failures. Collect Meridian CO traffic before extending paging there.

## Reproduce

Use Python 3.10–3.13 (tested with 3.13.15). Place the challenge’s `transactions.csv` in the repository root. Its SHA-256 is `0014eccc05dd6e33544c38e4528c710bd39a2c5387c3fbeaad549d6ed2119fb6`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py transactions.csv
python audit.py transactions.csv
```

- **Model and replay.** Under `results/`, `run.py` writes `approval_model.joblib`, `metrics.csv`, `cells.csv`, `reliability.csv`, per-window CSVs and `meridian_alert_periods.csv`. Load the artifact with joblib and call `approvals.score(model, requests)` with the 14 columns in R1. [Model](approvals.py) · [Replay](run.py)
- **Data evidence, PR review and Nova comparison.** `audit.py` prints the supporting counts, runs the original PR in a temporary directory, and reproduces the feature-removal and routing comparisons. [Audit](audit.py)
