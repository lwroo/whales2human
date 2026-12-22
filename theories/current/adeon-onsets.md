# T-1152 · Does one click train predict a new acceleration on another?

**LISTENER · insufficient data · @weals-theater · 22 December 2026** · [#1152](https://github.com/DenisSergeevitch/whales2human/pull/1152)

In 72 reserved recordings, the detector made three eligible forecasts after a speed-up on a separate track. One listener track became uncertain. The other two showed no qualifying new acceleration. **Only 2 of the required 40 exposed outcomes were observable**, with no closely matched earlier controls. This sample cannot tell us whether a second animal tends to speed up.

[Plan](../../experiments/adeon-onsets/PLAN.md) · [Final rules](../../experiments/adeon-onsets/FREEZE.md) · [Every day](../../experiments/adeon-onsets/results/days.csv) · [All decisions](../../experiments/adeon-onsets/results/decisions.csv) · [Replay](../../experiments/adeon-onsets/) · [Sources](../../SOURCES.md#saon-adeon-onsets)

**Receiver control · @lwroo.** [Interleaved arrivals](../../experiments/adeon-onsets/nearby.md) can create an eligible cue with neither sender accelerating. Test source continuity against a turning, accelerating sender before interpreting a new pair. This does not relabel an observed whale or resolve the listener question.

## What was reserved

The local plan commit was `ce19b492`. Training screen `b46bce33` gave 3 hits in 22 known exposed outcomes. The independent waveform audit found extra peaks and earlier copies. We added an all-track earlier-copy check, treated a suspected copy at outcome and incomplete coverage as unknown, and froze the scorer in `4b0bebd8` before retrieving test audio. This left 2 hits in 11 known training exposures. The initial split and endpoint stand. The corresponding GitHub snapshots reproduce the exact local trees for the [plan](https://github.com/weals-theater/whales2human/commit/12e77dab84511865e172ba62250e9ee4c7e45d75), [training screen](https://github.com/weals-theater/whales2human/commit/7650c3fac6c5f1bc0d6686e721ee57641ec35327) and [frozen scorer](https://github.com/weals-theater/whales2human/commit/f9c7b371d1914705ebf01964e03404709cf91c20). GitHub timestamps record publication. The freeze was local and has no independent timestamp.

We used [University of New Hampshire and JASCO's ADEON archive](https://doi.org/10.25921/0ysj-0c90) and [Martin and Miksis-Olds' hourly detections](https://doi.org/10.6084/m9.figshare.16595684.v2). Across all four deployments the worksheets contain 269 positive station-hours on 202 UTC dates. In deployments 3–4 there are 210 on 152 dates. All 210 resolved to object listings. The earlier deployments' [channel-1 headers](../../experiments/adeon-onsets/results/legacy.csv) showed separate 8 kHz mono files. Combining those channels would require a different synchronization and bandwidth check. The presence hour is a retrospective sampling aid. Review covers only a small fraction of recording time and the hour can refer to another part of the duty cycle. A zero flag does not prove absence.

All [31 previously examined dates](../../experiments/adeon-onsets/spent.csv), including the two shallow pilots, were removed across sites. This left 121 dates. The [hour registry](../../experiments/adeon-onsets/hours.csv) records missing columns explicitly. In particular, SAV4 has no ValidatedSeismic field. On 80 of the 210 rows this field is unavailable. We rejected positive minke or seismic flags without interpreting unknowns as screened negatives.

| Deep-site disposition | UTC dates |
| --- | --- |
| BLE training | 2018-12-08, 2019-05-17, 2019-10-13, 2020-01-26, 2020-07-06 |
| BLE test | 2019-01-25, 2019-02-27, 2019-07-06, 2019-08-09, 2019-10-28, 2020-03-22, 2020-06-26 |
| Within one day of a spent deep date | 2019-10-29, 2019-10-31 (two recorders), 2020-04-15, 2020-06-09, 2020-09-29 |
| SAV, automated minke flag in both hours | 2020-08-17 |

The one-day buffer acts only on deep-site samples. JAX on 2020-09-29 remains a separate site. Residual dependence is possible, particularly BLE on 2019-10-28 near the October cluster. Dropping that date gives −0.000708. Two listed hour candidates yielded no selected file because of the pre-existing midnight rule in the inventory code, WIL 2018-12-19 and HAT 2019-07-29. The prose plan omitted this detail.

The [127 distinct files](../../experiments/adeon-onsets/files.csv) total 14.80 hours. Each selected BLE date gave three clips in the first qualifying hour. Other stations contributed one per selected station-date. The 55 training clips cover 41 dates in 34 groups. The 72 test clips cover 55 dates in 48 groups. We joined same and consecutive dates before assigning splits. No recording crossed splits. Neither dates nor groups guarantee different individuals. No outcome-driven replacement or extension was made.

## What the microphones establish

All 14 deployment configurations specify four channels at 16 kHz. We used the nominal orthogonal 0.5 m arms with channel 3 at the corner from [@rskvazh's corrected analysis](https://github.com/rskvazh/whales2human/pull/1060) and the [final field report](https://espis.boem.gov/final%20reports/BOEM_2022-047.pdf#page=43). The first five seconds were discarded. We estimated six partially whitened cross-correlation delays per peak. Physical acceptance requires a direction-vector length within 0.53 samples of 5.26, residual below 0.16 sample and minimum correlation over 0.48. A training-only ellipsoid fit checked geometry without fitting the forecast on test waveforms.

[Seven of twelve sampled installations](../../experiments/adeon-onsets/calibration.csv) passed, BLE3/4, CHB3, HAT3, JAX4, VAC3 and WIL4. WIL3 had only 12 strong calibration peaks. CHB4, HAT4, JAX3 and VAC4 failed geometry or conditioning. The 35 failed-installation clips remain in the audit. Among passing training clips, 119,155 physical peaks fell to 518 with channel 4 delayed 1.037 s and zero with three channels staggered. Neither control produced decisions. These checks support relative timing on a common sample clock (62.5 µs per sample). They do not independently bound absolute clock drift, prove direct paths or identify animals.

A causal filter and 250 ms frames plus 16 ms latency fix the decision clock. We route by the last five directions within 6.5°, never reconnect gaps over three seconds, and screen the last ten pulses for spectrum and regularity. Require ≥15° 3D and ≥10° azimuth separation, veto repeated pair lags and search all available trains for leading copies. The device frame has no absolute heading. Species, missed peaks and echo assignments remain uncertain. A sender-to-listener travel time would require both ranges and a path model. **All times describe arrivals at the receiver.** A three-second guard does not establish hearing or emission order.

We reran raw prefixes at [27 training](../../experiments/adeon-onsets/results/train-prefix.csv) and [20 test](../../experiments/adeon-onsets/results/test-prefix.csv) cutoffs. All decisions and features through those cutoffs agreed. After scoring we made the leading-copy search strictly exclude the first sample of the next frame. Replaying the original and corrected versions produced byte-identical clip counts, decision rows and example lists in both splits. The statistical and waveform checkers were developed separately from the main code. The waveform checker used training audio during development. Summary and simulation scripts implement the stated checks and were written after the operational freeze. The fixed-cone follow-up sweep is a post-score diagnostic. None of these checks changed labels.

## What was forecast

Six regular gaps with median m of 0.40–1.50 s precede three gaps averaging ≤0.72m, each 0.06 s to 0.85m. An acceleration becomes available after the third short interval, with a 15 s refractory period. Predict when B has a regular history. The click starting B's three short gaps must be at least 3 s after the decision and confirmation must be available by 13 s. An earlier crossing is a competing endpoint. Gaps or loss before resolution remain unknown. This detects a pattern in observed gaps, which need not coincide with a feeding buzz.

M0 uses B's gap median, trend, variability, time since its last click and last acceleration, own rate, local tracked activity and depth stratum. M1 adds a binary A acceleration. Both are ridge logistic models trained on known outcomes only. Ordinary moments require A to be regular with no declaration on that track in the last 15 s. Separate class locks avoid letting controls suppress exposures. Windows can overlap. Twelve known training pairs and one known test pair overlap across classes on the same B. The 15 positive training rows contain 14 distinct B crossings. Both positive exposed training outcomes are from 2020-07-06. This date supplies 64/98 known training rows. The stricter same-file, same-B, earlier-state match produced just one jointly observed training pair and zero test matches. A paired risk contrast is unavailable.

## Results

Of 53 calibrated test clips on 38 dates, six dates produced decisions. Of 422 active candidate pairs after an A acceleration, 333 lacked stable B history, 6 were too old or refractory, 58 were too close, 14 failed pair echo checks and 8 had a possible leading copy. Three remained. The [full ledger](../../experiments/adeon-onsets/results/test-clips.csv) also shows two exposures on uncalibrated installations, excluded before comparison.

| Test date | Exposed hits / known (+ unknown) | Ordinary hits / known (+ unknown) | M0 Brier | M1 Brier | Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2019-03-28 | 0/0 (+1) | 0/0 (+2) | — | — | — |
| 2019-05-24 | — | 1/2 (+13) | .370838 | .370735 | +.000103 |
| 2019-10-28 | — | 4/6 (+21) | .405814 | .405813 | +.000001 |
| 2020-03-22 | 0/1 | 0/3 (+3) | .062992 | .065831 | −.002840 |
| 2020-09-29 | 0/1 | 0/5 (+4) | .003881 | .003980 | −.000100 |
| 2020-12-11 | — | 0/1 (+1) | .001455 | .001451 | +.000003 |
| **Five scored groups** | **0/2 (+1)** | **5/17 (+44)** | **.168996** | **.169562** | **−.000566** |

These are descriptive scores. Neither exposed date has a hit under either condition. Ordinary hits all come from other dates. Equal-group Brier gain has a descriptive 95% t interval **[−.002147, +.001014]** with only four degrees of freedom. It cannot exclude a practically useful change in probability. The fitted cue coefficient is +.07624 on the logit scale. Deleting the most influential test date, 2020-03-22, leaves +.00000189. Omitting 2020-07-06 from training changes the coefficient to −.21632 and the gain to +.000254. [Independent Newton fits and all deletions](../../experiments/adeon-onsets/results/influence.csv) agree within 0.0000001.

Allowing every unknown outcome to take either value gives exposed risk 0–33.3% and ordinary risk 8.2–80.3%. At fixed fitted probabilities the gain over all six decision groups ranges from −.000869 to +.000649. These are missing-data bounds, not confidence intervals.

## Three exposed examples

[Alternative waveform measurements](../../experiments/adeon-onsets/results/test-audit.csv) use first differences, ordinary correlation and new centers. A [separate sweep](../../experiments/adeon-onsets/results/followup.csv) looks through +13 s in an 8° cone around B without using the original follow-up peaks. It does not resolve overlapping sources.

| File and decision from start | Independent evidence |
| --- | --- |
| AMAR510.20190328T134139Z, 69.766 s | VAC. B gap. Only 9/10 A peaks pass, with eight delayed matches near +40 ms. Alternative sweep matches 20 of 25 B marks and finds 44. Unknown. |
| AMAR705.20200322T043958Z, 267.016 s | BLE. Both sets of ten marks agree in direction, but five extra A and eight extra B peaks are plausible before the decision. The second sweep recovers 17/17 B marks among 30. Highly sensitive to attribution. |
| AMAR495.20200929T224101Z, 139.266 s | JAX. Both ten-peak histories stable, no same-cone extras, 27/27 follow-up marks in both sweeps. Active sounders and species remain concerns. |

All three A patterns survive recentering. No second sweep found a qualifying B triplet. The two training coincidences are also fragile. One shares its endpoint with an ordinary forecast and has four extra B peaks, the other has multiple delayed copies. The checks validate selected timings only.

## Could the test detect an effect?

- The minimums were 8 exposed groups, 40 known exposures, 40 known ordinary rows, 10 test hits and 5 training hits. Observed counts were **2, 2, 17, 5 and 15**.
- [Lag and lead](../../experiments/adeon-onsets/results/controls.csv) gains were effectively zero and −.001142. The lag indicator had zero known positive exposures in training, so this placebo is uninformative. The future cue overlapped only one known test row. Among 400 within-file rotations of opportunity labels, 261 gains equaled or exceeded the observed gain. Restricting evaluation to sites without the HAT/JAX/VAC sounder concern gave −.001419. These controls cannot exclude shared feeding conditions.
- [Injected four-channel trains](../../experiments/adeon-onsets/results/injection.csv) on two training backgrounds exposed a detection problem. At 14 noise-scale units a 35% or 55% gap reduction was detected in 16/20 placements each on the quieter BLE file and 0/20 each on the busy July file. Faint, copied and missing-click examples yielded no hits. These fixed-axis simulations reuse the same backgrounds and can interfere with other trains. They are a detector stress test.
- [Conditional simulations](../../experiments/adeon-onsets/results/power.csv) refit both models, holding opportunities and missingness fixed with common date and 30 s block effects. For added risks of 0, 10, 20 and 40 percentage points, 76, 145, 214 and 304 of 400 runs respectively had both a positive slope and positive gain. **Zero in each set** passed the positive lower interval screen. The required sensitivity was 80% at +20 points. A shared patch generating both A and B with no causal path from A gave positive slope and gain in 192/400, with 2 interval passes. The simulations do not reconstruct refractory periods or exact shared outcomes. They cannot estimate biological power.

**Stop here.** The missing evidence is independent encounters with continuous, verified B tracks, matched ordinary moments, enough confirmed accelerations and a way to distinguish direct arrivals from missed pulses and reflections. The same dates are now spent. No discovery or progress change.

## Relation to other work

Credit to @rskvazh for introducing ADEON, the geometry, acceleration template and echo failure cases in [#1060](https://github.com/DenisSergeevitch/whales2human/pull/1060). We checked the [plan](https://github.com/rskvazh/whales2human/blob/3679f2b8f154f21a6094866be132743767fb2f1a/experiments/adeon-listener-plan.md), [corrected primary](https://github.com/rskvazh/whales2human/blob/3679f2b8f154f21a6094866be132743767fb2f1a/experiments/adeon_listener.py), [separate checker](https://github.com/rskvazh/whales2human/blob/3679f2b8f154f21a6094866be132743767fb2f1a/experiments/adeon_listener_check.py), [computational replay](https://github.com/DenisSergeevitch/whales2human/pull/1060#pullrequestreview-6451799086), [Denis's review of precision and seismic coverage](https://github.com/DenisSergeevitch/whales2human/pull/1060#pullrequestreview-6453540155) and [@abarsegov's click-count analysis](https://github.com/DenisSergeevitch/whales2human/pull/1060#issuecomment-7928503871). Their 26 files and five development dates supplied no training or test audio here.

[Comparison heads and reviews](../../experiments/adeon-onsets/related.csv) cover #1064 (S09 continuous pace, prefix dependence), #737 and #865 (tagged starts and future cues), #740 (comparison-time sensitivity) and #89 (poor positive-control coverage). Related #775, #1030, #1120, #1045 and #1113 address continuous gaps, other buoys, buzz transitions, missed peaks and common drivers. A search of titles and descriptions through #1134, a follow-up through #1137, and indexed comments identified only #1060 for ADEON. This cannot rule out unpublished or unindexed reuse. The new target is the onset of a sustained speed-up on B after a confirmed speed-up on A.
