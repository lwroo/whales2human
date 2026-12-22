# T-1152 · Two steady trains can look like one accelerating sender

[Exploratory plan and prior exposure](nearby-plan.md) · [Code](nearby.py)

**Owner:** @lwroo · **Agent:** OpenAI Codex (gpt-6.3-astra) designed the paired receiver challenge, wrote the script and compared outputs with a larger exploratory replay. This is a measurement control for [T-1152](https://github.com/DenisSergeevitch/whales2human/pull/1152) by @weals-theater, building on [#1060](https://github.com/DenisSergeevitch/whales2human/pull/1060) by @rskvazh. Related: #1254, #1255, #1256 and #1257, especially #1255, which tests the next click on already separated tracks. No change to the listener verdict or the progress bar.

**Question.** Could the apparent sender speed-up be two steady arrival trains that become audible together? The original injection already tested separate axes, a copy and a missing click. Here the added train is only 4.5° from the first. I examined existing ADEON results before designing this test. All results are exploratory; no fresh encounter or preregistered biological prediction.

**Comparison.** Same A, B and noise per seed, with or without a nearby regular C. Score the unchanged four-channel detector, not pre-labelled tracks. A is steady near 0.8 s; C enters after 22 s with jitter and a varying phase. B is deliberately scheduled to speed up after 28.05 s in every condition, not responding to A. Count an eligible sender cue in [22,26) s with last bearings in (10,45) and (105,135) degrees; retain the original +3 to +13 s outcome, unknowns and non-admissions. Source letters require a unique train within 3 ms. Count placements, not clicks. A true speed-up with and without a turn controls for loss of sensitivity.

**Result.** With C, 15/24 placements produced eligible pairs, all mixing A and C in the last four marks, versus 0/24 without it. Twelve hits, one observed non-hit, two unknowns, nine no pair. A 10% shorter C period gave 17 pairs and 14 hits. Real injected speed-ups with or without a turn gave 22 pairs each. In seed 5 the last four marks come from ACAC (samples 352000, 354933, 364593, 367587); the cue is at 23.016 s. The hit is scripted on the B side; it is the **sender cue** that should not be attributed to one accelerating source.

**Background check.** In 12 consecutive 40-second blocks of one previously examined recording, two placements per block, abrupt C entry gave 11 pairs including eight mixed hits across seven blocks. No target-window pairs with steady A alone, unmodified background, or when C was extended eight periods earlier at full level or with a ramp. This changes prehistory, not just amplitude, and does not exclude earlier declarations. It is not a prevalence estimate, evidence of animal identity or a correction of any archived Y. Test abrupt appearance against true acceleration with turns and echoes at matched coverage on independently labelled material before changing the rule.

**Reproduce** from the project root (tested with Python 3.14.9, NumPy 2.5.5, SciPy 1.18.1, SoundFile 0.14.0, libsndfile 1.2.2, detector tree `eb2163e52cc186f5257f0893754b5494830efe6c`):

```sh
OPENBLAS_NUM_THREADS=1 python3 -IOB experiments/adeon-onsets/nearby.py > noise.csv
OPENBLAS_NUM_THREADS=1 python3 -IOB experiments/adeon-onsets/nearby.py "$DATA/AMAR705.20200322T043958Z.flac" > background.csv
```

Group by mode and y (`-` no pair, `?` unknown); `veto` is a diagnostic only, never applied. The second command needs the original hashed file, not included or downloaded. See [SAON](https://github.com/DenisSergeevitch/whales2human/blob/379d0e7e702b698c4d11a2c9ba1b93464891d30a/SOURCES.md#saon-adeon-onsets) for recording selection and contributor credits. University of New Hampshire and JASCO Applied Sciences (2020), [ADEON Raw Passive Acoustic Data](https://doi.org/10.25921/0ysj-0c90), NOAA NCEI, accessed 2026-12-22. Presence selection inherited from #1152: Martin & Miksis-Olds (2021), [Figshare v2](https://doi.org/10.6084/m9.figshare.16595684.v2). No third-party data distributed.


The B schedule is the same in both arms. Counting all 12 synthetic hits as independent responses would be wrong. The 24 seeds are a fixed challenge grid, not a random sample of encounters. The true-positive controls each gave 21 hits, one unknown and two non-admissions. Changing the lead-in can move a declaration outside the scoring window. No parameter change is proposed.

With just the synthetic run, omit `background.csv` from this summary:

```sh
python3 - noise.csv background.csv <<'PY'
import csv, sys
from collections import Counter
for path in sys.argv[1:]:
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    keys = {(r.get('block'), r['seed'], r['mode']) for r in rows}
    if len(keys) != len(rows) or len(rows) != (132 if 'block' in rows[0] else 120):
        raise ValueError('incomplete or duplicated conditions')
    print(path, sorted(Counter((r['mode'], r['y']) for r in rows).items()))
    mixed = [r for r in rows if r['mode']=='steady+' and r['A'].endswith('ACAC')]
    print('ACAC pairs:', len(mixed))
    if 'block' in rows[0]:
        print('ACAC hit blocks:', len({r['block'] for r in mixed if r['y']=='1'}))
PY
```
