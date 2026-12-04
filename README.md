# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mannn7/makefun-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mannn7/makefun-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks the Roblox games under 25,000 visits most likely to
pass 100,000 visits within 30 days. Entry for the
[make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## Method

A 20-feature logistic regression, fitted on the 12 public practice
snapshots (standardised features, L2 = 1.0, full-batch gradient descent,
600 iterations, lr = 0.5). The fitted weights live in `weights.json`;
`main.py` (Python 3.13, standard library only) scores every eligible game
and keeps the ones with P(breakout) >= 0.20, at most 10, likeliest first.

The features are built to survive the traps in the data:

- **Robust level and slope.** Level is the *minimum* of the last 3 nonzero
  days, so a one-day spike cannot inflate it; the growth slope is
  Theil–Sen over log daily visits, fitted **only on nonzero days** (fitting
  over pre-release zeros makes a launch look explosively growing and
  projects millions).
- **Projection.** A 30-day geometric projection from that robust level and
  slope (daily growth clamped to [0.97, 1.15]) is the single strongest
  signal, ahead of the slope itself, the spike penalty, and the
  favorites share.
- **Staying power.** Favorites share and average session length separate
  the games that keep growing from the ones that fade after launch.
- **Adaptive list length.** The NDCG-style score punishes long lists on
  quiet weeks, so only games with P >= 0.20 are ever picked.
- **Empty-list gate.** When the top-5 probability mass is below 1.7, the
  week looks like one where nothing breaks out, and the answer is `[]`
  (an empty list scores 1 on such a week, any pick scores 0).

## Validation (dev phase, 13 public examples)

- 11 of 12 practice snapshots pass the 0.4 bar: **88/96 points**.
- The worked example picks exactly `["g114"]`: **4/4 points**.
- **Total dev: 92/100.** The one miss is p01 (0.15, a quiet week with
  only 2 breakouts).
- Deterministic: two runs write byte-identical answers; each case runs in
  well under the 2-second cap.

## Files

- `main.py` — the forecaster (reads `/input/<id>.in` or
  `$MAKEFUN_INPUT_DIR`, writes `{"ranked": [...]}` to `/output/<id>.out`
  or `$MAKEFUN_OUTPUT_DIR`).
- `weights.json` — the fitted intercept, weights, and standardisation
  constants (plain-text data file read by the program).
- `LICENSE` — MIT.
