# Verification of the release run

Reference: the delivery of 2026-11-26. Result: **differences outside tolerance, see below**.

| | Measure | Reference | Rerun | Tolerance | Result | Note |
|---|---|---|---|---|---|---|
| F1 | rms per pointing (worst pointing) | p22 5.58 uJy | 5.71 uJy (+2.4 %) | 2 % | **FAIL** | 1 of 67 pointings outside; median change +0.01 % |
| F1 | rms of the whole map | 5.686 uJy | 5.687 uJy | 2 % | pass |  |
| F1 | peak of the 20 brightest sources (largest change) | 2.710 -> 2.628 mJy | -3.04 % | 2 % or 1 sigma | **FAIL** | (2932,5299) 2.710 -> 2.628 mJy |
| F1 | stripe line S/N through S20 p60 | null 90 % 5.6 | 5.2 | <= null 90 % | pass | null max 6.0 |
| F1 | stripe line S/N through S20 p68 | null 90 % 4.2 | 5.8 | <= null 90 % | **FAIL** | null max 4.4 |
| F1 | stripe line S/N through S20 p59 | null 90 % 6.2 | 5.9 | <= null 90 % | pass | null max 7.4 |
| F1 | stripe line S/N through S17 p29 | null 90 % 5.2 | 4.4 | <= null 90 % | pass | null max 7.6 |
| F1 | stripe line S/N through S5 p22 | null 90 % 5.4 | 3.5 | <= null 90 % | pass | null max 5.8 |
| F1 | stripe line S/N through S4 p35 | null 90 % 5.0 | 3.7 | <= null 90 % | pass | null max 5.5 |
| F2 | extended model flux | 19.33 mJy | 18.88 mJy | 3 % | pass |  |
| F2 | islands of the extended mask outside the F1 mask | 46 | 45 | +- 2 | pass |  |
| F2 | residual rms (PB >= 0.2) | 5.509 uJy | 5.512 uJy | 3 % | pass |  |
| SB | SB1 rms | 9.36 uJy | 9.36 uJy | 3 % | pass |  |
| SB | SB2 rms | 9.91 uJy | 9.91 uJy | 3 % | pass |  |
| SB | SB3 rms | 11.19 uJy | 11.19 uJy | 3 % | pass |  |
| SB | SB4 rms | 12.98 uJy | 12.99 uJy | 3 % | pass |  |
| SB | alpha of the 10 brightest sources (largest change) |  | -0.132 | +- 0.1 | **FAIL** | 10.4507 +41.3126: -0.73 -> -0.86 |
| self-cal | R5 gates | all pass with R5 | a R5, r3 R5, r6 R5, s20 R5 | R5 in every region | pass | a R5 pass; r3 R5 pass; r6 R5 pass; s20 R5 pass |
| self-cal | mask additions | 38 | 40 | reported (the rule now also keeps 20" around S5 and S4 free) | pass |  |
| self-cal | peels written back | a_P3_p29, a_P3_p33, s20_P2_p59, s20_P2_p60, s20_P2g_p68, s20_P3_p60 (+ S5 by hand) | a_P3_p29, a_P3_p33, s20_P2_p59, s20_P2_p60, s20_P2g_p68, s20_P3_p60 | the config list | pass |  |

## Intended differences

- **S5:** R5 on pointing 22 + full-gain replacement, instead of the P3 peel with a model from a finished F1.
- **S4:** new; R5 on pointing 35 + full-gain replacement, no peel (the reference has S4 untreated).
- **F2 island:** left out by sky position instead of by pixel.

## Run

Rerun #2: started 2026-12-01 21:42 UTC, finished 2026-12-04 09:50 UTC. One stop (S5, 2026-12-03 06:26 UTC): the P2e peel of S4 was rejected by its own check; the peel was removed from the config and the S5 stage record was set to the new config by hand (`qa/run/S5.json`, note inside). No other manual step. Smallest free space of the work folder: 348 GB of 646 GB at the start, so the run used about 300 GB at its peak (stage SB).

## Judgement of the lines outside tolerance (2026-12-04)

- **F1 rms of pointing 22 (+2.4 %):** S5's pointing; S5 has a different treatment in the rerun (intended difference). 66 of 67 pointings are within 2 %, median change +0.01 %.
- **F1 stripe line S/N at S20 in pointing 68 (5.8, null 90 % 4.2):** not a change. The delivered F1 has 5.8 there too; the tolerance was stricter than the delivered image.
- **F1 peak of S4 (-3.0 %) and its sub-band alpha (-0.73 -> -0.86):** a real change caused by S4's new treatment (the reference has S4 untreated). PB-corrected F1: main peak 2.710 -> 2.628 mJy, western peak 1.261 -> 1.247 mJy (-1.1 %), flux within 20" 7.22 -> 7.60 mJy. Sub-band fluxes of the main peak: -0.9, -2.6, -3.1, -5.6 % (SB1..SB4), so the loss grows with frequency. S4 is at PB 0.42 of pointing 35; its fitted response differs from the PB model by 12-16 % (`M3_fitin_r3_*.json`: mean |response| 1.16 before, 1.12 after; RR/LL 0.84). The change is smaller than that uncertainty of the response, so neither value can be called the right one from these data. The stripe is gone (line S/N 3.7, null 90 % 5.0; delivered 9.7). The western component's +59 % of rerun #1 is gone (it came from the model cut). S5 for comparison: peak -1.3 %, alpha 0.005 -> -0.020. **Decision (user, 2026-12-04): S4's treatment is accepted.** Flux note for S4: its peak flux carries a systematic uncertainty of a few percent and its in-band spectral index of about 0.15.

## Delivery replaced (2026-12-04)

User decision 2026-12-04: the images of this run replace the delivery of 2026-11-26. They were copied to `imaging_v3/delivery/` (md5 identical to `release/delivery/`) with a new README; the reference of this comparison is kept unchanged in `imaging_v3/delivery_2026-11-26/`.
