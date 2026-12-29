# Three Gadi jobs started from the Mac, 28 December 2026

Christopher approved these on 28 December. Limits: 8 KSU for the tree model and the plant photo model together, 4 KSU for SAMGeo. Aim to finish by the evening of 30 December, because the quarter ends on the 31st. Not wanted: the Milgadara survey.

**Taking over:** create an empty file called `TAKEN_OVER` in this folder. The Mac session looks for it before it submits anything, and stops submitting once it exists. It will still upload the plant photo list and submit that one download if they aren't there yet.

Check `qstat -u cb8590` for the current state: this file is from 9:05 pm on the 28th unless there are notes at the end.

## 1. Bigger ACT tree species model
- Code: this folder (`src/`, `pbs/`). Data: `/scratch/xe2/cb8590/act_species_big`. Live GPU logs: `logs/live_<name>_<job>.log` there.
- Based on `../act_species_paper`. Don't change that folder or its data.
- Scores to beat, on the same held-out trees, aerial pictures only: species macro F1 0.55 (2 km blocks) and 0.47 (districts). In our output that is `scores.paper.f1`.

| Step | Script | State at 9:05 pm |
|---|---|---|
| Trees, folds, tile list | `b1_crowns.py` | Done: 97,610 named crowns, 81,757 with a checked name, 219,000 tiles per survey |
| Starting weights | `b0_weights.py` | Done |
| Pictures from the paper, for testing | `b3_windows.py old` | Done |
| Network test on those pictures | `b4_net.py train --set old --model tiny` and `base`, fold 0 | Queued: 187702754, 187702756 |
| Download the raw tiles of 7 surveys | `b2_tiles.py` | Queued behind the world squares: 187702758, 59, 61, 63. Safe to submit again: it carries on |
| Windows of every named crown | `b3_windows.py new` with `pbs/win.pbs` | To do after the tiles. Not run yet |
| Choose the network | `b4_net.py train --set new --fold 0 --val`, tiny, base, large | To do. `--val` scores the next fold, so the held-out one is never used to choose |
| Scores | the chosen network on `--fold 0` to `4`, then `--scheme lodo --fold 0` to `5`, then `b4_net.py collect` | To do. My guess is about 150 SU a fold for base: use the speed in the test logs instead |
| Final networks | `--fold -1 --seed 0`, `1`, `2` | To do |
| Names for 921,407 suburb crowns | `b5_predict.py`, 4 parts, then `--join` | To do. Not run yet: try `--limit 2000` first |

- GPU job: `cd /scratch/xe2/cb8590/act_species_big; qsub -N NAME -l walltime=HH:00:00 -v CMD="b4_net.py train ... --limit SECONDS" <this folder>/pbs/gpu.pbs`. V100, 36 SU an hour. Training restarts from the last epoch, so set `--limit` a little under the walltime and submit it again.
- The suburb crowns come from the 2025 lidar, which isn't public. They and the names we give them are for ACT Government and the project team only. Write new files; don't change `act_tree_crowns_share`.

## 2. SAMGeo field outlines for the world squares
- The tested script in `~/Projects/nora_shelter2`: `qsub -v ARGS="--tags b4_02 b4_03" pbs/gl_sam.pbs`.
- Running: 187701718 (b4_02, b4_03) and 187701719 (b4_04, b4_05).
- When they finish: look at some outlines. If they are good, submit every other batch in `gl/comp`, two to a job. A batch is about 200 pictures at 17.5 s, so about 1 hour and 35 SU; two fit in the 3 hour limit, three don't.
- More batches appear in `gl/comp` as the world squares finish. Then run `gl_samfit.py --nproc 8` on normalbw to compare the shelter curves with and without the split fields.

## 3. Bigger plant photo model
- Code: `~/Projects/plant-photos` (`src/`, `pbs/`). Data: `/scratch/xe2/cb8590/plant_photos`.
- About 950 local plants from openly licensed iNaturalist photos. The 100 plant version got 87% right first time and 95% in its top three, on ACT photos by photographers it had never seen.
- The photo list is still being made on the Mac. It goes to `plant_photos/lists` and the Mac submits `p1_photos.py` with `pbs/net.pbs`.
- Then with `pbs/gpu.pbs`: `p2_net.py --model base`, then `p2_net.py --model mnv3 --teacher base` (small, for the web page). Neither has run yet. Results: `models/<name>/result.json`; `test_old100` is the fair comparison with the 100 plant version.
- Keep each photo's photographer and licence (`photos/rows.json`): the page has to credit them.

## Notes
**28 Dec 9:40 pm, Gadi session (took over at 9:06 pm):**
- Tests on the paper's pictures, fold 0: tiny 0.530, base 0.541, paper 0.543 (`pcompare.py`). Speeds in pictures/s: tiny 600, base 290, large 166 (fits without `--ckpt`, 30 GB).
- Queued behind the tiles: `asb_win` 187704051, then tiny, base and large with `--val` (187704052, 53, 187704480) and base folds 0 to 4 (187707224 to 28).
- Haig Park "radiata pines" are left out of training (`suspect` in `b4_net.table`). `b1b_outlines.py` stores the suburb outlines for `b5_predict.py`.
- SAMGeo, 10:10 pm: outlines looked at and good (gl/figs/zz_sam_zoom.png). All ready batches are submitted, two to a job, with `nora_shelter2/pbs/gl_sam_submit.sh` (batches taken: gl/sam/submitted.txt; about 37 SU a batch, 2.9 KSU for all 78). SAMGeo leaves the field edges empty, so `gl_samfit.py` first grows the segments back to the edge. When all are in: `gl_samfit.py --nproc 8 --out samfit`.

**29 Dec 4:00 am, Gadi session:**
- Tiles and windows done and looked at. `new_base` folds 0 to 4, same held-out trees as the paper: species macro F1 0.553 against 0.551, difference +0.002 [-0.006, +0.011]. The mean of the paper's network and ours: 0.573.
- Choice of network (`--val`, fold 1): tiny 0.505, base 0.520, large 0.502 on the paper's trees; 0.443, 0.466, 0.470 on all 12,807 checked trees of the 24 species. Base it is; large costs almost twice as much.
- Likely limit: wrong register names within a leaf habit. Both networks give the same answer against the register for 22 % of the trees. Fixed before seeing any score: `--soft` (doubted names, eps 0.3) on all five folds,
  with ten networks that leave out pairs of folds (`--skip`) as the second opinion, so the held-out trees never enter. It is used for the final networks only if it beats `new_base` on the same trees.
- Running: districts 187733280 to 85 (`asb_d0` to `d5`), tests `asb_ts` and `asb_tp`, then the pairs `asb_p*` and the five `asb_s*`.
- Plant photos: 323,398 photos, 879 plants with enough of them. Big network done (76 SU): 92 % of 6,141 ACT test photos right first time, 98 % on the 100 plants of the first version (3,030 photos).
- Small plant network done (5:35 am): 87.6 % right first time, 96.0 % in the top three; on the first 100 plants 96.6 % and 99.1 %. Scores, files and how to run it sent to the Mac session, which looks after the plant page.
- World: last batches being processed; `gl_cur3` 187734071 (all curves, gl/cur3) and `gl_sfit` 187734072 (with and without SAMGeo, gl/samfit) start by themselves when they finish.

**29 Dec 6:15 am, Gadi session:**
- Unseen districts (`pcompare.py new_base --scheme lodo`): ours 0.445, paper 0.471, difference -0.025 [-0.035, -0.014]. So the bigger network alone is no better than the paper's near known trees and worse in new districts.
- The half-and-half average of the two is better in both tests: +0.023 [0.018, 0.028] on held-out blocks (0.573) and +0.007 [0.001, 0.013] in unseen districts (0.477). Half and half was the first weight tried and stays.
- So the suburb names will use both: `b5_predict.py --paper`. `b6_paper_nets.py` (187735889, `asb_pn`) runs the paper's networks on all named crowns they never saw, which checks that they load correctly and scores the average on far more trees.
- Plant page: the Mac session put the small plant network on it (29 Dec). On the same 3,030 photos of the first 100 plants: old version 87.9 % right first time, new one 96.2 % choosing between the same 100 and 89.5 % choosing from all its plants.
  For the big network on the 360 photos: Epilobium billardierianum and E. billardiereanum are one species under two keys, so add their probabilities. models/base/net.pt (354 MB) is only on /scratch: the user decides whether it gets a lasting copy.

**29 Dec 6:45 am, Gadi session:**
- The paper's networks reproduce its own answers from our pictures (same first answer 95-96 %, correlation 0.998).
- On all checked held-out trees (69,357 of the 24 classes, `b7_mix.py`, blocks), ours scores 0.508 and the paper's 0.472: +0.037 [0.032, 0.042]. On the paper's own sample they were equal. The average adds nothing here: +0.001 [-0.004, 0.006], and -0.002 over all 49 classes. Genus is right for 84 %.
- Rule, written before the district half (`b7_mix.py --scheme lodo`) was read: the suburb names use the average of both if it beats ours alone over all 49 classes in unseen districts with the 90 % interval above 0; otherwise ours alone.
- Weighting every answer by the root of how common its species is among the checked trees (`common`, `b7_mix.py --power .5`; counts from the training folds): accuracy over 49 classes 0.436 -> 0.524, species score 0.428 -> 0.436, top three 0.77. Used for the names. The rule above is read with this weighting on.

**29 Dec 7:15 am, Gadi session:**
- Unseen districts, all checked trees, answers weighted by how common a species is (`b7_mix.py --scheme lodo --power .5`): over the 24 classes paper 0.425, ours 0.420, both 0.440; over all 49 classes both beat ours alone by +0.009 [0.007, 0.011]. So the rule says: name the suburb trees with both. Genus right 80 % (84 % near known trees), species 44 % (53 %).
- Next: when `asb_s0` to `s4` are done, `pcompare.py new_base_soft` and `b7_mix.py --run new_base_soft --power .5` decide on the doubted names. Then `b4_net.py train --fold -1 --seed 0/1/2`, then `b5_predict.py --paper` in 6 parts (about 17 GPU hours, 0.6 KSU) and `--join`.

**29 Dec 8:45 am, Gadi session:**
- Doubted names (`new_base_soft`) against `new_base`, same trees: the paper's sample 0.572 against 0.553 (paper 0.551); all checked trees of the 24 species 0.551 against 0.535; all 49 classes 0.425 against 0.436, [-0.015, -0.003], because the rarer species lose; accuracy over 49 classes 0.544 against 0.524.
- So the rule is met on the paper's trees and not over all classes. Decision, made after seeing these: two final networks of each kind, averaged, then half and half with the paper's. On held-out blocks that gives accuracy 0.538 (0.529 without the soft ones, +0.009 [0.007, 0.011]) and species score 0.434 (0.439, difference [-0.008, 0.001]).
- Final networks submitted: `asb_f0`, `asb_f1` (new_base, seeds 0 and 1), `asb_g0`, `asb_g1` (new_base_soft).

**29 Dec 11:45 am, Gadi session:**
- Four final networks trained on 79,142 checked trees (`asb_f0`, `f1`, `g0`, `g1`, 2.3 hours each, 0.33 KSU). Test on 6,000 crowns (around Tharwa): 13 crowns/s, 84 % eucalypts, 13 % unsure.
- Naming all 921,407 crowns: 187748035 to 187748044 (`asb_n0` to `n9`), about 2 hours and 72 SU each. `pbs/names.pbs` (187748187) then joins them and writes `maps/act_suburb_tree_names.gpkg`.
- Then `b9_figure.py` (PBS, `cpu.pbs`): the figure, and what trees of species the model doesn't know are called.

**29 Dec 5:00 pm, Gadi session:**
- All 921,407 suburb trees are named: `maps/act_suburb_tree_names.gpkg` (521 MB), with `README_act_suburb_tree_names.txt` and the figure beside it. Species 28 %, genus only 48 %, unsure 24 %. Part 3 needed a second run because its first machine was ten times slower than the others.
- Register trees of a kind the networks know: named to species for 50 %, and then the register agrees for 77 % (training trees included; held-out 72 %). Of species or genera they don't know, 28 to 32 % still get a species name.
- For ACT Government and the project team only. Job 1 is finished; next is the test on Melbourne's trees (`../other_labels`).
