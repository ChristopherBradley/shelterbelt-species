# SU ledger — shelterbelt-species (ceiling 2,000 SU, hard stop)

`qstat -fx` purges older finished jobs, so recounting from PBS under-reports. This reconciles
against the figure recorded at the end of the v4b run.

| Item | SU | Note |
|---|---:|---|
| Everything through train_deploy_v4b (2026-09-26 16:14) | 159.80 | recorded in the earlier run |
| S2 wave 1, array 179929516, 8 x 24.7 min | 52.70 | **aborted** — wrong cost model |
| su_patch 179927843 (scale-up patch tables) | 34.66 | **COMPLETE**, 1,363,827 patches, 69 sub-boxes |
| s2test 179931384 (seasonal, killed at 17.6 min) | 4.69 | my `--mingood0` made it slower |
| s2probe 179933838 (monthly, hit 1 h walltime, 0 output) | 16.22 | gave the decisive 746 s measurement |
| train_v5 179933335 + train_v6 179933376 | 4.76 | died on my chip-confidence bug |
| train_v5 179933921 + train_v6 179933922 | 4.31 | died on home disk quota |
| rc-copyq-test 180096584 (2026-09-29, `claude remote-control` in copyq, 2m50s) | 0.09 | tooling test, not research; COMPLETE |
| **Spent to date** | **~277** | **of 2,000** |
| In flight: s2yq 179949101, train_v5 179949099, train_v6 179949100 | queued | — |

## Measured cost basis (use these, not the pilot)

- **S2 query latency: 746 s to return 3 scenes** for one month over a 3,025 km2 box. Cost is the
  datacube query plus cloud-mask pre-pass, not data volume, and the old code paid it 12x per box.
- **Reads were single-threaded**: 1 m 36 s CPU in a 1 h wall. `dask_chunks` was set with no cluster.
- Both now addressed by `--year-query` + `S2_WORKERS`; per-box cost being measured by 179949101.
- Feature extraction: `reg_lidar` did 199,039 patches in 1:37:27 on 8 cpus at 92% cpu = 26 SU.
  Scaling by patch count, 1.36 M patches ~ 180 SU, and it should request far fewer cpus.
- Train + deploy: 2.5-5 SU per run (XGBoost parallelises, 445-469% cpu).

## Rules learned tonight
1. Never size a wave from a differently-sized pilot. Run one instrumented job, read
   `resources_used.cpupercent` and per-step timings, then multiply.
2. PBS stages logs at exit. `stdbuf` + `tee` to a live file or you are blind while it runs.
3. Almost every job here requests 8 cpus and uses one. Check before scaling.
4. Large rasters go to `/g/data`, never the home project. Home quota is 10 GB and deploy outputs
   are ~450 MB each.

## Scale-up label coverage (important)
`scaleup_patches.parquet` carries **only ABARES pine** (31,414 of 1,363,827; interior 20,298,
edge 11,116). There is no SVTM or ACT coverage outside the Canberra region. The model therefore
trains on the Canberra region and generalises outward, which is exactly claim C2 in the plan, and
validation out there depends on the rural Mapillary interpretations rather than on weak labels.
