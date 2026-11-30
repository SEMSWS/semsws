# Checking a new machine: `semsws-driver doctor`

Run one of these job scripts on the machine before a campaign, and again
whenever a run behaves oddly. Each runs, inside a real allocation:

    semsws-driver doctor --config run.yaml --probe --bench

* **report** -- the allocation the scheduler gave, the launcher `auto` chose
  and which MPI is behind `mpirun`, the site environment that decides where
  ranks land (`I_MPI_PIN_DOMAIN`, `OMPI_MCA_rmaps_*`, `mca_base_env_list`,
  ...), the slots the run would cut, and the exact command a shot and a tool
  start with.
* **--probe** -- launches every slot that would run at once, with the
  affinity wrapper in place of the solver, and checks every rank's host, CPU
  and GPU against its slot, and that no two slots share a CPU or a GPU.
  `PROBE PASS` or `PROBE FAIL` with the reason.
* **--bench** -- seconds per step of a built-in 32^3 model on one slot and on
  every concurrent slot at once; the ratio is the contention between shots.

Edit the `run:` block to the campaign's numbers (`ranks_per_shot`,
`shots_per_job`, `device_kind`, ...) -- doctor reads only that block.

| script | site | MPI |
|---|---|---|
| `miyabi_c.pbs` | Miyabi-C (PBS, Xeon Max, 112 cores a node) | Intel MPI |
| `miyabi_g.pbs` | Miyabi-G (PBS, one GH200 a node) | Open MPI (CUDA) |
| `lumi_g.slurm` | LUMI-G (Slurm, 8 GCDs a node) | Cray MPICH via srun |
| `fugaku.pjm` | Fugaku / ES (PJM) | Fujitsu MPI |

What Miyabi needed, found this way: its PBS exports `I_MPI_PIN_DOMAIN=auto`
(outranks Intel MPI's processor list) and `OMPI_MCA_rmaps_base_mapping_policy`
(Open MPI then refuses a rankfile), and its Open MPI module sets
`OMPI_MCA_mca_base_env_list` (Open MPI 4 then refuses `-x`). The driver
handles all three; doctor is how the next one gets found.
