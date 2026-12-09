# Rerun every study on a new computer

This page takes a new user from a fresh copy of the repository to a full rerun of the studies and a comparison with the
saved results of the paper. The rerun writes into its own folder, so the saved results of the paper in `results/` stay as they are.

All commands run from the top folder of the repository.

The lattices of the paper are read from the saved results (`results/02_reference_designs/` and `results/08_candidate_lattices/`),
so every computer designs the same lattices. Everything else is computed again.

## 1. Install and test (about 5 minutes)

```
conda env create -f environment.yml
conda activate graph-lattice
python tests/test_package.py
```

The last line should read "All tests passed." On some processors the test first prints notes that a Voronoi lattice
built there differs slightly from the saved one. The studies use the saved lattices, so these notes do not affect
the results.

## 2. Run the demos (about 5 minutes)

```
python demo/1_graph_against_fem.py
python demo/2_joint_hits.py
python demo/3_design.py
```

Each demo prints its results and saves a figure in `demo/output/`. Compare with `demo/expected_output/`.

## 3. Rerun the designs and analyses

Choose the folder of the rerun once. Every later command reads and writes this folder.

```
export RESULTS_DIR=results_rerun
```

Start the studies. The last number is how many studies run at the same time. Use the number of processor cores, less a
few. Each study uses one core.

```
nohup python studies/run_queue.py studies/all_studies.txt 16 > rerun.log 2>&1 &
tail -f rerun.log
```

The run can be left alone. `rerun.log` lists every study as it starts and finishes, and the output of each study is in
`logs/results_rerun/queue/`. If the run stops for any reason, start it again with the same command. Finished studies
are skipped and a long study continues from its saved work.

How long it takes. The saved results of the paper took about 120 hours of one processor core in total. The longest single
study is the FEM-only design of the Voronoi lattice (about 14 hours), and the multi-fidelity design of the Voronoi
lattice starts after it. With 16 studies at a time the rerun takes about a day.

## 4. Compare with the paper, at any time

```
python studies/compare_with_paper.py results_rerun
```

The table lists, for each study, how many records are done and the largest difference from the saved results of the paper.
Masses, working sets and numbers of FEM analyses should agree. Times are not compared, since they depend on the
computer.

Three results are expected to differ on another processor. The screening candidates `voronoi__06`, `voronoi__07` and
`voronoi__08` are mechanisms, which the paper sets aside. The GT surrogate FEM cannot analyze a mechanism, so its graph
estimate on these three candidates depends on round-off, and no table, figure or number of the paper uses them. Two
single values may also differ, in `02_reference_designs/voronoi__mesh` and `04_damage_analysis/voronoi__resistance`.
Both are numbers close to zero that differ by round-off.

## 5. Natural frequencies from MSC Nastran

The frequencies of MSC Nastran need MSC Nastran. Take them from the saved results of the paper.

```
cp results/09_natural_frequencies/*__nastran.json results_rerun/09_natural_frequencies/
```

## 6. Measure the times

The timing runs and the study of other fields measure times, so run them when the computer does nothing else, one after
the other. The number is a time limit in seconds, and a timing run that reaches it continues when the command is given
again.

```
python studies/timing_runner.py pass1 86400
python studies/timing_runner.py pass2 86400
python studies/run_queue.py studies/other_fields.txt 1
```

## 7. Make the numbers, tables and figures of the rerun

```
python studies/summary.py
python paper/tables.py
python paper/figures.py fig1 fig2 fig3 fig4 figS1 figS2 figS3 figS4 figS5
```

With `RESULTS_DIR` set, the tables and figures go to `results_rerun/paper/`, beside the ones of the paper in `paper/`.
The designs, masses and counts in them should match the paper. The speedups come from the times measured on the new
computer and will differ somewhat from the paper.

## To start over

Delete `results_rerun/` and `logs/results_rerun/`.
