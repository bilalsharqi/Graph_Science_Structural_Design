# From graph science to damage-tolerant design of lattice structures

Code and data of the paper "From graph science to damage-tolerant design of lattice structures" by Bilal Sharqi,
Itai Silber, Carlos E. S. Cesnik and Nicholas A. Kotov (University of Michigan).

The paper treats a lattice structure as a graph and uses graph tools to design it. The current through the lattice as
an electrical network shows where the load goes. A pin-jointed model built on the graph Laplacian, the GT surrogate
FEM, replaces most frame FEM analyses in the design. A graph estimate ranks every joint hit by how close it brings the
damaged lattice to failure, so the FEM analyzes only the few joint hits that matter. The test structure is the lattice
wingbox of a light aircraft under 183 design load cases.

This repository holds the package, three short demos, every study of the paper with its records, and the summary that
gathers the numbers of the paper from these records.

## What you need

- Python 3.12 or 3.13 with numpy 2.2.6, scipy 1.15.3, networkx 3.4.2 and matplotlib 3.10.3 (the versions that made
  the records).
- Any laptop or desktop. No GPU and no special hardware. Every script runs on one processor core.
- Tested on Linux (x86-64 with Python 3.13 and ARM64 with Python 3.12). The tests, the demos and single studies also
  run on Windows and macOS. The commands of the full rerun are written for Linux and macOS, and on Windows they run in
  WSL.

## Install

With conda (Miniconda), about two minutes.

```
git clone https://github.com/bilalsharqi/Graph_Science_Structural_Design.git
cd Graph_Science_Structural_Design
conda env create -f environment.yml
conda activate graph-lattice
```

With pip, `pip install -r requirements.txt` in a Python 3.12 or 3.13 environment does the same.

To check the installation, run the tests of the package (about one minute).

```
python tests/test_package.py
```

The last line should read "All tests passed." On some processors the test first prints notes that a Voronoi lattice
built there differs slightly from the saved one. The studies use the saved lattices, so these notes do not affect
the results.

## Demos

Each demo is a short script that reads top to bottom. It makes one point of the paper on the square lattice wingbox
and prints its results and saves a figure in `demo/output/`. The printed output of each demo on our computer is in
`demo/expected_output/`. The masses, the
counts and the correlations should be the same on your computer, and the times depend on the computer.

| Demo | What it shows | Run time |
|---|---|---|
| `python demo/1_graph_against_fem.py` | The GT surrogate FEM gives the member forces of the frame FEM, and the electrical current follows the FEM stress | a few seconds |
| `python demo/2_joint_hits.py` | The graph estimate finds the joint hits that make the wingbox fail, checked with FEM analyses of a sample of joint hits | about 2 minutes |
| `python demo/3_design.py` | The design for 183 load cases with the graph tools reaches the mass of the FEM optimization in a fraction of the time | about 2 minutes |

The functions that the demos call are in `demo/tools.py`, one function per step, and they call the package
`latticegraph`.

A speedup printed by a demo comes from one run. The speedups in the paper come from two timing runs
(`studies/timing.py`), so the two differ somewhat. In the timing runs, the graph tools and the short FEM tasks are timed
as a whole. The time of a long FEM task, such as an optimization or the analysis of every damaged state, is the number
of FEM analyses that its study made times the measured time of one FEM analysis of the same design
(`studies/summary.py`).

## The numbers of the paper

The records of every study are in `results/`. One command gathers them into `results/summary.json`, which holds every
number that the paper reports.

```
python studies/summary.py
```

The last lines that it prints are the speedups of the four design studies as the paper reports them.

## Rerun the studies

Each study is one script in `studies/`, numbered in the order of the paper. `docs/reproduce.md` lists, for every figure
and table, the script, its command and its records.

`docs/rerun_everything.md` is the step-by-step guide to rerun every study on a new computer and to compare the rerun
with the saved results of the paper. In short, the rerun writes into its own folder and one command starts every study.

```
export RESULTS_DIR=results_rerun
python studies/run_queue.py studies/all_studies.txt 16
python studies/compare_with_paper.py results_rerun
```

These three commands rerun the designs and analyses and compare them with the paper. The timing runs, the study of
lattices of other fields, the summary and the final comparison come after them (steps 5 to 8 of
`docs/rerun_everything.md`). The rerun is complete when `python studies/compare_with_paper.py results_rerun --final`
reports that every compared value agrees with the paper.

The full set takes about 120 hours of one processor core, about a day with 16 studies at a time. Most of this time goes
to the FEM-only designs for the loss of any joint and to the FEM analyses of every damaged state, which are the
references that the graph tools are compared with. A long study saves its work in `logs/` as it runs, so a study that is
interrupted continues where it stopped.

## Layout

| Path | Content |
|---|---|
| `latticegraph/` | The package. The wingbox and its lattices, the 183 design load cases, the frame FEM, the GT surrogate FEM, the electrical network, the damage model, the graph estimate and the design methods |
| `demo/` | The three demos, their functions (`tools.py`) and their expected output |
| `studies/` | One script per study of the paper, the timing runs, the summary, the list of all studies and the comparison of a rerun with the paper |
| `results/` | The saved results of the paper, one folder per study (JSON with the settings and results of a run, NPZ with its arrays), and `summary.json` |
| `tests/` | Checks of the package against reference outputs |
| `docs/reproduce.md` | Every figure and table of the paper with the study script, command and records behind it |
| `docs/rerun_everything.md` | Step-by-step guide to rerun every study on a new computer |

## Words used in the code and the paper

| Term | Meaning |
|---|---|
| FEM analysis | The frame FEM solution of one structure, intact or damaged, under all 183 load cases (statics, member stresses and frame buckling) |
| GT surrogate FEM | A pin-jointed model of the lattice built on the graph Laplacian, a surrogate of the frame FEM |
| Joint hit | Damage that removes one joint with the members connected to it. The load of the removed joint moves to the surviving joints that were connected to it |
| Graph estimate | The estimate of a damaged lattice with the graph tools, from one FEM analysis of the intact design |
| Multi-fidelity design | A design where the graph models do most of the work and the FEM corrects the physics that the graph models lack |
| Family | One of the three lattices, `square`, `graded_hex` (graded hexagonal) or `voronoi` |

## License and citation

The code is released under the MIT license (`LICENSE`). If you use it, please cite the paper (`CITATION.cff`).
