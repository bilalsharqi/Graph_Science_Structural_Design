# Reproduce the paper

Every number of the paper comes from a record in `results/`. `studies/summary.py` gathers the records into
`results/summary.json`, and `paper/tables.py` and `paper/figures.py` make the tables and figures from the saved results and the
summary. This page lists, for each figure and table, the study script that wrote the records.

`<family>` is `square`, `graded_hex` or `voronoi`. All commands run from the top folder of the repository.

## Main text

| Item | Study script and command | Records |
|---|---|---|
| Fig. 1, the lattice as a network | `python studies/00_illustration.py` | `results/00_illustration/` |
| Fig. 2, graph tools against the FEM | `python studies/03_graph_against_fem.py <family>` | `results/03_graph_against_fem/` |
| SI Section 3, test of the resistance formula | `python studies/04_resistance_after_damage.py <family>` | `results/04_damage_analysis/<family>__resistance` |
| Fig. 2, speedup on lattices of other fields | `python studies/10_other_fields.py <field> <size>` | `results/10_other_fields/` |
| Fig. 3 and Fig. 2B, every joint hit and member fracture | `python studies/04_damage_analysis.py <family> <joints or members> <start> <stop>` | `results/04_damage_analysis/` |
| Fig. 4A, design for many load cases | `python studies/05_design_many_load_cases.py <family> truss183` against `python studies/02_reference_designs.py <family>` | `results/05_design_many_load_cases/`, `results/02_reference_designs/` |
| Fig. 4B, design for the loss of any joint, FEM only | `python studies/06_design_joint_loss_fem.py <family>` | `results/06_design_joint_loss_fem/` |
| Fig. 4B, design for the loss of any joint, multi-fidelity | `python studies/06_design_joint_loss_multifidelity.py <family>` | `results/06_design_joint_loss_multifidelity/` |
| Fig. 4C, lattice generation | `python studies/07_lattice_generation.py <family> fem183`, then `oneshot183`, then `python studies/07_design_generated_lattice.py <family>` | `results/07_lattice_generation/` |
| Fig. 4D, candidate screening | `python studies/08_candidate_screening.py <family> <start> <stop>` | `results/08_candidate_screening/`, lattices in `results/08_candidate_lattices/` |
| Table 1, the four design studies | all of the above and the timing runs | `results/summary.json`, `results/timing/` |

## SI Appendix

| Item | Study script and command | Records |
|---|---|---|
| Fig. S1, the square lattice (file `figS5_lattice.pdf`) | drawn by `paper/figures.py figS5` from the reference design | `results/02_reference_designs/` |
| Fig. S2, the load cases (file `figS1_loads.pdf`) | `python studies/01_load_cases.py` | `results/01_load_cases/` |
| Fig. S3 and Table S5, natural frequencies (file `figS2_modes.pdf`) | `python studies/09_natural_frequencies.py` | `results/09_natural_frequencies/` |
| Table S6, mesh of the frame FEM | `python studies/02_mesh_convergence.py <family>` | `results/02_reference_designs/<family>__mesh` |
| Tables S8 and S9, load paths and other fields | `python studies/03_graph_against_fem.py <family>`, `python studies/10_other_fields.py <field> <size>` | `results/03_graph_against_fem/`, `results/10_other_fields/` |
| Fig. S4, the four design studies (file `figS4_studies.pdf`) | a drawing with numbers from the summary | `results/summary.json` |
| Table S10, design for the loss of any joint | the two scripts of Fig. 4B | as for Fig. 4B |
| Table S11 and Fig. S5, screening with damage (file `figS3_screening.pdf`) | `python studies/08_candidate_screening.py <family> <start> <stop>` | `results/08_candidate_screening/` |
| Table S12, five candidates designed for the loss of any joint | `python studies/08_candidates_joint_loss.py oneshot <family> <start> <stop>`, then `rank`, then `multifidelity square <index>`, then `python studies/08_fem_of_every_joint_hit.py square <index>` | `results/08_candidates_joint_loss/` |
| Tables S13 and S14, times and speedups | `python studies/timing_runner.py <pass> <seconds>` (plan in `studies/timing_plan.txt`) | `results/timing/` |

## Notes

- The frame FEM follows the conventions of MSC Nastran. The natural frequencies were also computed with MSC Nastran
  (solution 103). The input decks are in `results/09_natural_frequencies/nastran/` and the frequencies read from the
  Nastran output are in the saved results `<family>__nastran.json`.
- Each record holds, under `provenance`, the script and the computer that made it. The records were made before the
  scripts and record folders got their present names, so a record names its script by the earlier name. The table below
  gives both. A record can also hold a few fields that the present script no longer writes.
- The times in the saved results were measured on one processor core. A rerun on another computer gives the same designs
  and other times.

## Earlier names in the saved results

| Name in the provenance of a record | Present name |
|---|---|
| `studies/p0_illustration.py` | `studies/00_illustration.py` |
| `studies/p1_loads.py` | `studies/01_load_cases.py` |
| `studies/p2_reference.py` | `studies/02_reference_designs.py` |
| `studies/p2_mesh.py` | `studies/02_mesh_convergence.py` |
| `studies/p3_response.py` | `studies/03_graph_against_fem.py` |
| `studies/p4_scan.py` | `studies/04_damage_analysis.py` |
| `studies/p4_resistance.py` | `studies/04_resistance_after_damage.py` |
| `studies/p5_multicase.py` | `studies/05_design_many_load_cases.py` |
| `studies/p6_failsafe.py` | `studies/06_design_joint_loss_fem.py` |
| `studies/p6_graph_ws.py` | `studies/06_design_joint_loss_multifidelity.py` |
| `studies/p7_generation.py` | `studies/07_lattice_generation.py` |
| `studies/p7_truss.py` | `studies/07_design_generated_lattice.py` |
| `studies/p8_screening.py` | `studies/08_candidate_screening.py` |
| `studies/p8_damage_tolerant.py` | `studies/08_candidates_joint_loss.py` |
| `studies/p8_evidence.py` | `studies/08_fem_of_every_joint_hit.py` |
| `studies/p9_modes.py` | `studies/09_natural_frequencies.py` |
| `studies/p10_fields.py` | `studies/10_other_fields.py` |
| `studies/graph_route.py` | `studies/multifidelity.py` |
