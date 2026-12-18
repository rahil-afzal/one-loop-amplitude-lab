# One-loop scalar EFT amplitudes

Derive and verify the two massless-scalar EFT four-point amplitudes through dimension eight at one loop in the MSbar scheme with renormalization scale mu. Use the pinned conventions in the notation contract. The selected channel is supplied separately; execute exactly its required phases and never derive a channel that is not selected.

Return a JSON plan overview with a Lagrangian, interpretation, strategy, and assumptions. The harness constructs the phase DAG. Do not add, remove, or reorder phases.

Every substep is delta-only: provide only its incremental derivation, do not repeat conventions or accepted checkpoint prose, and end with one compact fenced `checkpoint` JSON object. Put machine-readable, SymPy-parseable expression strings under `expressions`; include only fields produced in that substep. Optional intermediate keys are `tree`, `loop_s`, `loop_t`, `loop_u`, `uv_pole_bare`, `counterterm_msbar`, and `counterterm_uv_pole`. Keep prose outside the JSON. Do not use dispersion relations, forward limits, heavy fields, matching, or UV cross sections.

## Phase 1 — `eft_basis_and_lagrangian` (always)

Follow pinned conventions verbatim; never rescale or substitute textbook signs.

Construct the crossing-symmetric tree-level on-shell basis through dimension eight using `s+t+u=0`:

- Dim-4: `A1_4_tree=c1_4`, `A2_4_tree=c2_4`, `A12_4_tree=c12_4`.
- Dim-6: `A1_6_tree=A2_6_tree=0`, `A12_6_tree=c12_6*t`.
- Dim-8: `A1_8_tree=c1_8*(s**2+t**2+u**2)`, `A2_8_tree=c2_8*(s**2+t**2+u**2)`, `A12_8_tree=c12_su_8*(s**2+u**2)+c12_t_8*t**2`.

Translate this basis to a normalized two-scalar EFT Lagrangian, state the operator normalizations, and verify that its four-point Feynman rules reproduce every tree amplitude above, including the vanishing identical-scalar dim-6 amplitudes.

## Phase 2 — `one_loop_amplitude_A1` (when channel is `both` or `A1`)

Follow pinned conventions verbatim; never rescale or substitute textbook signs.

Use the nested substeps `A1_dim4`, `A1_dim6`, `A1_dim8` in order. Derive the tree plus one-loop amplitude at each order. The dim-6 result is UV-finite. Include `beta1_4` at dim-4 and `beta1_8` at dim-8. The dim-8 result must account for derivative-vertex tensor reduction, UV pole subtraction, and finite rational terms. Put the full expressions in `A1_4`, `A1_6`, and `A1_8`; put beta functions in `beta1_4` and `beta1_8`. The dim-8 substep is marked `consensus: true`.

## Phase 3 — `one_loop_amplitude_A12` (when channel is `both` or `A12`)

Follow pinned conventions verbatim; never rescale or substitute textbook signs.

Use the nested substeps `A12_dim4`, `A12_dim6`, `A12_dim8` in order. Keep the `s`-, `u`-, and `t`-channel loop contributions identifiable. Use `-log(-t/mu2)` in the dim-4 `t`-channel term. Include the full `s^2`, `u^2`, `st`, `ut`, and `t^2` structures at dim-8, the one-loop counterterms, and `beta12_su_8` and `beta12_t_8`. The coefficient multiplying `c12_t_8` in the finite `t^2` term is `(c1_4+c2_4)*c12_t_8`; use the RG-consistent sign of the `st*log(-s/mu2)` term. Put full expressions in `A12_4`, `A12_6`, and `A12_8`; put the one-loop beta functions in `beta12_4`, `beta12_6`, `beta12_su_8`, and `beta12_t_8`. The dim-8 substep is marked `consensus: true`.

For each amplitude checkpoint, include the beta functions needed at its order. Use only `s`, `t`, `u`, `mu2`, `pi`, and the documented Wilson-coefficient names in expression strings. Do not include symbolic poles in final expressions.
