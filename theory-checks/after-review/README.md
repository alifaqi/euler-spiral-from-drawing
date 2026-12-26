# Checks made after two reviews by a second AI system (GPT-6.3 Astra)

Each point of its reports was tested before the text of the paper was changed.

- `symbolic.py`: frame equations behind Lemma A (real and imaginary end), Darboux vector, the helix example, spinor identity in Lemma 2.
- `far_error_orders.py`: error orders of Lemma 1 (types G, P, Q) and of the imaginary end in Case C. The printed scaled errors should stay bounded.
- `cylinder_formula.py`: connection formula DLMF 12.2.19 and Lemma 2.
- `straight_path.py`: number of flat spirals with a given straight drawing that turns back.
- `piecewise_examples.py`: the examples after the proof of Theorem 3.
- `second-round/second_round.py`: the straight path with five turns, logarithms in L and Phi, the rescaled tail in Case A, the ratio formula in Proposition 5, fold symmetry.
- `second-round/lz8.log`: the eight spirals of check (a) with their parameters and deviations from Lemma 2 (computed with `../global/asymptotics.py`).
