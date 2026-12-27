python3 compare.py new results/new_clean.csv sign/100 positive/100 helix/60
python3 compare.py new results/new_noise.csv sign:0.0001/30 positive:0.0001/30 sign:0.001/30 positive:0.001/30 sign:0.003/30 positive:0.003/30 sign:0.01/30 positive:0.01/30 helix:0.001/40 helix:0.003/40 helix:0.01/40
python3 compare.py new results/new_spline.csv spline/40
python3 compare.py new results/new_piecewise.csv piecewise/100
python3 compare.py new results/new_piecewise_noise.csv piecewise:0.001/40
python3 compare.py new results/new_hand.csv hand/40
python3 sampling.py
python3 known_count.py
python3 proportional.py
