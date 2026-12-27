python3 fresh.py new fresh/clean.csv one/200 helix/60 piecewise/100
python3 fresh.py new fresh/noise.csv one:0.001/100 piecewise:0.001/100 helix:0.001/40 helix:0.003/40 helix:0.01/40 one:0.0001/60 one:0.003/60 one:0.01/60
python3 fresh.py new fresh/hard.csv "near axis/30" short/30 fold/30 crossing/30 proportional/30 "one sign change/30" "near axis:0.001/30" short:0.001/30 fold:0.001/30 crossing:0.001/30 proportional:0.001/30 "one sign change:0.001/30"
python3 fresh.py new fresh/ambiguous.csv arc/20 "flat spiral/20" "flat piecewise/20" line/20 arc:0.001/20 "flat spiral:0.001/20" "flat piecewise:0.001/20" line:0.001/20
python3 fresh.py new fresh/spline.csv spline/40
M="one/200 piecewise/100 helix/60 spline/40 one:0.0001/60 one:0.001/100 one:0.003/60 one:0.01/60 piecewise:0.001/100 helix:0.001/40 helix:0.003/40 helix:0.01/40"
python3 fresh.py free fresh/free.csv $M
python3 fresh.py 2023 fresh/old.csv $M
