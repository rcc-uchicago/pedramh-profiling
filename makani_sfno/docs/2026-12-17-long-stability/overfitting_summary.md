# Overfitting tests (pre-registered: PREREG.md)

O0 forcing: largest |forcing(2015) - forcing(2049)| = 0
O1 december: OVERFIT; 6 h 1.029 [1.015, 1.047] (null 1.012); 24 h 1.145 [1.131, 1.169] (null 1.008); 72 h 1.380 [1.353, 1.407] (null 1.002)
O1 sd: OVERFIT; 6 h 1.030 [1.017, 1.047] (null 1.013); 24 h 1.148 [1.128, 1.168] (null 1.008); 72 h 1.379 [1.347, 1.410] (null 1.006)
O2 december: GENERALIZES; median error-vs-training / E3SM difference 1.37; held-out / training 1.187
O2 sd: GENERALIZES; median error-vs-training / E3SM difference 1.29; held-out / training 1.210
O3 december: ROBUST; {'STABLE': 73, 'DRIFTING UP': 0, 'DRIFTING DOWN': 0, 'INCONCLUSIVE': 26}; level L/C {'30': 1.0646325589604275, '60': 1.0535845307824154, '75': 1.0583909291263933, '100': 1.0525160581174802}
O3 sd: ROBUST; {'STABLE': 73, 'DRIFTING UP': 0, 'DRIFTING DOWN': 0, 'INCONCLUSIVE': 26}; level L/C {'30': 1.0656272570103305, '60': 1.0668573531270498, '75': 1.0580837174727689, '100': 1.0599325489625635}
O4 december_p2 (+2 K, 8/8 runs): PINNED; TREFHT +0.38 K, TMQ +1.8%, PRECT +1.6%, amp 0.95
O4 december_m2 (-2 K, 8/8 runs): PINNED; TREFHT -0.38 K, TMQ -1.7%, PRECT -1.6%, amp 0.93
O4 sd_p2 (+2 K, 8/8 runs): PINNED; TREFHT +0.30 K, TMQ +1.2%, PRECT +1.6%, amp 0.85
