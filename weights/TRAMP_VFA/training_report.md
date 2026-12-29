# Hyperpolarized 13C MRI Analysis Demo Summary

**Generator Name:** TwoCompartmentHPDataGeneratorPhysio

**Date:** 2026-05-21 18:11:14

## Dataset
Total samples: 1000000
Training samples: 700000
Validation samples: 150000
Test samples: 150000
SNR Range: 2.0 - 100.0
## Configuration
NUM_TIME_POINTS: 16
SCAN_TR=2.0
PYR_FA_SCHEDULE: [14.4775, 14.9632, 15.5014, 16.1021, 16.7787, 17.5484, 18.4349, 19.4712, 20.7048, 22.2077, 24.0948, 26.5651, 30.0, 35.2644, 45.0, 90.0]
LAC_FA_SCHEDULE: [14.4775, 14.9632, 15.5014, 16.1021, 16.7787, 17.5484, 18.4349, 19.4712, 20.7048, 22.2077, 24.0948, 26.5651, 30.0, 35.2644, 45.0, 90.0]
TRAINING_PEAK: 2.021959
## Parameter Ranges
kPL Range: 0.001 - 0.200 s^-1
kVE Range: 0.010 - 0.300 s^-1
vB Range: 0.005 - 0.200

T1p Range: 20.000 - 60.000 s
T1l Range: 15.000 - 55.000 s

## Calibration Meta
P_train: 1.049295500755325
percentile: 99.9
pyr_channel: 0
min_peak: 1e-06
protocol_name: TRAMP_VFA
AIF_TYPE: Measured
## Training
Max epochs: 1000
Actual epochs trained: 1000
Early stopping patience: 50
Early stopping triggered: No
Best validation loss: 0.001748
Final training loss: 0.001814
Initial learning rate: 0.001
Training time: 1931.00 seconds
Test R² for kpl: 0.830Test R² for kve: 0.553Test R² for vb:  0.505
=== X_raw Statistics ===
Maximum: 2.021959
Minimum: -1.272738
Mean: 0.076010
Shape: (1000000, 32)

=== X_norm Statistics ===
Maximum: 4.669982
Minimum: -3.383357
Mean: 0.223640
Shape: (1000000, 32)
