# From Attitude Forecasts to Fault Alarms in Fixed-Wing Flight Telemetry

## Reading the records

CSV files use UTF-8, a header, commas and decimal points. The two largest CPU files are gzip-compressed CSV. Time is in seconds from the beginning of each sequence. The identifier row is a zero-based ALFA decision index. There are 4625 decisions in 46 sequences, including 766 decisions during 36 labeled events. The field y is one during a fault. A missing onset denotes a sequence without a fault. Scores are classifier outputs in [0,1]. They have no certified probabilistic or safety interpretation.

## Original ranking experiment on the Jetson

* ranking_scores.csv has 27 model columns. Each decision occurs once per seed (17, 41 and 83). The training fold contains four of the five days. For the example in the introduction, select sequence 2018-09-11-14-41-51_elevator_failure at t = 119 and 123, and average the kumo column over seeds. Join on row to attitude.csv for the measured and predicted angle changes.
* attitude.csv contains observed, ridge, cat (CatBoost), mlp and kumo changes in degrees for each of three angles. Columns lo and hi are Kumo quantiles 0.1 and 0.9. The same reference forecasts were used across detector seeds. error.csv and residual_only.csv give errors by day and rank performance of the absolute forecast error.
* orin_daily.csv has 27 × 5 × 3 AP and ROC results. orin_aggregate.csv gives averages by model and day. Compute AP within each day and seed before averaging. Average precision across all pooled decisions is a different quantity.
* Unprefixed encoder models use the pooled external pretraining. plain omits physical context, linear uses only encoder outputs, history supplies past-channel standard deviations, embed uses a row representation, late adds Kumo at the readout, and response is the physical Kumo control. phys_ denotes other physical readouts. logs_ uses ArduLogs alone, alfa_ uses 240 updates on the training days, and equal_ uses 720 updates on those days. The LSTM and TCN baselines are supervised. See Table S4 for the complete grouping.
* original_history.csv contains all 504 retained minibatch records. Both is the external pool. The exclude field identifies the held-out day in local pretraining. The objective is 0.9 times mse plus 0.1 times reg. The spread sd is a mean over 16 coordinates. There is no original validation series.

## Alarm experiment

* cal_oof.csv uses different fits with three training days, one calibration day and one test day. Each cut_ column is the 99.5th percentile of negative scores on the calibration day. Evaluate transitions in time order within a sequence, including an initial high state. Count a new warning only when a previously inactive alarm rises. Never apply these thresholds to ranking_scores.csv.
* cal_events.csv supplies counts and detection delay by model, seed and sequence. cal_metrics.csv pools the 3859 one-second negative decisions in each rotation of all five test folds. FA_h counts transitions per negative hour. early counts events detected within three seconds of the first positive flag. strict additionally excludes transitions immediately following an unscored interval. delay_hit is the median over detected event and seed pairs.
* event_index.csv links the 36 E and S identifiers in Fig. S3 to sequence names and onset times. E denotes an engine fault and S a control-surface fault. The figure shows ranking scores. timing.csv includes warm-up records. Retain only warmup = 0 for the 48 measured invocations per model. orin_versions.txt records the original environment.

## Separate CPU experiments

* cpu_history.csv gives 1110 training and validation measurements across 75 refits. cpu_summary.csv supplies the mean curves. Compare loss only within an objective. Predictor MSE uses nominal examples. LSTM and TCN cross-entropy uses labeled examples. iteration_check.csv tests the attitude MLP epoch limit.
* matched_rank.csv.gz contains all three matched seeds plus seeds 101 through 117 for random_mlp only. Empty cells in the other model columns for those seeds are intentional. local denotes ALFA, external denotes pooled pretraining, random denotes frozen random weights, direct omits the trained predictor, and physical uses no temporal branch. matched_daily.csv gives seed and day estimates. matched_aggregate.csv uses only seeds 17, 41 and 83. paired.csv contains resampling results for both experiments. Names with encoder prefixes random, local, physical or external refer to the CPU study.
* matched_cal.csv.gz contains calibration and test scores. Use day = test_day for evaluation and the remaining day for calibration in each fold. thresholds.csv and alarm_sweep.csv cover six quantiles. cpu_events.csv reports per-sequence outcomes at 0.995. environment.txt records the CPU environment.

All analyses are retrospective. Common aircraft, dates and overlapping sequences limit independence. This archive contains derived research results. Original sources and persistent identifiers appear in the paper.
