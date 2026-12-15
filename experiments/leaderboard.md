# 実験結果の一覧（自動生成: experiments/build_leaderboard.py）

誤差は「別々の写真に写った 2 点の距離」の中央値（cm）。judge_* は pub_bench.py の配置判定（危険誤判定率・即断率）。空欄は記録なし。

| run | dataset | n_views | input_mode | cross_05_15_cm | cross_15_30_cm | cross_30p_cm | scale_err_pct | view_scale_spread_pct | quality_level | disagreement_mm | overlap | structure_ok | observed_edge_ratio | judge_crit_uncal | judge_act_uncal | judge_crit_cal1 | judge_act_cal1 | sec_inference | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1_posed/none | arcore |  |  |  |  |  |  |  | poor | 11.8 | 0.934 | True | 0.4 |  |  |  |  |  | room |
| p1_posed/pose | arcore |  |  |  |  |  |  |  | poor | 35.6 | 0.606 | True | 0.375 |  |  |  |  |  | room |
| arkit_42444946_16_photo | arkitscenes | 16 |  |  |  |  |  |  | poor | 50.4 | 0.252 |  |  |  |  |  |  | 585.5 | arkit_eval |
| arkit_42444946_16_pose | arkitscenes | 16 |  |  |  |  |  |  | poor | 55.8 | 0.365 |  |  |  |  |  |  | 509.8 | arkit_eval |
| arkit_42444946_16_pose_C | arkitscenes |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | arkit_eval |
| arkit_42444946_16_pose_G | arkitscenes |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | arkit_eval |
| arkit_42444946_w30_photo | arkitscenes | 16 |  |  |  |  |  |  | poor | 30.6 | 0.657 |  |  |  |  |  |  | 492.8 | arkit_eval |
| arkit_42444946_w30_pose | arkitscenes | 16 |  |  |  |  |  |  | poor | 21.5 | 0.886 |  |  |  |  |  |  | 491.3 | arkit_eval |
| arkit_42444946_w30_pose_C | arkitscenes |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | arkit_eval |
| arkit_42444946_w30_pose_G | arkitscenes |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | arkit_eval |
| frame_select/arkit_even_photo | arkitscenes | 16 |  | 76.3 | 71.3 | 163.1 | -21.05 | 21.9 | poor | 50.4 | 0.252 |  |  |  |  |  |  | 709.5 | eval |
| frame_select/arkit_even_pose | arkitscenes | 16 |  | 13.1 | 25.1 | 28.8 | -3.35 | 16.7 | poor | 55.8 | 0.365 |  |  |  |  |  |  | 548.7 | eval |
| frame_select/arkit_even_pose_s3 | arkitscenes | 16 |  | 19.0 | 34.0 | 51.8 | -11.95 | 15.9 | poor | 45.9 | 0.364 |  |  |  |  |  |  | 746.5 | eval |
| frame_select/arkit_even_pose_s6 | arkitscenes | 16 |  | 15.2 | 24.9 | 32.6 | -6.52 | 17.1 | poor | 50.8 | 0.323 |  |  |  |  |  |  | 771.6 | eval |
| frame_select/arkit_mixed_photo | arkitscenes | 16 |  | 91.9 | 70.8 | 194.0 | -26.7 | 33.4 | poor | 47.2 | 0.323 |  |  |  |  |  |  | 494.3 | eval |
| frame_select/arkit_mixed_pose | arkitscenes | 16 |  | 23.1 | 30.1 | 26.6 | 3.04 | 26.3 | poor | 49.3 | 0.276 |  |  |  |  |  |  | 564.9 | eval |
| frame_select/arkit_mixed_pose_s3 | arkitscenes | 16 |  | 10.7 | 16.4 | 22.8 | -2.43 | 16.0 | poor | 51.8 | 0.387 |  |  |  |  |  |  | 768.2 | eval |
| frame_select/arkit_mixed_pose_s6 | arkitscenes | 16 |  | 13.7 | 16.5 | 24.6 | -0.03 | 16.9 | poor | 51.2 | 0.407 |  |  |  |  |  |  | 735.6 | eval |
| frame_select/arkit_overlap_photo | arkitscenes | 16 |  | 93.8 | 74.0 | 187.5 | -28.08 | 26.4 | poor | 53.9 | 0.235 |  |  |  |  |  |  | 719.1 | eval |
| frame_select/arkit_overlap_pose | arkitscenes | 16 |  | 26.7 | 31.2 | 32.9 | -4.13 | 24.9 | poor | 51.8 | 0.274 |  |  |  |  |  |  | 552.9 | eval |
| frame_select/arkit_overlap_pose_s3 | arkitscenes | 16 |  | 14.6 | 18.3 | 27.4 | -5.32 | 13.7 | poor | 47.3 | 0.305 |  |  |  |  |  |  | 763.9 | eval |
| frame_select/arkit_overlap_pose_s6 | arkitscenes | 16 |  | 16.1 | 17.6 | 20.6 | -1.31 | 14.6 | poor | 54.1 | 0.257 |  |  |  |  |  |  | 756.1 | eval |
| home_arcore13 | home |  |  |  |  |  |  |  |  |  |  | True | 0.5 |  |  |  |  |  | room |
| home_chunk_a | home |  |  |  |  |  |  |  | good | 7.1 | 0.957 | True | 0.5 |  |  |  |  |  | room |
| home_1012 | home_1012 |  |  |  |  |  |  |  | good | 8.4 | 0.99 | True | 0.5 |  |  |  |  |  | room |
| home_1012_avg | home_1012 |  |  |  |  |  |  |  | good | 8.4 | 0.99 | True | 0.5 |  |  |  |  |  | room |
| home_1012_n2 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.333 |  |  |  |  |  | room |
| home_1012_n2_f23 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.5 |  |  |  |  |  | room |
| home_1012_n2_f40 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.5 |  |  |  |  |  | room |
| home_1012_n3 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.5 |  |  |  |  |  | room |
| home_1012_n4 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.5 |  |  |  |  |  | room |
| home_1012_n4_k | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.4 |  |  |  |  |  | room |
| home_1012_n6 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.25 |  |  |  |  |  | room |
| home_1012_n8 | home_1012 |  |  |  |  |  |  |  |  |  |  | True | 0.5 |  |  |  |  |  | room |
| home_1012_s_a | home_1012 |  |  |  |  |  |  |  | poor | 12.8 | 0.821 | True | 0.5 |  |  |  |  |  | room |
| home_1012_s_b | home_1012 |  |  |  |  |  |  |  | poor | 7.5 | 0.841 | True | 0.5 |  |  |  |  |  | room |
| home_1012_s_c | home_1012 |  |  |  |  |  |  |  | poor | 13.2 | 0.771 | True | 0.25 |  |  |  |  |  | room |
| home_1012_s_d | home_1012 |  |  |  |  |  |  |  | poor | 13.4 | 0.748 | True | 0.5 |  |  |  |  |  | room |
| frame_select/tum_even_photo | tum | 16 |  | 4.2 | 13.7 | 49.4 | 0.21 | 8.3 | poor | 32.5 | 0.678 |  |  |  |  |  |  | 560.4 | eval |
| frame_select/tum_even_pose | tum | 16 |  | 3.7 | 5.1 | 7.4 | -0.72 | 3.2 | poor | 21.7 | 0.72 |  |  |  |  |  |  | 523.9 | eval |
| frame_select/tum_even_pose_s3 | tum | 16 |  | 3.6 | 5.6 | 11.3 | -0.92 | 5.0 | poor | 25.4 | 0.696 |  |  |  |  |  |  | 557.4 | eval |
| frame_select/tum_even_pose_s6 | tum | 16 |  | 3.4 | 4.7 | 9.3 | -0.21 | 2.9 | poor | 23.0 | 0.665 |  |  |  |  |  |  | 543.4 | eval |
| frame_select/tum_mixed_photo | tum | 16 |  | 5.4 | 9.7 | 33.7 | -2.27 | 8.4 | poor | 40.9 | 0.484 |  |  |  |  |  |  | 630.6 | eval |
| frame_select/tum_mixed_pose | tum | 16 |  | 4.4 | 6.6 | 20.9 | -2.75 | 6.9 | poor | 38.3 | 0.632 |  |  |  |  |  |  | 576.6 | eval |
| frame_select/tum_mixed_pose_s3 | tum | 16 |  | 3.9 | 6.7 | 20.3 | -3.53 | 5.2 | poor | 32.8 | 0.673 |  |  |  |  |  |  | 830.6 | eval |
| frame_select/tum_mixed_pose_s6 | tum | 16 |  | 4.7 | 9.2 | 16.6 | -2.76 | 7.2 | poor | 31.8 | 0.635 |  |  |  |  |  |  | 731.4 | eval |
| frame_select/tum_overlap_photo | tum | 16 |  | 7.8 | 17.3 | 23.8 | 2.68 | 13.8 | poor | 40.0 | 0.488 |  |  |  |  |  |  | 612.9 | eval |
| frame_select/tum_overlap_pose | tum | 16 |  | 4.1 | 6.0 | 9.3 | -0.53 | 6.5 | poor | 35.0 | 0.596 |  |  |  |  |  |  | 27584.2 | eval |
| frame_select/tum_overlap_pose_s3 | tum | 16 |  | 4.1 | 5.4 | 9.0 | -0.69 | 5.5 | poor | 35.2 | 0.599 |  |  |  |  |  |  | 514.4 | eval |
| frame_select/tum_overlap_pose_s6 | tum | 16 |  | 3.5 | 5.2 | 9.3 | -0.97 | 3.3 | poor | 34.1 | 0.582 |  |  |  |  |  |  | 523.5 | eval |
| tum_chain_merged | tum |  |  |  |  |  |  |  | poor | 18.8 | 0.954 | True | 0.875 |  |  |  |  |  | room |
| tum_half16_da3base_photo | tum | 16 |  | 66.5 | 66.5 | 297.8 | -60.9 | 43.1 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_da3base_pose | tum | 16 |  | 3.5 | 3.5 | 21.9 | 2.9 | 29.6 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_da3metric | tum |  |  |  |  |  | -14.2 | 32.4 |  |  |  |  |  |  |  |  |  |  | tum_size |
| tum_half16_da3nested_photo | tum | 16 |  | 6.9 | 6.9 | 25.5 | -7.6 | 6.4 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_da3nested_pose | tum | 16 |  | 2.0 | 2.0 | 13.8 | -3.0 | 15.7 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_depth | tum | 16 | depth | 2.0 | 2.0 | 2.2 | 2.3 | 2.7 | poor | 24.9 | 0.72 | True | 0.5 |  |  |  |  | 830.8 | tum_cross+tum_size+tum_eval+room |
| tum_half16_pose | tum | 16 | pose | 4.3 | 4.3 | 13.4 | 0.0 | 16.4 | poor | 29.0 | 0.73 | True | 0.5 |  |  |  |  | 768.5 | tum_cross+tum_size+tum_eval+room |
| tum_half16_pose_B | tum | 16 |  | 3.8 | 3.8 | 14.9 | 0.0 | 16.4 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_pose_C | tum | 16 |  | 7.1 | 7.1 | 35.2 | -4.7 | 37.8 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_pose_every3 | tum | 16 | pose | 5.9 | 5.9 | 16.7 | 1.8 | 29.0 | poor | 30.9 | 0.68 | True | 0.3 |  |  |  |  | 547.6 | tum_cross+tum_size+tum_eval+room |
| tum_half16_pose_noisy | tum | 16 | pose | 6.5 | 6.5 | 11.2 | 2.9 | 20.2 | poor | 28.4 | 0.71 | True | 0.556 |  |  |  |  | 1010.8 | tum_cross+tum_size+tum_eval+room |
| tum_half16_pose_noisy_B | tum | 16 |  | 6.0 | 6.0 | 10.9 | 2.9 | 20.2 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_half16_pose_noisy_C | tum | 16 |  | 8.9 | 8.9 | 41.5 | -5.5 | 51.3 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_loop20_da3nested_pose | tum | 20 |  | 1.5 | 1.5 | 7.9 | -2.1 | 6.0 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_loop20_pose | tum | 20 | pose | 3.5 | 3.5 | 12.3 | 1.0 | 27.7 | poor | 18.3 | 0.697 | True | 0.615 |  |  |  |  | 1055.2 | tum_cross+tum_size+tum_eval+room |
| tum_loop20_pose_noisy | tum | 20 | pose | 6.6 | 6.6 | 12.5 | 3.0 | 32.3 | poor | 27.8 | 0.681 | False |  |  |  |  |  | 711.6 | tum_cross+tum_size+tum_eval |
| tum_loop20_pose_noisy_C | tum | 20 |  | 9.9 | 9.9 | 21.6 | -1.0 | 58.8 |  |  |  |  |  |  |  |  |  |  | tum_cross+tum_size |
| tum_room_12 | tum | 12 |  | 6.3 | 6.3 | 116.1 | -0.4 | 28.1 | poor | 27.9 | 0.62 | True | 0.55 |  |  |  |  | 442.7 | tum_cross+tum_size+tum_eval+room |
| tum_room_dense10 | tum | 12 |  | 3.1 | 3.1 | 6.6 | -0.9 | 7.8 | poor | 12.0 | 0.874 | False |  |  |  |  |  | 390.5 | tum_cross+tum_size+tum_eval |
| tum_room_half16 | tum | 16 |  | 6.6 | 6.6 | 25.7 | 2.3 | 36.3 | poor | 29.0 | 0.698 | True | 0.636 |  |  |  |  | 623.2 | tum_cross+tum_size+tum_eval+room |
| tum_room_loop20 | tum | 20 |  | 3.8 | 3.8 | 40.0 | 0.9 | 33.5 | poor | 26.8 | 0.662 | True | 0.227 |  |  |  |  | 968.6 | tum_cross+tum_size+tum_eval+room |
| pub_bench_20261211/base16 | tum_fr1_room | 16 | pose_noisy | 7.3 | 7.3 | 8.8 | 1.04 | 8.0 | poor | 32.4 | 0.71 | True | 0.364 | 0.0022 | 0.0027 | 0.0288 | 0.0438 | 308.4 | metrics+room |
| pub_bench_20261211/blur16 | tum_fr1_room | 16 | pose_noisy | 8.6 | 10.1 | 10.9 | 0.64 | 9.1 | poor | 33.0 | 0.685 | True | 0.405 | 0.0016 | 0.0029 | 0.046 | 0.074 | 290.0 | metrics+room |
| pub_bench_20261211/colab/n12_s3 | tum_fr1_room | 12 | pose_noisy | 7.2 | 9.5 | 13.7 | 1.25 | 11.9 | poor | 37.8 | 0.524 | True | 0.249 | 0.0089 | 0.0069 | 0.0286 | 0.0733 | 8.5 | metrics+room |
| pub_bench_20261211/colab/n12_s6 | tum_fr1_room | 12 | pose_noisy | 6.3 | 7.0 | 13.4 | -0.02 | 9.3 | poor | 34.1 | 0.505 | True | 0.242 | 0.0013 | 0.0009 | 0.0104 | 0.0157 | 7.8 | metrics+room |
| pub_bench_20261211/colab/n16_s3 | tum_fr1_room | 16 | pose_noisy | 7.5 | 8.5 | 12.7 | 0.12 | 10.0 | poor | 35.4 | 0.678 | False |  | 0.0029 | 0.0073 | 0.0375 | 0.1438 | 10.7 | metrics |
| pub_bench_20261211/colab/n16_s6 | tum_fr1_room | 16 | pose_noisy | 6.8 | 7.4 | 10.5 | 1.2 | 7.5 | poor | 36.4 | 0.639 | False |  | 0.0031 | 0.0049 | 0.0583 | 0.1241 | 10.3 | metrics |
| pub_bench_20261211/colab/n24_s3 | tum_fr1_room | 24 | pose_noisy | 6.2 | 7.2 | 8.9 | 1.05 | 8.3 | poor | 28.9 | 0.703 | True | 0.588 | 0.0008 | 0.0013 | 0.0158 | 0.0398 | 15.8 | metrics+room |
| pub_bench_20261211/colab/n24_s6 | tum_fr1_room | 24 | pose_noisy | 6.0 | 7.1 | 9.2 | 0.37 | 9.1 | poor | 30.9 | 0.746 | False |  | 0.004 | 0.007 | 0.0451 | 0.1129 | 15.7 | metrics |
| pub_bench_20261211/colab/n8_s3 | tum_fr1_room | 8 | pose_noisy | 8.2 | 12.6 | 37.7 | -4.88 | 19.1 | poor | 37.9 | 0.296 | False |  | 0.0014 | 0.0308 | 0.0675 | 0.2108 | 5.6 | metrics |
| pub_bench_20261211/colab/n8_s6 | tum_fr1_room | 8 | pose_noisy | 6.7 | 7.8 | 11.2 | 0.84 | 10.1 | poor | 41.5 | 0.438 | True | 0.272 | 0.0029 | 0.0032 | 0.018 | 0.0671 | 5.7 | metrics+room |
| pub_bench_20261211/colab/th10_s0 | tum_fr1_room | 19 | pose_noisy | 6.4 | 7.6 | 9.8 | 1.67 | 10.3 | poor | 37.2 | 0.639 | True | 0.449 | 0.001 | 0.0008 | 0.0061 | 0.0093 | 12.7 | metrics+room |
| pub_bench_20261211/colab/th10_s3 | tum_fr1_room | 17 | pose_noisy | 6.0 | 7.7 | 10.5 | 0.64 | 7.7 | poor | 37.3 | 0.594 | True | 0.523 | 0.0011 | 0.0008 | 0.0031 | 0.0101 | 11.0 | metrics+room |
| pub_bench_20261211/colab/th10_s6 | tum_fr1_room | 18 | pose_noisy | 6.1 | 6.5 | 10.0 | -0.31 | 7.1 | poor | 35.7 | 0.63 | True | 0.461 | 0.0012 | 0.0009 | 0.0069 | 0.012 | 11.8 | metrics+room |
| pub_bench_20261211/colab/th20_s0 | tum_fr1_room | 23 | pose_noisy | 6.7 | 8.5 | 13.3 | -1.27 | 9.5 | poor | 31.5 | 0.752 | True | 0.519 | 0.0022 | 0.0034 | 0.0061 | 0.0477 | 15.6 | metrics+room |
| pub_bench_20261211/colab/th20_s3 | tum_fr1_room | 23 | pose_noisy | 6.1 | 6.7 | 12.1 | -1.13 | 9.4 | poor | 35.1 | 0.746 | True | 0.775 | 0.0022 | 0.0031 | 0.0107 | 0.0467 | 15.5 | metrics+room |
| pub_bench_20261211/colab/th20_s6 | tum_fr1_room | 22 | pose_noisy | 6.4 | 7.9 | 15.4 | -2.3 | 9.1 | poor | 30.9 | 0.742 | True | 0.742 | 0.0023 | 0.0034 | 0.0294 | 0.0638 | 14.7 | metrics+room |
| pub_bench_20261211/colab/th30_s0 | tum_fr1_room | 28 | pose_noisy | 5.9 | 7.2 | 11.5 | -0.6 | 8.5 | poor | 29.5 | 0.823 | False |  | 0.0044 | 0.0081 | 0.0164 | 0.1098 | 18.7 | metrics |
| pub_bench_20261211/colab/th30_s3 | tum_fr1_room | 29 | pose_noisy | 5.5 | 6.3 | 10.7 | -0.84 | 8.3 | poor | 29.5 | 0.825 | True | 0.656 | 0.0024 | 0.003 | 0.0359 | 0.0533 | 19.2 | metrics+room |
| pub_bench_20261211/colab/th30_s6 | tum_fr1_room | 27 | pose_noisy | 5.0 | 6.4 | 12.1 | -1.51 | 8.7 | poor | 31.6 | 0.823 | True | 0.683 | 0.0029 | 0.0031 | 0.039 | 0.0435 | 18.3 | metrics+room |
| pub_bench_20261211/colab/th45_s0 | tum_fr1_room | 40 | pose_noisy | 5.2 | 6.3 | 11.5 | -1.0 | 7.9 | poor | 25.7 | 0.909 | True | 0.594 | 0.0033 | 0.0036 | 0.0165 | 0.0324 | 29.7 | metrics+room |
| pub_bench_20261211/colab/th45_s3 | tum_fr1_room | 40 | pose_noisy | 5.0 | 5.8 | 11.3 | -1.25 | 8.2 | poor | 26.0 | 0.914 | False |  | 0.0044 | 0.0078 | 0.0193 | 0.0943 | 30.2 | metrics |
| pub_bench_20261211/colab/th45_s6 | tum_fr1_room | 40 | pose_noisy | 5.5 | 6.8 | 14.4 | -2.12 | 8.1 | poor | 25.9 | 0.916 | True | 0.569 | 0.0022 | 0.0037 | 0.0072 | 0.0293 | 30.1 | metrics+room |
| pub_bench_20261211/exposure16 | tum_fr1_room | 16 | pose_noisy | 7.1 | 7.7 | 10.0 | 2.07 | 9.4 | poor | 32.2 | 0.702 | True | 0.389 | 0.0018 | 0.0023 | 0.0151 | 0.0471 | 284.0 | metrics+room |
| pub_bench_20261211/missing_wall16 | tum_fr1_room | 16 | pose_noisy | 7.9 | 9.6 | 16.2 | -1.21 | 11.7 | poor | 30.4 | 0.622 | True | 0.389 | 0.0026 | 0.0028 | 0.0184 | 0.0527 | 296.7 | metrics+room |
| pub_bench_20261211/n12 | tum_fr1_room | 12 | pose_noisy | 7.0 | 9.0 | 13.7 | 2.84 | 13.2 | poor | 34.6 | 0.616 | True | 0.459 | 0.0021 | 0.0031 | 0.0246 | 0.0422 | 202.6 | metrics+room |
| pub_bench_20261211/n24 | tum_fr1_room | 24 | pose_noisy | 6.3 | 7.4 | 11.2 | 1.83 | 8.8 | poor | 27.6 | 0.72 | True | 0.649 | 0.0012 | 0.0019 | 0.0105 | 0.0343 | 494.1 | metrics+room |
| pub_bench_20261211/n8 | tum_fr1_room | 8 | pose_noisy | 9.8 | 17.5 | 34.9 | -6.3 | 18.3 | poor | 33.7 | 0.212 | True | 0.373 | 0.0009 | 0.0061 | 0.0743 | 0.1849 | 127.2 | metrics+room |
| pub_bench_20261211/ov16 | tum_fr1_room | 16 | pose_noisy | 6.2 | 9.0 | 13.7 | 0.77 | 9.3 | poor | 42.3 | 0.561 | True | 0.505 | 0.0079 | 0.0058 | 0.0182 | 0.0407 | 292.9 | metrics+room |
| app_chunk_check |  |  |  |  |  |  |  |  | poor | 15.0 | 0.928 | True | 0.5 |  |  |  |  |  | room |
| vggt_room |  |  |  |  |  |  |  |  |  |  |  | True | 0.917 |  |  |  |  |  | room |
