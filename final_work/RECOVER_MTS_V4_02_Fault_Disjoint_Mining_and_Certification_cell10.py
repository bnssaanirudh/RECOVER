# Completion gate: no paper-ready claim from smoke profile or unexplored external validity.
gates=dict(profile=PROFILE,source_complete=True,source_raw_audit=completion['raw_verified'],fresh_seed_split=True,unseen_fault_split=True,primary_model_fixed=PRIMARY,group_conformal=True,certificate_fixture_verified=True,unseen_outside_anchors=int(T.loc[T.phase=='test_unseen','anchor'].nunique()),tep_certificate=False,independent_simulator_validation=False,external_benchmark=False,nominal_band_is_empirical=True,submission_ready=False,reason='Needs full paper-profile results, statistical/novelty audit, independently validated benchmark, manuscript and author approval.')
atomic_json(ROOT/'submission_gates.json',gates)
files=['source.json','predictions.csv','mining_metrics.csv','primary_cluster_intervals.csv','calibration_thresholds.json','prediction_sets.csv','seed_group_coverage.csv','uncertainty_summary.csv','reliability_bins.csv','witness_atlas.csv','unseen_fault_brier.png','exact_fixture_certificates.json','exact_fixture_results.csv','submission_gates.json']
out=zip_evidence(ROOT,files,BASE/PROFILE/f'RECOVER_MTS_N2_{RUN_ID}_evidence.zip')
print('Evidence archive:',out)
