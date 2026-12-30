"""Commands of the experiments behind each table, in order. Printed by `python -m experiments T05 --rerun`.

They are taken from the launch scripts and job records of the original runs, with only the locations changed. They need
the data (data/README.md) and usually one GPU, and they were NOT executed again from this repository.
W is the working folder (`python paths.py WORK`). Set CUDA_VISIBLE_DEVICES to one free GPU before each command; scripts
that start several runs themselves carry their GPU numbers inside and say so in their folder's README.
"""
_NEEDS_SPIKEGPT = """# The SpikeGPT-EEG2Text code is in baselines/spikegpt_eeg2text/code; its checkpoints and the archived outputs that
# some scripts check are not included (baselines/spikegpt_eeg2text/README.md). With those files in place:
"""
_STAGE = "mkdir -p $W/stage $W/followup"
_BART_DATA = """python data/zuco1/download_zuco1.py && python data/zuco1/extract.py SR
python data/zuco1/make_split.py && python data/zuco1/prepare_data_v2.py"""
_BART = _BART_DATA + """
bash generators/bart/run_final.sh                         # 8 inputs x 5 seeds, 1 epoch
(cd $W/bart_adapter && python $REPO/evaluation/bart_bootstrap.py)"""
_BART_INJECTION = f"""{_STAGE}
python injection/bart/EA_pilot_1pct_maskaware_v2.py       # needs the data steps of T24
python injection/bart/EA_full_1214.py
python injection/bart/EA_followup_1214_gpu67.py EA1       # code recovery probe
python injection/bart/EA_followup_1214_gpu67.py EA2       # injected word keys, 3 seeds"""
_ROUTES = _BART_INJECTION + """
python injection/bart/ea4_original.py                     # aligned 30%, seeds 42 and 123
for s in 42 123; do for m in eeg shuffle; do
  python injection/bart/ea5_original.py EA5a run 0.3 $s $m   # unaligned 30%
  for r in 0.01 0.03 0.1; do python injection/bart/ea5_original.py EA5b run $r $s $m; done; done; done
python injection/bart/ea5_original.py EA5a aggregate; python injection/bart/ea5_original.py EA5b aggregate
python injection/bart/x2.py                               # seeds 312, 2026, 3407 and the 5-seed summary"""
_FLAN = """python generators/flan_t5/run_schedule.py x3               # needs the BART injection runs of T04 (same designs)
python generators/flan_t5/run_schedule.py x3b
python generators/flan_t5/run_schedule.py y3"""
_LATER_SEEDS = """for s in 101 503 907 1613 2027; do for m in eeg shuffle noise zero_length eye; do   # five more BART seeds
  python generators/substitution/train_later_seeds.py $m $s; done; done"""
_SUBSTITUTION = """python generators/substitution/run_later_seeds.py controller 0      # input replaced at test time, later BART seeds; argument: GPU
python generators/substitution/run_first_seeds.py controller        # the same for BART, Flan-T5 and BrainTranslator, first seeds; GPUs 0 and 1"""
_BT_DATA = """bash baselines/setup.sh eeg-to-text                        # then place the ZuCo Matlab files as its README says
(cd baselines/EEG-To-Text && python util/construct_dataset_mat_to_pickle_v1.py -t task1-SR)
python generators/braintranslator/prepare_audit_data.py"""
_BT5 = """for g in 1 2 3; do bash generators/braintranslator/run_required_5ep_group.sh $g & done; wait"""
_BT30 = """mkdir -p $W/extended_runs/logs
for g in 1 2 3; do bash generators/braintranslator/run_gpu.sh $g & done; wait    # also runs the 10-epoch BART adapter
(cd $W/braintranslator && python $REPO/evaluation/braintranslator_bootstrap.py)"""
_RIDGE = _BART_INJECTION + """
python injection/bart/ea4_original.py
python probes/word/r9word_original.py                     # ridge"""
_MLP = _RIDGE + """
python probes/word/x4.py                                  # MLP, 3 seeds"""
_SIGN = """python probes/word/y4.py                                  # sign-flipped codes; needs the runs of T13
python probes/word/y6.py $W/followup/X4_subject_aware_1220   # with participant identity"""
_ZUCO2 = "python probes/word/y11.py                                 # ZuCo 2.0; needs data/zuco2 and the runs of T13"
_FRP = """python data/zuco1/download_zuco1.py
for t in SR NR TSR; do python data/zuco1/extract.py $t
  python data/zuco1/frp_extract_matched.py $t; python data/zuco1/frp_deconv_matched.py $t; done
(cd $W/reading && python $REPO/probes/template/master5_artifact_controls.py reading)"""
_TEMPLATES = _FRP + """
python probes/template/eb_partial.py SR; python probes/template/eb_partial_calrefs_v2.py NR
python probes/template/x1.py                              # TSR, top-1 only"""
_TEMPLATE_CONTROLS = """python probes/template/y5.py $W/followup/E_B_reading_floor/time_oracle_1220   # injected waveform, SR
python probes/template/y9.py                              # shuffled labels before deconvolution"""
_TEMPLATE_NR_TSR = """bash probes/template/injection_NR_TSR/run.sh              # injected waveform, NR and TSR; replays SR first, CPU only"""
_LISTEN = """# Dryad files first (data/README.md), then
python data/listening/download_openneuro.py ds004408 $W/reading/data/broderick stimuli && python data/listening/broderick_extract.py stim
python data/listening/broderick_dryad_extract.py fwd; python data/listening/broderick_dryad_extract.py rev
python data/listening/extended_acoustic_features.py; python data/listening/prepare_mel_features.py
python listening/prepare_language.py --out $W/listening_v1/linguistic
for d in fwd rev; do python listening/final_audit.py p1 --direction $d --out $W/listening_v1/P1/$d
  python listening/final_audit.py p2 --direction $d --out $W/listening_v1/P2/$d --lang $W/listening_v1/linguistic; done
python listening/final_audit.py e1 --out $W/listening_v1"""
_RULES = _LISTEN + """
python listening/remaining.py r1 --direction fwd --old $W/listening_v1 --out $W/listening_remaining/R1/shuffled/shard_0
for x in "0 13" "13 26" "26 38" "38 50" "50 112" "112 175" "175 237" "237 300"; do set -- $x
  python listening/followup_v5.py R1 --start $1 --stop $2; done
python controls/decision_rules/y10.py                     # compares the decision rules on the stored simulations"""
_SEMKEY = """bash baselines/setup.sh semkey                             # then preprocess and train with the SemKey repository's own scripts
(cd $W/semkey && PYTHONPATH=. python $REPO/generators/semkey/semkey_shuffle.py)
python generators/semkey/semkey_followup.py               # one donor map, strict common mask"""
_SEMKEY_MAPS = """Y1_DEST=$W/Y1a python generators/semkey/y1.py              # 20 strict donor maps
D=$W/Y1b; python generators/semkey/y1b.py prepare $D
python generators/semkey/y1b.py worker $D 0; python generators/semkey/y1b.py worker $D 1; python generators/semkey/y1b.py merge $D
(cd $W/Y1a && zip -qr ../Y1a_results.zip .); (cd $W/Y1b && zip -qr ../Y1b_results.zip .)   # y8.py and semkey_reaggregate.py read zip files
python evaluation/semkey_reaggregate.py $W/Y1b_results.zip $W/Y1b_corpus
python generators/semkey/y8.py                            # by sentence length"""
_SPIKE_SHARED = _NEEDS_SPIKEGPT + """python controls/spikegpt/ee_continued.py --output $W/followup/spikegpt_shared
python controls/spikegpt/x5.py                            # 20 donor maps
python evaluation/spikegpt_matched_shuffle_f1.py $W/followup/spikegpt_shared"""

RERUN = {
    "T01": "\n".join([_BART, _LATER_SEEDS, _FLAN, _BT_DATA, _BT30, _SUBSTITUTION, _SPIKE_SHARED,
                      "# retraining on noise: commands of T08",
                      "python -m evaluation.crossed_bootstrap      # intervals, from results/"]),
    "T02": "# Classification of the designs in the other tables; nothing separate to run. See T06, T09, T12 and T15-T17.",
    "T03": "\n".join([_MLP, _SIGN, _ZUCO2, _TEMPLATES, _TEMPLATE_CONTROLS, _TEMPLATE_NR_TSR]),
    "T04": _ROUTES + "\n" + _FLAN,
    "T05": _RULES,
    "T06": _SPIKE_SHARED,
    "T07": _SPIKE_SHARED,
    "T08": _NEEDS_SPIKEGPT + """for s in 312 42; do python controls/spikegpt/y2.py train $W/followup/spikegpt_noise $s; done
python controls/spikegpt/y2.py eval $W/followup/spikegpt_noise 312,42""",
    "T09": _LISTEN,
    "T10": """# learned listening decoder; needs $W/reading/results/matched_audio_full_v1/settings.json from the first command
# (after the data steps of T09)
mkdir -p $W/listening/data $W/listening/results
ln -s $W/reading/bro_feat_fwd $W/listening/data/bro_feat_fwd; ln -s $W/reading/data/broderick/stimuli $W/listening/data/stimuli
python data/listening/prepare_split.py; CUDA_VISIBLE_DEVICES=0 python data/listening/extract_embeddings.py
python listening/matched_real_eeg_audit.py --domain audio --out $W/reading/results/matched_audio_full_v1 --seeds 20261208 20261209 20261210 20261211 20261212
for f in 1 2; do for s in 20261208 20261209 20261210; do python listening/learned_followup.py R4 --fold $f --seed $s; done; done""",
    "T11": _LISTEN + """
for v in shared heterogeneous; do for x in "0 8" "8 16" "16 23" "23 30"; do set -- $x
  python listening/followup_v5.py R7 --variant $v --start $1 --stop $2; done; done
python listening/followup_v5.py aggregate                 # writes R7; reports R1 as missing unless T05 was run""",
    "T12": _RULES,
    "T13": _MLP,
    "T14": _MLP + "\n" + _SIGN,
    "T15": "\n".join([_TEMPLATES, _TEMPLATE_CONTROLS, _TEMPLATE_NR_TSR]),
    "T16": _TEMPLATES + "\n" + _TEMPLATE_CONTROLS + "\nfor t in SR NR TSR; do python probes/sentence/reading_followup.py R13 --task $t; done",
    "T17": "\n".join([_TEMPLATES, _TEMPLATE_CONTROLS, _TEMPLATE_NR_TSR]),
    "T18": _RIDGE + "\n" + _ZUCO2,
    "T19": """python data/zuco1/frp_extract.py SR                       # needs the 5- and 10-epoch runs of T24 and T26
(cd $W/reading && python $REPO/probes/sentence/matched_information_budget.py && python $REPO/probes/sentence/matched_information_budget_extended.py)
python probes/sentence/reading_followup.py R11""",
    "T20": """python data/zuco1/frp_extract.py SR
python probes/scaling/zuco_word_scaling_v2.py --repeats 3
for r in 0 1 2; do python probes/scaling/r6_followup.py --rep $r; done      # checks the previous run first""",
    "T21": _BART_INJECTION,
    "T22": _ROUTES + "\n" + _FLAN,
    "T23": _FLAN,
    "T24": _BART_DATA + "\n" + _BART_INJECTION + """
python injection/bart/ea4_original.py
python injection/bart/EA3_fixed_gpu67_1215.py             # up to 10 epochs, seeds 42 and 123
python generators/bart/y7.py 0                            # argument: GPU number; all 5 seeds""",
    "T25": "\n".join([_BT_DATA, _BT5, _BT30]),
    "T26": "\n".join([_BT_DATA, _BT5, _BT30]),
    "T27": _SEMKEY + "\npython evaluation/semkey_crossed_bootstrap.py $W/followup/R2/run",
    "T28": _SEMKEY + "\n" + _SEMKEY_MAPS,
    "T29": "# Counts of units and repeats, read from the design files of the other tables; nothing separate to run.",
    "TEXT": """# Read from the results of the other tables. Only the donor counts and the test queries come from a separate script:
python -m evaluation.donor_counts PATH/TO/matched_manifest.csv      # written by controls/spikegpt/ee_continued.py""",
    "T30": """for t in SR NR TSR; do python data/zuco1/extract.py $t; python data/zuco1/frp_extract.py $t; python data/zuco1/frp_deconv.py $t
  for k in 0 20 -20; do python probes/ocular/frp_probes.py --task $t --src frp_deconv --perm 20 --drop-eye $k; done
  for r in $(seq 0 19); do python probes/sentence/reading_followup.py R12 --task $t --rep $r; done; done
python probes/sentence/reading_followup.py R12_aggregate""",
    "T31": "# The sizes and cosines are written while the injections of T04 are designed; the table is assembled by\npython -m injection.rms_cosine",
}
PREAMBLE = 'export REPO=$PWD W=$(python paths.py WORK)\n'
