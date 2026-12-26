"""
Regression guards for the Q3 audit artefacts.

These tests do not load a model: they check that the JSON files backing the
mini-article still contain the relationships the article claims. If an
experiment is re-run and one of these flips, the article must be revised.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
Q3 = ROOT / "results" / "q3"
SPLITS_SHA256 = "2848c9ae7cb7c2ef4197ce18e5dd4352d28430724b46953d27b61340921a510c"


def load(name):
    path = Q3 / name
    if not path.exists():
        pytest.fail(f"missing Q3 artefact: {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def audit():
    return load("audit.json")


@pytest.fixture(scope="module")
def multiseed():
    return load("multiseed.json")


def test_headline_effects_are_directional(audit):
    """S3 must win robustly and lose cleanly, on the reference split."""
    s2 = audit["models"]["S2_CNN_Base"]
    s3 = audit["models"]["S3_CNN_Adv"]
    assert s3["robust_at_0.03"]["accuracy"] > 0.6 > s2["robust_at_0.03"]["accuracy"]
    assert s2["raw"]["accuracy"] > s3["raw"]["accuracy"]
    assert audit["summary"]["robust_accuracy_delta"] > 0.5
    assert -0.05 < audit["summary"]["clean_accuracy_delta"] < -0.03


def test_paired_tests_are_significant(audit):
    """Both differences must survive an exact McNemar test."""
    assert audit["paired_tests"]["robust_0.03_S2_vs_S3"]["p_value_exact"] < 1e-10
    assert audit["paired_tests"]["clean_S2_vs_S3"]["p_value_exact"] < 0.01


def test_calibration_under_attack(audit):
    """S2 must be far more miscalibrated than S3 once attacked."""
    s2 = audit["models"]["S2_CNN_Base"]["robust_at_0.03"]
    s3 = audit["models"]["S3_CNN_Adv"]["robust_at_0.03"]
    assert s2["ece"] > 0.5
    assert s3["ece"] < 0.2
    assert s2["mean_confidence_wrong"] > s3["mean_confidence_wrong"]


def test_prediction_collapse_is_replicated(multiseed):
    """The standard model must never predict `inclusion` under attack."""
    for seed in ("seed_123", "seed_999"):
        hist = multiseed["per_seed"][seed]["S2_CNN_Base"]["robust_at_0.03"][
            "prediction_histogram"
        ]
        assert hist[1] == 0, f"S2 predicted `inclusion` on split {seed}"
        assert max(hist) / sum(hist) > 0.5, f"no dominant class on split {seed}"
        adv = multiseed["per_seed"][seed]["S3_CNN_Adv"]["robust_at_0.03"][
            "prediction_histogram"
        ]
        assert min(adv) >= 40, f"S3 collapsed on split {seed}"


def test_three_split_aggregate(multiseed):
    summary = multiseed["summary"]
    assert summary["clean_acc"]["delta_mean"] < 0
    assert summary["robust_acc"]["delta_mean"] > 0.5
    assert summary["clean_acc"]["n"] == 3
    assert summary["robust_acc"]["n"] == 3


def test_posthoc_calibration_does_not_repair_attack():
    posthoc = load("posthoc_attack.json")
    for model in ("S2_CNN_Base", "S3_CNN_Adv"):
        entry = posthoc["models"][model]
        assert entry["ece_Tclean"] >= entry["ece_T1"] - 1e-9


def test_xai_headline_is_not_above_baseline():
    """The reported similarity must not exceed the inter-model reference."""
    xai = load("xai_baseline.json")
    headline = xai["pairs"]["S2_CNN_Base_vs_S3_CNN_Adv"]["cosine"]
    baselines = [
        value["cosine"]
        for key, value in xai["pairs"].items()
        if not key.startswith("S2_CNN_Base_vs_S3_CNN_Adv")
    ]
    assert baselines, "inter-model baseline missing"
    assert headline <= max(baselines), (
        "headline Grad-CAM similarity is above the inter-model baseline; "
        "the XAI claim would need to be rewritten"
    )


def test_strong_attacks_bound_the_fgsm_gain():
    """FGSM training must not survive PGD, and the noise control must
    reproduce the standard model's collapse."""
    strong = load("strong_attack.json")
    for seed in ("42", "123", "999"):
        s2 = strong["splits"][seed]["S2"]
        s3 = strong["splits"][seed]["S3"]
        assert s2["pgd10_0.03"]["accuracy"] == 0.0, f"PGD left S2 alive on split {seed}"
        assert 0.2 < s3["pgd10_0.03"]["accuracy"] < 0.45
        assert s2["noise_0.03"]["prediction_histogram"][1] == 0
        assert max(s2["noise_0.03"]["prediction_histogram"]) / 360 > 0.65
        assert s3["noise_0.03"]["accuracy"] > 0.85
    pgd42 = strong["splits"]["42"]["S3"]["pgd10_0.03"]["per_class"]
    assert pgd42["inclusion"]["f1"] == 0.0
    assert pgd42["rolled-in_scale"]["f1"] == 0.0


def test_training_controls_isolate_the_gradient():
    """Noise augmentation must not confer adversarial robustness, and the
    full adversarial mix must trade clean accuracy for PGD robustness."""
    variants = load("variants.json")["variants"]
    noise = variants["noise"]
    assert noise["clean"]["accuracy"] > 0.97
    assert noise["noise_0.03"]["accuracy"] > 0.9
    assert noise["fgsm_0.03"]["accuracy"] < 0.2
    assert noise["pgd10_0.03"]["accuracy"] == 0.0
    mix = variants["mix1.0"]
    assert mix["clean"]["accuracy"] < 0.92
    assert mix["pgd10_0.03"]["accuracy"] > 0.4
    assert variants["eps0.01"]["fgsm_0.03"]["accuracy"] < 0.5


def test_protocol_hash_is_pinned():
    protocol = load("protocol.json")
    assert protocol["splits_sha256"] == SPLITS_SHA256
    assert protocol["seeds"] == [42, 123, 999]
    assert protocol["pgd"]["steps"] == [10, 20]


def test_corruptions_split_the_robustness_claim():
    """S3 must win on high-frequency nuisances, S2 on photometric ones, and
    S2's sink must move from `crazing` to `inclusion` under blur."""
    corr = load("corruptions.json")["splits"]
    for seed in ("42", "123", "999"):
        s2, s3 = corr[seed]["S2"], corr[seed]["S3"]
        assert s3["gauss_0.05"]["accuracy"] > s2["gauss_0.05"]["accuracy"] + 0.2
        assert s3["blur"]["accuracy"] > s2["blur"]["accuracy"] + 0.1
        assert s2["bright_0.8"]["accuracy"] > s3["bright_0.8"]["accuracy"]
        hist = s2["gauss_0.05"]["prediction_histogram"]
        assert hist[0] / sum(hist) > 0.7
        assert s2["blur"]["prediction_histogram"][1] / 360 > 0.4


def test_mechanism_excludes_bias_and_points_to_high_frequency():
    mech = load("mechanism.json")["models"]
    s2 = mech["S2_seed42"]
    assert max(abs(b) for b in s2["fc_bias"]) < 0.1
    assert max(abs(b) for b in mech["S3_seed42"]["fc_bias"]) < 0.1
    gauss_hist = s2["gauss_sigma_eps"]["prediction_histogram"]
    assert gauss_hist[0] / sum(gauss_hist) > 0.6
    smooth_hist = s2["smoothed_sign_rms_eps"]["prediction_histogram"]
    assert max(smooth_hist) / sum(smooth_hist) < 0.4
    base = load("strong_attack.json")["splits"]["42"]["S2"]["fgsm_0.03"]["accuracy"]
    equalised = mech["S2_seed42_bias_ablation"]["fgsm"]["accuracy"]
    assert abs(equalised - base) < 0.01
    s3_base = load("strong_attack.json")["splits"]["42"]["S3"]["fgsm_0.03"]["accuracy"]
    s3_equalised = mech["S3_seed42_bias_ablation"]["fgsm"]["accuracy"]
    assert abs(s3_equalised - s3_base) < 0.01


def test_xai_under_attack_is_confounded_with_accuracy():
    """The S2/S3 Grad-CAM gap must be reported as exploratory: S2's raw
    similarity is inflated by the spatial mean, and its predictions change."""
    xai = load("xai_attack.json")["models"]
    s2 = xai["S2"]
    s3 = xai["S3"]
    assert s2["clean_vs_adv_true_centered6x6"]["mean"] < 0.5
    assert s3["clean_vs_adv_true_centered6x6"]["mean"] > 0.6
    assert (
        s2["clean_vs_adv_true_raw"]["mean"]
        > s2["clean_vs_adv_true_centered6x6"]["mean"]
    )


def test_bn_recalibration_does_not_recover_clean_accuracy():
    """Clean-only BatchNorm re-estimation leaves S2 unchanged and does not
    recover S3's clean cost, which is carried by the weights."""
    bn = load("bn_recalibration.json")["models"]
    deltas = []
    for seed in ("42", "123", "999"):
        before = bn[f"S2_seed{seed}"]["clean_before"]["accuracy"]
        after = bn[f"S2_seed{seed}"]["clean_after"]["accuracy"]
        assert abs(after - before) < 1e-9
        s3_before = bn[f"S3_seed{seed}"]["clean_before"]["accuracy"]
        s3_after = bn[f"S3_seed{seed}"]["clean_after"]["accuracy"]
        deltas.append(s3_after - s3_before)
    assert sum(deltas) / len(deltas) < 0.0


def test_stronger_attacks_bound_the_fgsm_gain():
    """PGD-20, a larger budget and three restarts must all undercut the
    single-step FGSM accuracy on every split."""
    rev = load("revision_attacks.json")["splits"]
    strong = load("strong_attack.json")["splits"]
    for seed in ("42", "123", "999"):
        s2, s3 = rev[seed]["S2"], rev[seed]["S3"]
        base3 = strong[seed]["S3"]["pgd10_0.03"]["accuracy"]
        assert s2["pgd20_0.03"]["accuracy"] == 0.0
        assert s2["pgd10_0.05"]["accuracy"] == 0.0
        assert s2["pgd10_mr3_worst"]["accuracy"] == 0.0
        assert s3["pgd20_0.03"]["accuracy"] <= base3 + 0.01
        assert s3["pgd10_0.05"]["accuracy"] < base3
        assert s3["pgd10_mr3_worst"]["accuracy"] <= base3 + 0.01


def test_training_variants_and_augmentation_on_three_splits():
    var = load("variants_multiseed.json")["per_seed"]
    assert sorted(var) == ["123", "42", "999"]
    for seed in ("42", "123", "999"):
        entry = var[seed]
        assert entry["noise"]["pgd10_0.03"]["accuracy"] == 0.0
        assert entry["mix1.0"]["pgd10_0.03"]["accuracy"] > 0.4
        assert (
            entry["eps0.01"]["clean"]["accuracy"]
            - entry["eps0.01"]["fgsm_0.03"]["accuracy"]
            > 0.4
        )
    aug = load("aug_baseline.json")["per_seed"]
    assert sorted(aug) == ["123", "42", "999"]
    for seed in aug:
        entry = aug[seed]
        assert entry["clean"]["accuracy"] > 0.95
        assert entry["fgsm_0.03"]["accuracy"] < 0.2
        assert entry["pgd10_0.03"]["accuracy"] == 0.0


def test_transfer_attack_breaks_gradient_masking_hypothesis():
    """S2 examples must transfer poorly to S3, while the reverse transfer
    breaks S2, which argues against pure gradient masking without proving it."""
    tr = load("transfer_attack.json")["splits"]
    for seed in ("42", "123", "999"):
        assert tr[seed]["S2_to_S3"]["accuracy"] > 0.85
        assert tr[seed]["S3_to_S2"]["accuracy"] < 0.35
    assert tr["42"]["S2_to_S3"]["accuracy"] > tr["42"]["S3_to_S2"]["accuracy"] + 0.4


def test_frequency_sweep_is_monotone_for_standard_model():
    """At matched RMS, low-pass noise must hurt S2 much less than high-pass
    noise, and S3 must stay robust across the band."""
    freq = load("freq_sweep.json")["splits"]
    for seed in ("42", "123", "999"):
        m = freq[seed]["models"]
        assert (
            m["S2"]["lowpass"]["accuracy"]
            > m["S2"]["bandpass"]["accuracy"]
            > m["S2"]["highpass"]["accuracy"]
        )
        assert m["S3"]["lowpass"]["accuracy"] > 0.9
        assert m["S3"]["highpass"]["accuracy"] > 0.9
    assert (
        freq["42"]["models"]["S2"]["lowpass"]["accuracy"]
        - freq["42"]["models"]["S2"]["highpass"]["accuracy"]
        > 0.3
    )


def test_large_budget_erases_fgsm_robustness():
    """At eps=0.10, S3 must fall below 10% on every split, and S2 to zero."""
    pgd = load("pgd_eps010.json")["splits"]
    for seed in ("42", "123", "999"):
        assert pgd[seed]["S2"]["accuracy"] == 0.0
        assert pgd[seed]["S3"]["accuracy"] < 0.10
    mean_s3 = sum(pgd[s]["S3"]["accuracy"] for s in ("42", "123", "999")) / 3
    assert mean_s3 < 0.05


def test_signed_calibration_separates_clean_and_attacked_gaps():
    """S3 must be under-confident cleanly, near-calibrated under FGSM, and
    over-confident under PGD; the sign of the gap is the article's point."""
    cal = load("signed_calibration.json")["per_seed"]
    for seed in ("42", "123", "999"):
        e = cal[seed]
        assert e["S2"]["clean"]["gap"] < 0
        assert e["S3"]["clean"]["gap"] < e["S2"]["clean"]["gap"]
        assert e["S2"]["fgsm"]["gap"] > 0.5
        assert abs(e["S3"]["fgsm"]["gap"]) < 0.1
        assert e["S2"]["pgd"]["gap"] > 0.9
        assert 0.3 < e["S3"]["pgd"]["gap"] < 0.6
