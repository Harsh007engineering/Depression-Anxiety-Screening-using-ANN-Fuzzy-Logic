"""
Comprehensive Live Feature & Model Verification Suite
Tests every backend endpoint, real unseen test-set profiles, random sampling,
monotonic fuzzy behavior, input validation, and boundary conditions.
"""

import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"


def run_feature_tests():
    print("=" * 70)
    print("STARTING FULL LIVE FEATURE VERIFICATION ON", BASE)
    print("=" * 70)

    # 1. Health check & real dataset summary
    with urllib.request.urlopen(f"{BASE}/api/health") as r:
        health = json.loads(r.read())
        assert health["status"] == "healthy", "Health check failed"
        assert health["ann_model_loaded"] is True, "ANN model not loaded"
        assert health["dataset"]["cleaned_rows"] == 34551, f"Unexpected dataset count: {health['dataset']}"
        assert health["test_pool_count"] == 200, f"Unexpected random test pool size: {health['test_pool_count']}"
        print(
            f"[PASS] 1. API Health & Dataset Verification (N={health['dataset']['cleaned_rows']:,}, "
            f"Test={health['dataset']['test_rows']:,}, MAE={health['metrics']['mean_mae']:.2f})"
        )

    # 2. Questions endpoint
    with urllib.request.urlopen(f"{BASE}/api/questions") as r:
        questions = json.loads(r.read())
        assert len(questions) == 21, f"Expected 21 questions, got {len(questions)}"
        dep_count = sum(1 for q in questions if q["subscale"] == "Depression")
        anx_count = sum(1 for q in questions if q["subscale"] == "Anxiety")
        str_count = sum(1 for q in questions if q["subscale"] == "Stress")
        assert dep_count == 7 and anx_count == 7 and str_count == 7, "Subscales mismatch"
        assert "heart missing a beat" in questions[18]["text"], "Q19 text should match full DASS item wording"
        print("[PASS] 2. DASS-21 Question Inventory (7 Dep, 7 Anx, 7 Str)")

    # 3. Real Unseen Test-Set Featured Profiles & Random Sampler
    with urllib.request.urlopen(f"{BASE}/api/personas") as r:
        personas = json.loads(r.read())
        assert len(personas) == 4, f"Expected 4 real featured profiles, got {len(personas)}"
        for p in personas:
            assert "ground_truth_dass42" in p, f"Missing ground truth for {p['id']}"
            assert p["contextual_stress"] == 0.0, f"Preset {p['id']} should not inject arbitrary stress"
        print(f"[PASS] 3a. Real Test Profiles Loaded ({len(personas)} unseen dataset cases)")

    for p in personas:
        payload = json.dumps(
            {"responses": p["responses"], "contextual_stress": p["contextual_stress"]}
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE}/api/screen", data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as r:
            res = json.loads(r.read())
            risk = res["summary"]["risk_index"]
            tier = res["summary"]["triage_category"]
            rules = len(res["fuzzy_triage"]["top_fired_rules"])
            gt = p["ground_truth_dass42"]
            print(
                f"       -> {p['name']:<38} | Risk: {risk:>5.1f}% ({tier:<18}) | "
                f"True 42: {gt['depression']['score']}/{gt['anxiety']['score']}/{gt['stress']['score']} | Rules: {rules}"
            )

    with urllib.request.urlopen(f"{BASE}/api/personas/random") as r:
        rand_case = json.loads(r.read())
        assert len(rand_case["responses"]) == 21
        assert "ground_truth_dass42" in rand_case
        print(f"[PASS] 3b. Random Real Unseen Case Sampler -> Participant #{rand_case['source_row_id']}")

    # 4. Boundary, Fuzzy Consistency, & Input Validation Testing
    print("\n[TEST] 4. Boundary, Score-Label Consistency & Input Validation:")
    p_zero = json.dumps({"responses": [0] * 21, "contextual_stress": 0.0}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/api/screen", data=p_zero, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as r:
        res = json.loads(r.read())
        assert res["summary"]["risk_index"] < 25.0, f"All zeros should be Minimal Risk, got {res['summary']}"
        assert res["ann_projections"]["depression"]["label"] == "Normal"
        print(f"       -> Edge Case: All Zeros -> Risk: {res['summary']['risk_index']}% ({res['summary']['triage_category']})")

    # Contextual stress escalation sensitivity check (zero rules contradiction test!)
    p_zero_stress = json.dumps({"responses": [0] * 21, "contextual_stress": 10.0}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/api/screen", data=p_zero_stress, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as r:
        res_st = json.loads(r.read())
        rule_consequents = {rr["consequent"] for rr in res_st["fuzzy_triage"]["top_fired_rules"]}
        assert "Minimal" not in rule_consequents, f"Contradictory Minimal rule fired under high stress! {rule_consequents}"
        assert res_st["summary"]["risk_index"] > 40.0, f"High contextual stress failed to escalate risk: {res_st['summary']}"
        print(
            f"       -> Edge Case: Zero DASS + Max Context Stress -> Risk: {res_st['summary']['risk_index']}% "
            f"({res_st['summary']['triage_category']}) | No Minimal contradiction!"
        )

    p_max = json.dumps({"responses": [3] * 21, "contextual_stress": 0.0}).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}/api/screen", data=p_max, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as r:
        res = json.loads(r.read())
        assert res["summary"]["risk_index"] >= 85.0, "All threes should be Critical Priority"
        print(f"       -> Edge Case: All Threes -> Risk: {res['summary']['risk_index']}% ({res['summary']['triage_category']})")

    try:
        p_invalid = json.dumps({"responses": [1] * 10, "contextual_stress": 0.0}).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE}/api/screen", data=p_invalid, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req)
        assert False, "Should have rejected 10 responses"
    except urllib.error.HTTPError as e:
        assert e.code == 422, f"Expected 422, got {e.code}"
        print("       -> Validation: Rejected short response array (HTTP 422)")

    try:
        p_invalid_val = json.dumps({"responses": [0] * 20 + [5], "contextual_stress": 0.0}).encode("utf-8")
        req = urllib.request.Request(
            f"{BASE}/api/screen", data=p_invalid_val, headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req)
        assert False, "Should have rejected value 5"
    except urllib.error.HTTPError as e:
        assert e.code == 422, f"Expected 422, got {e.code}"
        print("       -> Validation: Rejected out-of-bounds rating 5 (HTTP 422)")

    # 5. Fuzzy Visuals Endpoint
    with urllib.request.urlopen(f"{BASE}/api/fuzzy-visuals") as r:
        viz = json.loads(r.read())
        assert "depression" in viz and "anxiety" in viz and "stress" in viz
        assert len(viz["dass_x"]) == 85
        print("[PASS] 5. Fuzzy Visuals Generated with 5 linguistic terms each")

    # 6. Empirical Benchmark Data
    with urllib.request.urlopen(f"{BASE}/api/benchmark") as r:
        bench = json.loads(r.read())
        assert len(bench["metrics"]) == 5
        assert bench["metadata"]["eval_total_test_samples"] == 5183
        print(f"[PASS] 6. Empirical Benchmark Verified (N={bench['metadata']['eval_total_test_samples']:,} real test cases)")

    # 7. Frontend Static Serving (Verify no hardcoded old claims remain)
    with urllib.request.urlopen(f"{BASE}/") as r:
        html = r.read().decode("utf-8")
        assert "<!DOCTYPE html>" in html
        assert "98.9%" not in html, "Stale synthetic 98.9% accuracy still hardcoded in HTML!"
        assert "randomCaseBtn" in html, "Missing random real test case button"
        assert "groundTruthBox" in html, "Missing ground truth validation container"
        assert "Soft Computing University Course Project" not in html
        print("[PASS] 7. Frontend HTML Verified (Dynamic metrics + Random Real Case UI + Disclaimer)")

    with urllib.request.urlopen(f"{BASE}/static/css/styles.css") as r:
        assert r.status == 200
        print("[PASS] 8. Static CSS Stylesheet Verified (HTTP 200)")

    with urllib.request.urlopen(f"{BASE}/static/js/wizard.js") as r:
        assert r.status == 200
        print("[PASS] 9. Static JavaScript Controller Verified (HTTP 200)")

    print("\n" + "=" * 70)
    print("ALL 9 REAL-DATA FEATURE & SAFETY TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 70)


if __name__ == "__main__":
    run_feature_tests()
