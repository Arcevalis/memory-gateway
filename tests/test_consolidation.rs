//! Unit tests for per-memory consolidation prompts, verification, and plans.

use sensen::consolidation::{
    CONSOLIDATION_MARKER, CandidateKind, Effect, MERGE_CONFIRM_MARKER, build_candidate_prompt,
    build_merge_confirmation_prompt, build_plan, candidates_for_evidence, parse_merge_confirmation,
    parse_verdict,
};
use sensen::store::{CandidateFact, Evidence, MemoryStore, NewEvidence};
use serde_json::json;
use tempfile::tempdir;

fn candidate(id: i64, key: &str, content: &str, updated_at: i64) -> CandidateFact {
    CandidateFact {
        id,
        key: Some(key.to_string()),
        content: content.to_string(),
        pinned: false,
        updated_at,
        evidence_count: 1,
    }
}

fn evidence(content: &str, observed_at: i64) -> Evidence {
    Evidence {
        id: 99,
        exchange_id: Some(7),
        model: Some("model".to_string()),
        key_hint: Some("key".to_string()),
        content: content.to_string(),
        observed_at,
        status: "pending".to_string(),
        attempts: 0,
        last_error: None,
        created_at: observed_at,
        processed_at: None,
    }
}

#[test]
fn prompts_identify_the_consolidation_tasks_and_include_every_candidate() {
    assert!(
        sensen::consolidation::CONSOLIDATION_SYSTEM_PROMPT
            .starts_with(&format!("[{CONSOLIDATION_MARKER}]\n"))
    );
    assert!(
        sensen::consolidation::MERGE_CONFIRM_SYSTEM_PROMPT
            .starts_with(&format!("[{MERGE_CONFIRM_MARKER}]\n"))
    );
    assert!(sensen::consolidation::CONSOLIDATION_SYSTEM_PROMPT.contains(
        "propose a merge group even when the new candidate repeats them or is unrelated"
    ));
    assert!(
        sensen::consolidation::CONSOLIDATION_SYSTEM_PROMPT
            .contains("Merging does not replace your per-fact verdicts: still judge every offered fact exactly once.")
    );

    let candidates = vec![
        candidate(11, "drink", "User likes tea.", 100),
        candidate(12, "city", "User lives in Paris.", 200),
    ];
    let prompt = build_candidate_prompt(&evidence("User likes coffee.", 300), &candidates);
    assert!(prompt.contains("[F1] User likes coffee."));
    assert!(prompt.contains("[O1] key=drink"));
    assert!(prompt.contains("User likes tea."));
    assert!(prompt.contains("[O2] key=city"));
    assert!(prompt.contains("User lives in Paris."));
    assert!(prompt.contains("Return the verdict JSON now."));

    let merge_prompt = build_merge_confirmation_prompt(&candidates[0], &candidates[1]);
    assert!(merge_prompt.contains("Fact A:"));
    assert!(merge_prompt.contains("Fact B:"));
    assert!(merge_prompt.contains("User likes tea."));
    assert!(merge_prompt.contains("User lives in Paris."));
}

#[test]
fn parse_verdict_requires_every_offered_fact_to_be_judged_once() {
    let candidates = vec![
        candidate(11, "drink", "User likes tea.", 100),
        candidate(12, "city", "User lives in Paris.", 200),
    ];
    let content = json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O1", "effect": "changes", "content": "User likes coffee."},
            {"fact_id": "O2", "effect": "unrelated"}
        ],
        "new": [{"key": "color", "content": "User's favorite color is teal."}],
        "merges": []
    })
    .to_string();
    let verdict = parse_verdict(&content, &candidates).expect("valid verdict");
    assert_eq!(verdict.kind, CandidateKind::Lasting);
    assert_eq!(verdict.existing.len(), 2);
    assert_eq!(verdict.existing[0].effect, Effect::Changes);
    assert_eq!(
        verdict.existing[0].content.as_deref(),
        Some("User likes coffee.")
    );
    assert_eq!(verdict.new[0].key.as_deref(), Some("color"));

    let missing = json!({
        "kind": "lasting",
        "existing": [{"fact_id": "O1", "effect": "unrelated"}]
    })
    .to_string();
    assert!(parse_verdict(&missing, &candidates).is_err());

    let missing_content = json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O1", "effect": "changes"},
            {"fact_id": "O2", "effect": "unrelated"}
        ]
    })
    .to_string();
    assert!(parse_verdict(&missing_content, &candidates).is_err());

    let duplicate = json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O1", "effect": "unrelated"},
            {"fact_id": "O1", "effect": "repeats"},
            {"fact_id": "O2", "effect": "unrelated"}
        ]
    })
    .to_string();
    assert!(parse_verdict(&duplicate, &candidates).is_err());

    let unknown = json!({
        "kind": "lasting",
        "existing": [
            {"fact_id": "O9", "effect": "unrelated"},
            {"fact_id": "O2", "effect": "unrelated"}
        ]
    })
    .to_string();
    assert!(parse_verdict(&unknown, &candidates).is_err());
}

#[test]
fn build_plan_maps_effects_and_skips_low_quality_or_stale_changes() {
    let mut tea = candidate(11, "drink", "User likes tea.", 100);
    tea.evidence_count = 2;
    let paris = candidate(12, "city", "User lives in Paris.", 200);
    let candidates = vec![tea, paris];
    let verdict = parse_verdict(
        &json!({
            "kind": "lasting",
            "existing": [
                {"fact_id": "O1", "effect": "changes", "content": "User likes coffee."},
                {"fact_id": "O2", "effect": "repeats"}
            ],
            "new": [
                {"key": "Favorite Color!", "content": "User's favorite color is teal."},
                {"key": "bad_question", "content": "Does the user like tea?"}
            ],
            "merges": []
        })
        .to_string(),
        &candidates,
    )
    .expect("verdict");
    let plan = build_plan(
        &evidence("User likes coffee.", 300),
        &candidates,
        &verdict,
        500,
    );
    assert_eq!(plan.updates.len(), 1);
    assert_eq!(plan.updates[0].fact_id, 11);
    assert_eq!(plan.updates[0].operation, "update");
    assert_eq!(plan.repeats, vec![12]);
    assert_eq!(plan.creates.len(), 1);
    assert_eq!(plan.creates[0].key.as_deref(), Some("favorite_color"));

    // An older observation cannot overwrite a newer fact.
    let stale = build_plan(&evidence("Older claim.", 50), &candidates, &verdict, 500);
    assert!(stale.updates.is_empty());
    assert_eq!(stale.repeats, vec![12]);

    let momentary = parse_verdict(
        &json!({
            "kind": "momentary",
            "existing": [
                {"fact_id": "O1", "effect": "unrelated"},
                {"fact_id": "O2", "effect": "unrelated"}
            ],
            "new": [{"content": "Temporary thing."}]
        })
        .to_string(),
        &candidates,
    )
    .expect("momentary verdict");
    let plan = build_plan(
        &evidence("Temporary thing.", 300),
        &candidates,
        &momentary,
        500,
    );
    assert!(plan.creates.is_empty());
    assert!(plan.updates.is_empty());
    assert!(plan.repeats.is_empty());
}

#[test]
fn build_plan_rejects_unsafe_merges() {
    let keep = candidate(11, "drink", "User likes tea.", 100);
    let duplicate = candidate(12, "drink_dup", "User enjoys tea.", 100);
    let mut pinned = candidate(13, "pinned", "Pinned tea fact.", 100);
    pinned.pinned = true;
    let candidates = vec![keep, duplicate, pinned];
    let verdict = parse_verdict(
        &json!({
            "kind": "lasting",
            "existing": [
                {"fact_id": "O1", "effect": "repeats"},
                {"fact_id": "O2", "effect": "repeats"},
                {"fact_id": "O3", "effect": "repeats"}
            ],
            "merges": [
                {"keep": "O1", "merge": ["O2"]},
                {"keep": "O1", "merge": ["O3"]}
            ]
        })
        .to_string(),
        &candidates,
    )
    .expect("verdict");
    let plan = build_plan(
        &evidence("User likes tea.", 300),
        &candidates,
        &verdict,
        500,
    );
    assert_eq!(plan.merges.len(), 1);
    assert_eq!(plan.merges[0].keep, 11);
    assert_eq!(plan.merges[0].merge, vec![12]);

    // A changed fact cannot be merged away.
    let changed = parse_verdict(
        &json!({
            "kind": "lasting",
            "existing": [
                {"fact_id": "O1", "effect": "unrelated"},
                {"fact_id": "O2", "effect": "changes", "content": "User stopped drinking tea."},
                {"fact_id": "O3", "effect": "unrelated"}
            ],
            "merges": [{"keep": "O1", "merge": ["O2"]}]
        })
        .to_string(),
        &candidates,
    )
    .expect("changed verdict");
    let plan = build_plan(
        &evidence("User stopped drinking tea.", 300),
        &candidates,
        &changed,
        500,
    );
    assert!(plan.merges.is_empty());
}

#[test]
fn merge_confirmation_parses_only_explicit_keep_or_merge() {
    assert_eq!(
        parse_merge_confirmation(r#"{"decision":"merge"}"#),
        Some(true)
    );
    assert_eq!(
        parse_merge_confirmation(r#"{"decision":"keep"}"#),
        Some(false)
    );
    assert_eq!(parse_merge_confirmation(r#"{"decision":"maybe"}"#), None);
    assert_eq!(parse_merge_confirmation("not json"), None);
}

#[test]
fn candidate_retrieval_uses_key_pinned_and_fts_then_caps() {
    let dir = tempdir().expect("tempdir");
    let store = MemoryStore::open(dir.path().join("sensen.sqlite3")).expect("open store");
    let alpha = store
        .upsert_fact("User likes alpha.", Some("alpha"), None, Some("auto"))
        .expect("alpha");
    let beta = store
        .upsert_fact("User likes beta.", Some("beta"), None, Some("auto"))
        .expect("beta");
    let gamma = store
        .upsert_fact("A pinned fact.", Some("gamma"), Some(true), Some("manual"))
        .expect("gamma");
    let delta = store
        .upsert_fact("User likes delta.", Some("delta"), None, Some("auto"))
        .expect("delta");

    let ids = store
        .add_evidence_batch(&[NewEvidence {
            exchange_id: Some(1),
            model: Some("model".to_string()),
            key_hint: Some("beta".to_string()),
            content: "alpha".to_string(),
            observed_at: 100,
        }])
        .expect("evidence");
    let evidence = store
        .evidence_by_id(ids[0])
        .expect("get evidence")
        .expect("evidence exists");
    let limited = candidates_for_evidence(&store, &evidence, 2).expect("limited candidates");
    assert_eq!(limited.len(), 2);
    assert_eq!(limited[0].id, beta.id);
    assert_eq!(limited[1].id, gamma.id);

    let all = candidates_for_evidence(&store, &evidence, 10).expect("full candidates");
    let all_ids: Vec<i64> = all.iter().map(|fact| fact.id).collect();
    for id in [alpha.id, beta.id, gamma.id, delta.id] {
        assert!(all_ids.contains(&id), "missing fact {id} in {all_ids:?}");
    }
    assert!(all.iter().all(|fact| fact.evidence_count == 0));
}
