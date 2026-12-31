//! Per-memory consolidation: candidate retrieval, verdict parsing, and plan
//! construction.
//!
//! Each evidence row is judged against its own bounded candidate set. The
//! database changes are applied by `MemoryStore::apply_consolidation_plan`.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::extractor::normalize_memory_key;
use crate::retrieval::{build_fts_match, clip_text, date_label, tokenize_for_search};
use crate::store::{
    CandidateFact, ConsolidationPlan, Evidence, Fact, MemoryStore, MergeFactPlan, NewFactPlan,
    StoreError, UpdateFactPlan,
};

pub const CONSOLIDATION_MARKER: &str = "SENSEN_CONSOLIDATOR_V1";
pub const MERGE_CONFIRM_MARKER: &str = "SENSEN_MERGE_CONFIRM_V1";

pub const CONSOLIDATION_SYSTEM_PROMPT: &str = r#"[SENSEN_CONSOLIDATOR_V1]
You consolidate one new memory candidate into a long-term memory bank. Return ONLY one JSON object, with no markdown fences and no prose:
{"kind":"lasting|momentary","existing":[{"fact_id":"O1","effect":"unrelated|repeats|changes|ends","content":""}],"new":[{"key":"optional_snake_case_key","content":"self-contained fact in third person"}],"merges":[{"keep":"O2","merge":["O5"]}]}

Rules:
- Judge EVERY offered existing fact exactly once. `unrelated` means a different subject or facet; `repeats` means it already says what the candidate says; `changes` means the candidate gives a new current value for the same subject and facet; `ends` means the candidate makes it no longer true as written.
- For `changes` or `ends`, put the rewritten current fact in `content`. Use one subject and one facet per fact. Keep useful earlier state in the wording (for example, "Previously ..., now ..."), but never describe an old state as current.
- The latest stated value wins. Compare `observed_at` with each fact's `updated_at`; never overwrite a newer fact with an older observation.
- Add to `new` only durable facts not already covered by a repeat/change/end. Never add greetings, chatter, momentary state, questions, assistant suggestions, hypotheticals, or calculated/guessed values.
- `kind` is `momentary` only when the candidate has no lasting value; in that case return no actions.
- Scan the offered existing facts for duplicates of each other. When two or more existing facts state the same belief about the same subject and facet, propose a merge group even when the new candidate repeats them or is unrelated: keep one and list the duplicates. Never merge unrelated facets or merely related facts. Changes and ends do not make two facts merge candidates. Merging does not replace your per-fact verdicts: still judge every offered fact exactly once.
- Facts use concise, self-contained third-person statements. Keys are optional hints; reuse an existing key when appropriate.
- If every verdict is `unrelated` and there is nothing new, return an empty `new` and empty `merges`.
"#;

pub const MERGE_CONFIRM_SYSTEM_PROMPT: &str = r#"[SENSEN_MERGE_CONFIRM_V1]
You decide whether two long-term memory facts should be collapsed into one belief. Return ONLY a JSON object:
{"decision":"merge"|"keep"}

Choose `merge` only when both facts describe the same subject and the same facet and say the same thing (including the same value, date, negation, and named entity). If either fact adds a distinct facet, value, condition, or entity, choose `keep`.
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateKind {
    Lasting,
    Momentary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Unrelated,
    Repeats,
    Changes,
    Ends,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExistingVerdict {
    pub fact_id: i64,
    pub effect: Effect,
    pub content: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewFactVerdict {
    pub key: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeVerdict {
    pub keep: i64,
    pub merge: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsolidationVerdict {
    pub kind: CandidateKind,
    pub existing: Vec<ExistingVerdict>,
    pub new: Vec<NewFactVerdict>,
    pub merges: Vec<MergeVerdict>,
}

fn question_shaped(content: &str) -> bool {
    let trimmed = content.trim_end_matches(|ch: char| {
        ch.is_whitespace() || matches!(ch, '"' | '\'' | '\u{2019}' | '\u{201d}' | '\u{00bb}')
    });
    trimmed.ends_with('?') || trimmed.ends_with('？')
}

fn parse_json_object(content: &str) -> Option<serde_json::Map<String, Value>> {
    let mut text = content.trim().to_string();
    if text.is_empty() {
        return None;
    }
    if text.starts_with("```") {
        let mut lines: Vec<&str> = text.lines().collect();
        if lines
            .first()
            .is_some_and(|line| line.trim_start().starts_with("```"))
        {
            lines.remove(0);
        }
        if lines
            .last()
            .is_some_and(|line| line.trim_start().starts_with("```"))
        {
            lines.pop();
        }
        text = lines.join("\n").trim().to_string();
    }
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end < start {
        return None;
    }
    let value: Value = serde_json::from_str(&text[start..=end]).ok()?;
    value.as_object().cloned()
}

fn resolve_fact_id(
    raw: &Value,
    candidates: &[CandidateFact],
    labels: &HashMap<String, i64>,
) -> Option<i64> {
    match raw {
        Value::String(text) => {
            let token = text.trim();
            if let Some(id) = labels.get(&token.to_ascii_uppercase()) {
                return Some(*id);
            }
            token
                .parse::<i64>()
                .ok()
                .filter(|id| candidates.iter().any(|fact| fact.id == *id))
        }
        Value::Number(number) => number
            .as_i64()
            .filter(|id| candidates.iter().any(|fact| fact.id == *id)),
        _ => None,
    }
}

/// Parse and strictly validate a consolidation verdict against its offered
/// candidate facts.
pub fn parse_verdict(
    content: &str,
    candidates: &[CandidateFact],
) -> Result<ConsolidationVerdict, String> {
    let object =
        parse_json_object(content).ok_or_else(|| "invalid consolidation JSON".to_string())?;
    let kind = match object.get("kind").and_then(Value::as_str) {
        Some("lasting") => CandidateKind::Lasting,
        Some("momentary") => CandidateKind::Momentary,
        _ => return Err("invalid or missing kind".to_string()),
    };
    let labels: HashMap<String, i64> = candidates
        .iter()
        .enumerate()
        .map(|(index, fact)| (format!("O{}", index + 1), fact.id))
        .collect();
    let offered: HashSet<i64> = candidates.iter().map(|fact| fact.id).collect();

    let existing_values = match object.get("existing") {
        Some(Value::Array(items)) => items,
        None => {
            return Err("missing existing verdicts".to_string());
        }
        Some(_) => return Err("existing must be an array".to_string()),
    };
    let mut existing = Vec::new();
    let mut seen = HashSet::new();
    for item in existing_values {
        let entry = item
            .as_object()
            .ok_or_else(|| "existing verdict must be an object".to_string())?;
        let fact_id = entry
            .get("fact_id")
            .and_then(|raw| resolve_fact_id(raw, candidates, &labels))
            .ok_or_else(|| "unknown existing fact_id".to_string())?;
        if !offered.contains(&fact_id) || !seen.insert(fact_id) {
            return Err("duplicate or unknown existing fact_id".to_string());
        }
        let effect = match entry.get("effect").and_then(Value::as_str) {
            Some("unrelated") => Effect::Unrelated,
            Some("repeats") => Effect::Repeats,
            Some("changes") => Effect::Changes,
            Some("ends") => Effect::Ends,
            _ => return Err("invalid or missing effect".to_string()),
        };
        let content = entry
            .get("content")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string);
        if matches!(effect, Effect::Changes | Effect::Ends) && content.is_none() {
            return Err("changes/ends requires content".to_string());
        }
        existing.push(ExistingVerdict {
            fact_id,
            effect,
            content,
        });
    }
    for fact in candidates {
        if !seen.contains(&fact.id) {
            return Err("missing verdict for an offered existing fact".to_string());
        }
    }

    let mut new = Vec::new();
    if let Some(value) = object.get("new") {
        let items = value
            .as_array()
            .ok_or_else(|| "new must be an array".to_string())?;
        for item in items {
            let entry = item
                .as_object()
                .ok_or_else(|| "new entry must be an object".to_string())?;
            let content = entry
                .get("content")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .ok_or_else(|| "new entry needs content".to_string())?;
            let key = entry
                .get("key")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .map(str::to_string);
            new.push(NewFactVerdict {
                key,
                content: content.to_string(),
            });
        }
    }

    let mut merges = Vec::new();
    if let Some(value) = object.get("merges") {
        let items = value
            .as_array()
            .ok_or_else(|| "merges must be an array".to_string())?;
        for item in items {
            let entry = item
                .as_object()
                .ok_or_else(|| "merge entry must be an object".to_string())?;
            let keep = entry
                .get("keep")
                .and_then(|raw| resolve_fact_id(raw, candidates, &labels))
                .ok_or_else(|| "unknown merge keep id".to_string())?;
            let merge_items = entry
                .get("merge")
                .and_then(Value::as_array)
                .ok_or_else(|| "merge ids must be an array".to_string())?;
            let mut merge = Vec::new();
            for raw in merge_items {
                let id = resolve_fact_id(raw, candidates, &labels)
                    .ok_or_else(|| "unknown merge id".to_string())?;
                if id == keep || merge.contains(&id) {
                    return Err("merge ids must be distinct and exclude keep".to_string());
                }
                merge.push(id);
            }
            if merge.is_empty() {
                return Err("merge list must not be empty".to_string());
            }
            merges.push(MergeVerdict { keep, merge });
        }
    }

    Ok(ConsolidationVerdict {
        kind,
        existing,
        new,
        merges,
    })
}

/// Build the database plan for one parsed verdict. Invalid or low-quality
/// actions are skipped rather than written.
pub fn build_plan(
    evidence: &Evidence,
    candidates: &[CandidateFact],
    verdict: &ConsolidationVerdict,
    max_chars: usize,
) -> ConsolidationPlan {
    let mut plan = ConsolidationPlan {
        evidence_id: evidence.id,
        observed_at: evidence.observed_at,
        ..ConsolidationPlan::default()
    };
    if verdict.kind == CandidateKind::Momentary {
        return plan;
    }
    let by_id: HashMap<i64, &CandidateFact> =
        candidates.iter().map(|fact| (fact.id, fact)).collect();
    let mut repeats: Vec<i64> = Vec::new();
    let mut updates: Vec<UpdateFactPlan> = Vec::new();

    for entry in &verdict.existing {
        let Some(candidate) = by_id.get(&entry.fact_id) else {
            continue;
        };
        match entry.effect {
            Effect::Unrelated => {}
            Effect::Repeats => {
                if !repeats.contains(&entry.fact_id) {
                    repeats.push(entry.fact_id);
                }
            }
            Effect::Changes | Effect::Ends => {
                let Some(raw) = entry.content.as_deref() else {
                    continue;
                };
                let trimmed = raw.trim();
                if trimmed.is_empty() || question_shaped(trimmed) {
                    continue;
                }
                if evidence.observed_at < candidate.updated_at {
                    continue;
                }
                let content = clip_text(trimmed, max_chars);
                if content == candidate.content {
                    if !repeats.contains(&entry.fact_id) {
                        repeats.push(entry.fact_id);
                    }
                } else {
                    updates.push(UpdateFactPlan {
                        fact_id: entry.fact_id,
                        content,
                        operation: if entry.effect == Effect::Ends {
                            "end".to_string()
                        } else {
                            "update".to_string()
                        },
                    });
                }
            }
        }
    }

    for entry in &verdict.new {
        let trimmed = entry.content.trim();
        if trimmed.is_empty() || question_shaped(trimmed) {
            continue;
        }
        let key = entry
            .key
            .as_deref()
            .and_then(|key| normalize_memory_key(&Value::String(key.to_string())));
        plan.creates.push(NewFactPlan {
            key,
            content: clip_text(trimmed, max_chars),
        });
    }

    let mut removed: HashSet<i64> = HashSet::new();
    let mut kept: HashSet<i64> = HashSet::new();
    let update_targets: HashSet<i64> = updates.iter().map(|update| update.fact_id).collect();
    for merge in &verdict.merges {
        if !by_id.contains_key(&merge.keep) {
            continue;
        }
        if removed.contains(&merge.keep) || kept.contains(&merge.keep) {
            continue;
        }
        let mut valid = !merge.merge.is_empty();
        for fact_id in &merge.merge {
            let Some(fact) = by_id.get(fact_id) else {
                valid = false;
                break;
            };
            if *fact_id == merge.keep
                || removed.contains(fact_id)
                || kept.contains(fact_id)
                || fact.pinned
                || update_targets.contains(fact_id)
            {
                valid = false;
                break;
            }
        }
        if !valid {
            continue;
        }
        let mut merge_ids = merge.merge.clone();
        merge_ids.sort_unstable();
        kept.insert(merge.keep);
        for id in &merge_ids {
            removed.insert(*id);
        }
        plan.merges.push(MergeFactPlan {
            keep: merge.keep,
            merge: merge_ids,
        });
    }

    plan.updates = updates;
    plan.repeats = repeats;
    plan
}

pub fn build_candidate_prompt(evidence: &Evidence, candidates: &[CandidateFact]) -> String {
    let mut lines = Vec::new();
    lines.push("New candidate:".to_string());
    lines.push(format!("[F1] {}", evidence.content));
    lines.push(format!(
        "key_hint: {}",
        evidence.key_hint.as_deref().unwrap_or("(none)")
    ));
    lines.push(format!("observed_at: {}", date_label(evidence.observed_at)));
    lines.push(String::new());
    lines.push("Existing facts to judge (one verdict for every entry):".to_string());
    if candidates.is_empty() {
        lines.push("(none)".to_string());
    } else {
        for (index, fact) in candidates.iter().enumerate() {
            lines.push(format!(
                "[O{}] key={} updated={} evidence={}: {}",
                index + 1,
                fact.key.as_deref().unwrap_or("(none)"),
                date_label(fact.updated_at),
                fact.evidence_count,
                fact.content
            ));
        }
    }
    lines.push(String::new());
    lines.push("Return the verdict JSON now.".to_string());
    lines.join("\n")
}

pub fn build_merge_confirmation_prompt(keep: &CandidateFact, merge: &CandidateFact) -> String {
    format!(
        "Fact A:\nkey={} updated={} content: {}\n\nFact B:\nkey={} updated={} content: {}\n\nReturn the decision JSON now.",
        keep.key.as_deref().unwrap_or("(none)"),
        date_label(keep.updated_at),
        keep.content,
        merge.key.as_deref().unwrap_or("(none)"),
        date_label(merge.updated_at),
        merge.content
    )
}

pub fn parse_merge_confirmation(content: &str) -> Option<bool> {
    let object = parse_json_object(content)?;
    match object.get("decision").and_then(Value::as_str) {
        Some("merge") => Some(true),
        Some("keep") => Some(false),
        _ => None,
    }
}

fn push_fact(facts: &mut Vec<Fact>, seen: &mut HashSet<i64>, fact: Fact) {
    if seen.insert(fact.id) {
        facts.push(fact);
    }
}

/// Return the bounded candidate facts for one evidence row.
pub fn candidates_for_evidence(
    store: &MemoryStore,
    evidence: &Evidence,
    limit: usize,
) -> Result<Vec<CandidateFact>, StoreError> {
    let limit = limit.max(1);
    let mut facts: Vec<Fact> = Vec::new();
    let mut seen: HashSet<i64> = HashSet::new();

    if let Some(key) = evidence.key_hint.as_deref()
        && let Some(fact) = store.get_fact_by_key(key)?
    {
        push_fact(&mut facts, &mut seen, fact);
    }
    for fact in store.pinned_facts(limit)? {
        push_fact(&mut facts, &mut seen, fact);
    }
    let tokens = tokenize_for_search(&evidence.content);
    if !tokens.is_empty() {
        let query = build_fts_match(tokens);
        for fact in store.search_facts(&query, limit)? {
            push_fact(&mut facts, &mut seen, fact);
        }
    }
    if store.stats()?.facts as usize <= limit {
        for fact in store.list_facts(limit, 0)? {
            push_fact(&mut facts, &mut seen, fact);
        }
    }
    facts.truncate(limit);

    let mut candidates = Vec::with_capacity(facts.len());
    for fact in facts {
        let evidence_count = store.evidence_count(fact.id)?;
        candidates.push(CandidateFact {
            id: fact.id,
            key: fact.key,
            content: fact.content,
            pinned: fact.pinned,
            updated_at: fact.updated_at,
            evidence_count,
        });
    }
    Ok(candidates)
}
