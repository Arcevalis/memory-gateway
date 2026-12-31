//! Port of the Python extractor unit tests plus prompt, key, window, parse,
//! response-content, and serialization edge coverage.

use sensen::config::Config;
use sensen::extractor::{
    ConversationEntry, EXTRACTION_MARKER, EXTRACTION_SYSTEM_PROMPT, ExtractionCounts,
    ExtractionUpdate, apply_extraction_update, build_extraction_user_prompt,
    build_visible_conversation, normalize_memory_key, parse_extraction_update, response_content,
};
use sensen::store::{Fact, MemoryStore};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

fn temp_store() -> (TempDir, MemoryStore) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let store = MemoryStore::open(dir.path().join("sensen.sqlite3")).expect("open temp store");
    (dir, store)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn fact(id: i64, key: Option<&str>, content: &str) -> Fact {
    Fact {
        id,
        key: key.map(str::to_string),
        content: content.to_string(),
        pinned: false,
        source: Some("auto".to_string()),
        created_at: 0,
        updated_at: 0,
        rank: None,
    }
}

fn update(remember: Vec<Value>, forget: Vec<Value>) -> ExtractionUpdate {
    ExtractionUpdate {
        remember,
        forget,
        summary: None,
    }
}

fn entry(role: &str, content: &str) -> ConversationEntry {
    ConversationEntry {
        role: role.to_string(),
        content: content.to_string(),
    }
}

fn fact_keys(store: &MemoryStore) -> Vec<String> {
    let mut keys: Vec<String> = store
        .list_facts(100, 0)
        .expect("list facts")
        .into_iter()
        .map(|fact| fact.key.unwrap_or_else(|| "<none>".to_string()))
        .collect();
    keys.sort();
    keys
}

// ----- parse_extraction_update / normalize_memory_key (Python test 1) -----

#[test]
fn parse_extraction_update_handles_fences_and_bad_shapes() {
    assert_eq!(parse_extraction_update(None), None);
    assert_eq!(parse_extraction_update(Some("")), None);
    assert_eq!(parse_extraction_update(Some("no json")), None);
    let parsed = parse_extraction_update(Some(
        "Here:\n```json\n{\"remember\": [{\"key\": \"x\", \"content\": \"y\"}], \"forget\": []}\n```\n",
    ));
    assert_eq!(
        parsed,
        Some(update(vec![json!({"key": "x", "content": "y"})], vec![]))
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": [], \"forget\": []}")),
        Some(update(vec![], vec![]))
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": \"bad\", \"forget\": []}")),
        None
    );
    assert_eq!(
        normalize_memory_key(&json!("Favorite Color!")),
        Some("favorite_color".to_string())
    );
    assert_eq!(normalize_memory_key(&json!(" ")), None);
    assert_eq!(normalize_memory_key(&json!(123)), None);
}

#[test]
fn parse_extraction_update_accepts_fences_prose_and_defaults() {
    let expected = update(vec![json!(1)], vec![json!("a")]);
    assert_eq!(
        parse_extraction_update(Some("```json\n{\"remember\":[1],\"forget\":[\"a\"]}\n```")),
        Some(expected.clone())
    );
    assert_eq!(
        parse_extraction_update(Some(
            "```json\n{\"remember\":[1],\"forget\":[\"a\"]}\n```\nDone."
        )),
        Some(expected.clone())
    );
    assert_eq!(
        parse_extraction_update(Some("Here: {\"remember\":[1],\"forget\":[\"a\"]} done")),
        Some(expected)
    );
    // The slice runs from the first `{` to the last `}` even when prose follows.
    assert_eq!(
        parse_extraction_update(Some("prefix {\"remember\":[]} suffix {")),
        Some(update(vec![], vec![]))
    );
    // CRLF and indented fences are accepted.
    assert_eq!(
        parse_extraction_update(Some("```json\r\n{\"remember\":[]}\r\n```")),
        Some(update(vec![], vec![]))
    );
    assert_eq!(
        parse_extraction_update(Some("  ```json\n  {\"remember\":[]}\n  ```  ")),
        Some(update(vec![], vec![]))
    );
    // Missing members default to empty arrays; items are not validated here.
    assert_eq!(
        parse_extraction_update(Some("{}")),
        Some(update(vec![], vec![]))
    );
    assert_eq!(
        parse_extraction_update(Some("{\"forget\": [\"a\"]}")),
        Some(update(vec![], vec![json!("a")]))
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": [1], \"forget\": []}")),
        Some(update(vec![json!(1)], vec![]))
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": [1]}")),
        Some(update(vec![json!(1)], vec![]))
    );
}

#[test]
fn parse_extraction_update_rejects_bad_json_and_shapes() {
    assert_eq!(parse_extraction_update(Some("{\"remember\": null}")), None);
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": [], \"forget\": null}")),
        None
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": \"bad\"}")),
        None
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": [], \"forget\": {}}")),
        None
    );
    assert_eq!(
        parse_extraction_update(Some("{\"remember\": [], \"forget\": []} trailing }")),
        None
    );
    assert_eq!(parse_extraction_update(Some("}{")), None);
    assert_eq!(parse_extraction_update(Some("[1, 2]")), None);
    assert_eq!(parse_extraction_update(Some("```\n```")), None);
    assert_eq!(parse_extraction_update(Some("{'remember': []}")), None);
    assert_eq!(parse_extraction_update(Some("   \n\t ")), None);
}

#[test]
fn normalize_memory_key_matches_python_rules() {
    let cases: &[(&str, Option<&str>)] = &[
        ("Favorite Color!", Some("favorite_color")),
        ("  Favorite Color!  ", Some("favorite_color")),
        ("A_B", Some("a_b")),
        ("a__b", Some("a__b")),
        ("123", Some("123")),
        ("Café", Some("caf")),
        ("İstanbul", Some("i_stanbul")),
        ("Hello   World--x", Some("hello_world_x")),
        ("Hello\tWorld\n", Some("hello_world")),
        ("  AbC  ", Some("abc")),
        ("A", None),
        ("x", None),
        ("_", None),
        ("!!a!!", None),
        (" ", None),
        ("", None),
    ];
    for (raw, expected) in cases {
        assert_eq!(
            normalize_memory_key(&json!(raw)),
            (*expected).map(str::to_string),
            "key {raw:?}"
        );
    }
    for raw in [
        json!(123),
        json!(1.5),
        json!(true),
        Value::Null,
        json!([]),
        json!({}),
    ] {
        assert_eq!(normalize_memory_key(&raw), None, "non-string key {raw}");
    }
    // Keys are stripped of surrounding underscores before the 60-char cap.
    let long = "a".repeat(70);
    assert_eq!(normalize_memory_key(&json!(long)), Some("a".repeat(60)));
    let trailing = format!("{}_b", "a".repeat(59));
    assert_eq!(
        normalize_memory_key(&json!(trailing)),
        Some(format!("{}_", "a".repeat(59)))
    );
}

// ----- Prompt exactness -----

#[test]
fn extraction_system_prompt_is_exact() {
    assert_eq!(EXTRACTION_MARKER, "SENSEN_EXTRACTOR_V1");
    assert!(EXTRACTION_SYSTEM_PROMPT.starts_with("[SENSEN_EXTRACTOR_V1]\n"));
    assert!(EXTRACTION_SYSTEM_PROMPT.ends_with(
        "- If nothing is worth remembering or forgetting, return empty remember/forget arrays and omit or leave summary empty.\n"
    ));
    // Character count and digest are pinned to the current prompt.
    assert_eq!(EXTRACTION_SYSTEM_PROMPT.chars().count(), 3099);
    assert_eq!(EXTRACTION_SYSTEM_PROMPT.lines().count(), 19);
    assert_eq!(
        sha256_hex(EXTRACTION_SYSTEM_PROMPT.as_bytes()),
        "0a97b738680ad37c7eb3fdd8061e036cd62d4a7d23e63e141cc2371fabde848d"
    );
    assert!(EXTRACTION_SYSTEM_PROMPT.contains(
        "Return ONLY one JSON object, with no markdown fences and no prose, in this exact shape:\n{\"remember\":[{\"key\":\"short_snake_case_key\",\"content\":\"self-contained fact in third person\"}],\"forget\":[\"existing_key\"],\"summary\":\"concise current-thread state, or empty to leave unchanged\"}\n"
    ));
    // F-string braces were unescaped: single braces only.
    assert!(!EXTRACTION_SYSTEM_PROMPT.contains("{{"));
    assert!(!EXTRACTION_SYSTEM_PROMPT.contains("}}"));
    // All twelve rules bullets are present.
    assert_eq!(
        EXTRACTION_SYSTEM_PROMPT
            .lines()
            .filter(|line| line.starts_with("- "))
            .count(),
        12
    );
    assert!(
        EXTRACTION_SYSTEM_PROMPT
            .contains("Use the user's messages as evidence. Assistant messages are context only")
    );
    assert!(EXTRACTION_SYSTEM_PROMPT.contains(
        "Do not treat in-character roleplay, fictional, hypothetical, or game-scene statements as lasting facts or preferences."
    ));
    assert!(EXTRACTION_SYSTEM_PROMPT.contains(
        "never merge conflicting preferences into one unconditional statement; when uncertain, save nothing."
    ));
    assert!(EXTRACTION_SYSTEM_PROMPT.contains(
        "A change, correction, or replacement (\"now\", \"actually\", \"instead of\", or a new value) is not a forget request: emit one `remember` entry for the current value and do not list that key in `forget`."
    ));
}

// ----- apply_extraction_update (Python tests 2 and 3) -----

#[test]
fn apply_extraction_update_updates_and_forgets() {
    let (_dir, store) = temp_store();
    let config = Config::default();
    store
        .upsert_fact(
            "The user's favorite color is teal.",
            Some("favorite_color"),
            None,
            Some("auto"),
        )
        .expect("seed fact");

    let first = update(
        vec![json!({"key": "Favorite Color!", "content": "The user's favorite color is navy."})],
        vec![json!("favorite_color")],
    );
    let counts = apply_extraction_update(&store, &first, &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 1,
            forgotten: 0,
        }
    );
    let facts = store.list_facts(100, 0).expect("list facts");
    assert_eq!(facts.len(), 1);
    assert_eq!(facts[0].key.as_deref(), Some("favorite_color"));
    assert_eq!(facts[0].content, "The user's favorite color is navy.");
    assert_eq!(facts[0].source.as_deref(), Some("auto"));
    assert!(!facts[0].pinned);

    let second = update(vec![], vec![json!("favorite_color"), json!("missing_key")]);
    let counts = apply_extraction_update(&store, &second, &config).expect("apply forget");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 0,
            forgotten: 1,
        }
    );
    assert!(store.list_facts(100, 0).expect("list facts").is_empty());
}

#[test]
fn apply_extraction_update_limits_and_clips() {
    let (_dir, store) = temp_store();
    let config = Config::default();
    let items: Vec<Value> = (0..config.extract_max_items + 3)
        .map(|index| {
            json!({
                "key": format!("item_{index}"),
                "content": "x".repeat(config.extract_fact_max_chars + 100),
            })
        })
        .collect();
    let counts =
        apply_extraction_update(&store, &update(items, vec![]), &config).expect("apply update");
    assert_eq!(counts.remembered, config.extract_max_items);
    let facts = store.list_facts(100, 0).expect("list facts");
    assert_eq!(facts.len(), config.extract_max_items);
    let expected = format!("{}...", "x".repeat(config.extract_fact_max_chars - 3));
    for fact in &facts {
        assert!(fact.content.chars().count() <= config.extract_fact_max_chars);
        assert_eq!(fact.content, expected);
    }
    let keys: Vec<String> = facts.iter().filter_map(|fact| fact.key.clone()).collect();
    for index in 0..config.extract_max_items {
        assert!(keys.contains(&format!("item_{index}")));
    }
    assert!(!keys.contains(&format!("item_{}", config.extract_max_items)));
}

#[test]
fn apply_extraction_update_generates_auto_keys_and_counts_duplicates() {
    let (_dir, store) = temp_store();
    let config = Config {
        extract_max_items: 20,
        ..Config::default()
    };
    let numeric_key_auto = format!("auto_{}", &sha256_hex(b"Key is numeric.")[..12]);
    let items = vec![
        json!({"content": "  User prefers tea.  "}),
        json!({"key": "!!", "content": "用户喜欢茶。"}),
        json!({"key": "x", "content": "User's favorite color is teal."}),
        json!({"key": 123, "content": "Key is numeric."}),
        json!({"key": "valid_key", "content": "  Stored with valid key.  "}),
        json!({"key": "ignored_blank", "content": "   "}),
        json!("not an object"),
        json!({"key": "missing_content"}),
        json!({"key": "non_string_content", "content": ["x"]}),
        json!({"key": "dup", "content": "First duplicate content."}),
        json!({"key": "dup", "content": "Second duplicate content."}),
    ];
    let counts =
        apply_extraction_update(&store, &update(items, vec![]), &config).expect("apply update");
    // Five valid auto/valid-key items + two duplicate-key upserts; invalid shapes
    // and blank content are skipped.
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 7,
            forgotten: 0,
        }
    );
    let mut expected = vec![
        "auto_91b401d5016e".to_string(),
        "auto_c721b04d375d".to_string(),
        "auto_f4ca352bc9bb".to_string(),
        numeric_key_auto,
        "dup".to_string(),
        "valid_key".to_string(),
    ];
    expected.sort();
    assert_eq!(fact_keys(&store), expected);

    let tea = store
        .get_fact_by_key("auto_f4ca352bc9bb")
        .expect("read fact")
        .expect("auto keyed fact for 'User prefers tea.'");
    assert_eq!(tea.content, "User prefers tea.");
    assert_eq!(tea.source.as_deref(), Some("auto"));
    assert!(!tea.pinned);

    let unicode = store
        .get_fact_by_key("auto_91b401d5016e")
        .expect("read fact")
        .expect("auto keyed fact for Unicode content");
    assert_eq!(unicode.content, "用户喜欢茶。");

    let valid = store
        .get_fact_by_key("valid_key")
        .expect("read fact")
        .expect("valid key fact");
    assert_eq!(valid.content, "Stored with valid key.");

    let dup = store
        .get_fact_by_key("dup")
        .expect("read fact")
        .expect("duplicate key fact");
    assert_eq!(dup.content, "Second duplicate content.");
}

#[test]
fn apply_extraction_update_auto_key_uses_clipped_content() {
    let (_dir, store) = temp_store();
    let config = Config {
        extract_fact_max_chars: 20,
        ..Config::default()
    };
    let clipped_y = format!("{}...", "y".repeat(17));
    let clipped_z = format!("{}...", "z".repeat(17));
    let key_y = format!("auto_{}", &sha256_hex(clipped_y.as_bytes())[..12]);
    let key_z = format!("auto_{}", &sha256_hex(clipped_z.as_bytes())[..12]);
    // The auto key hashes the clipped content, not the raw model output.
    let raw_key_y = format!("auto_{}", &sha256_hex("y".repeat(100).as_bytes())[..12]);
    assert_ne!(key_y, raw_key_y);

    let items = vec![
        json!({"content": format!("  {}  ", "y".repeat(100))}),
        json!({"key": "!", "content": "z".repeat(100)}),
    ];
    let counts =
        apply_extraction_update(&store, &update(items, vec![]), &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 2,
            forgotten: 0,
        }
    );
    let mut expected = vec![key_y.clone(), key_z.clone()];
    expected.sort();
    assert_eq!(fact_keys(&store), expected);
    let y = store
        .get_fact_by_key(&key_y)
        .expect("read fact")
        .expect("clipped auto fact y");
    assert_eq!(y.content, clipped_y);
    assert_eq!(y.content.chars().count(), 20);
    let z = store
        .get_fact_by_key(&key_z)
        .expect("read fact")
        .expect("clipped auto fact z");
    assert_eq!(z.content, clipped_z);
}

#[test]
fn apply_extraction_update_rejects_question_shaped_auto_facts() {
    let (_dir, store) = temp_store();
    let config = Config::default();
    let items = vec![
        json!({"key": "tea_question", "content": "Does the user like tea?"}),
        json!({"key": "unicode_question", "content": "用户喜欢茶吗？"}),
        json!({"key": "quoted_question", "content": "\"Does the user like tea?\""}),
        json!({"key": "curly_question", "content": "Should the user move? \u{201d}"}),
        json!({"key": "statement", "content": "The user prefers tea."}),
    ];
    let counts =
        apply_extraction_update(&store, &update(items, vec![]), &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 1,
            forgotten: 0,
        }
    );
    assert_eq!(fact_keys(&store), vec!["statement".to_string()]);
    let facts = store.list_facts(100, 0).expect("list facts");
    assert_eq!(facts[0].content, "The user prefers tea.");
}

#[test]
fn apply_extraction_update_checks_question_shape_before_clipping() {
    let (_dir, store) = temp_store();
    let config = Config {
        extract_fact_max_chars: 40,
        ..Config::default()
    };
    let long_question = format!("{}?", "q".repeat(100));
    let items = vec![json!({
        "key": "long_question",
        "content": long_question,
    })];
    let counts =
        apply_extraction_update(&store, &update(items, vec![]), &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 0,
            forgotten: 0,
        }
    );
    assert!(store.list_facts(100, 0).expect("list facts").is_empty());
}

#[test]
fn apply_extraction_update_slices_before_validation() {
    let (_dir, store) = temp_store();
    let config = Config {
        extract_max_items: 2,
        ..Config::default()
    };

    // Only the first two raw entries are considered, and both are invalid.
    let first = update(
        vec![
            json!("not an object"),
            json!({"key": "ignored", "content": "   "}),
            json!({"key": "valid_but_past_limit", "content": "Should not be stored."}),
            json!({"key": "also_past_limit", "content": "Should not be stored."}),
        ],
        vec![],
    );
    let counts = apply_extraction_update(&store, &first, &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 0,
            forgotten: 0,
        }
    );
    assert!(store.list_facts(100, 0).expect("list facts").is_empty());

    // Two valid items within the limit are stored; the third is ignored.
    let second = update(
        vec![
            json!({"key": "first", "content": "First fact."}),
            json!({"key": "second", "content": "Second fact."}),
            json!({"key": "third", "content": "Third fact."}),
        ],
        vec![],
    );
    let counts = apply_extraction_update(&store, &second, &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 2,
            forgotten: 0,
        }
    );
    assert_eq!(
        fact_keys(&store),
        vec!["first".to_string(), "second".to_string()]
    );
}

#[test]
fn apply_extraction_update_remember_wins_over_forget() {
    let (_dir, store) = temp_store();
    let config = Config::default();
    store
        .upsert_fact("Old color fact.", Some("fav_color"), None, Some("auto"))
        .expect("seed color fact");
    store
        .upsert_fact("Old timezone fact.", Some("timezone"), None, Some("auto"))
        .expect("seed timezone fact");

    // Remembering an existing key prevents it from being forgotten, including
    // across raw spellings that normalize to the same key.
    let update = update(
        vec![json!({"key": "Fav Color!", "content": "New color fact."})],
        vec![
            json!("fav_color"),
            json!("  Fav Color!  "),
            json!("timezone"),
            json!("never_existed"),
        ],
    );
    let counts = apply_extraction_update(&store, &update, &config).expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 1,
            forgotten: 1,
        }
    );
    let color = store
        .get_fact_by_key("fav_color")
        .expect("read fact")
        .expect("updated color fact");
    assert_eq!(color.content, "New color fact.");
    assert!(
        store
            .get_fact_by_key("timezone")
            .expect("read fact")
            .is_none()
    );
    assert_eq!(fact_keys(&store), vec!["fav_color".to_string()]);
}

#[test]
fn apply_extraction_update_handles_empty_updates_and_invalid_items() {
    let (_dir, store) = temp_store();
    let config = Config::default();
    let counts = apply_extraction_update(&store, &update(vec![], vec![]), &config)
        .expect("apply empty update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 0,
            forgotten: 0,
        }
    );

    // Non-string and unnormalizable forget entries are ignored; normalized
    // forget entries delete existing facts.
    store
        .upsert_fact("Keep me.", Some("keep_me"), None, Some("auto"))
        .expect("seed fact");
    let counts = apply_extraction_update(
        &store,
        &update(vec![], vec![json!(5), json!("!"), json!("  Keep Me!  ")]),
        &config,
    )
    .expect("apply forget");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 0,
            forgotten: 1,
        }
    );
    assert!(store.list_facts(100, 0).expect("list facts").is_empty());

    // An invalid remember item does not protect its key from being forgotten.
    store
        .upsert_fact("Existing.", Some("bad_remember"), None, Some("auto"))
        .expect("seed fact");
    let counts = apply_extraction_update(
        &store,
        &update(
            vec![json!({"key": "bad_remember", "content": "   "})],
            vec![json!("bad_remember")],
        ),
        &config,
    )
    .expect("apply update");
    assert_eq!(
        counts,
        ExtractionCounts {
            remembered: 0,
            forgotten: 1,
        }
    );
    assert!(store.list_facts(100, 0).expect("list facts").is_empty());
}

// ----- build_visible_conversation (Python test 4) -----

#[test]
fn build_visible_conversation_drops_tools_and_reasoning() {
    let messages = [
        json!({"role": "system", "content": "system prompt"}),
        json!({"role": "user", "content": "Hello"}),
        json!({"role": "assistant", "content": "Visible.", "reasoning_content": "hidden"}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{"id": "x", "function": {"name": "f", "arguments": "{}"}}],
        }),
        json!({"role": "tool", "content": "tool result", "tool_call_id": "x"}),
    ];
    let visible = build_visible_conversation(&messages, "Final answer.", 8, 1000);
    assert_eq!(
        visible,
        vec![
            entry("user", "Hello"),
            entry("assistant", "Visible."),
            entry("assistant", "Final answer."),
        ]
    );
    for item in &visible {
        assert!(!item.content.contains("hidden"));
        assert!(!item.content.contains("tool result"));
        assert!(!item.content.contains("system prompt"));
    }
}

#[test]
fn build_visible_conversation_windows_messages_and_chars() {
    // The char budget is consumed from the end; an older entry is dropped when
    // newer entries exhaust the budget.
    let messages = [
        json!({"role": "user", "content": "AAAA"}),
        json!({"role": "assistant", "content": "BBBB"}),
    ];
    assert_eq!(
        build_visible_conversation(&messages, "CCCC", 8, 20),
        vec![entry("assistant", "BBBB"), entry("assistant", "CCCC")]
    );

    // Clipping to <= 3 chars keeps a plain prefix with no ellipsis.
    assert_eq!(
        build_visible_conversation(&[json!({"role": "user", "content": "abcdef"})], "xy", 8, 12),
        vec![entry("user", "ab"), entry("assistant", "xy")]
    );

    // Clipping to > 3 chars strips trailing whitespace and appends "...".
    assert_eq!(
        build_visible_conversation(
            &[json!({"role": "user", "content": "abcdefghij"})],
            "xyz",
            8,
            20
        ),
        vec![entry("user", "abcdef..."), entry("assistant", "xyz")]
    );

    // Character counts are Unicode scalars, not bytes.
    assert_eq!(
        build_visible_conversation(&[json!({"role": "user", "content": "ééééé"})], "ok", 8, 11),
        vec![entry("user", "é"), entry("assistant", "ok")]
    );

    // The message window keeps the last N entries (the final answer counts).
    let three = [
        json!({"role": "user", "content": "a"}),
        json!({"role": "user", "content": "b"}),
        json!({"role": "user", "content": "c"}),
    ];
    assert_eq!(
        build_visible_conversation(&three, "d", 2, 1000),
        vec![entry("user", "c"), entry("assistant", "d")]
    );

    // Once the remaining budget is <= 0, older entries are not included.
    let older = [
        json!({"role": "user", "content": "a"}),
        json!({"role": "assistant", "content": "b"}),
    ];
    assert_eq!(
        build_visible_conversation(&older, "c", 8, 4),
        vec![entry("assistant", "c")]
    );

    // A zero char budget yields an empty conversation.
    assert!(
        build_visible_conversation(&[json!({"role": "user", "content": "x"})], "y", 8, 0)
            .is_empty()
    );
}

#[test]
fn build_visible_conversation_filters_and_dedupes() {
    // A trimmed final answer equal to the last visible assistant turn is not
    // appended twice.
    let messages = [json!({"role": "assistant", "content": "  Final.  "})];
    assert_eq!(
        build_visible_conversation(&messages, "  Final.  ", 8, 1000),
        vec![entry("assistant", "Final.")]
    );
    let messages = [
        json!({"role": "user", "content": "Hello"}),
        json!({"role": "assistant", "content": "Final."}),
    ];
    assert_eq!(
        build_visible_conversation(&messages, "Final.", 8, 1000),
        vec![entry("user", "Hello"), entry("assistant", "Final.")]
    );

    // The final answer is appended after a different last entry.
    assert_eq!(
        build_visible_conversation(
            &[json!({"role": "user", "content": "Hello"})],
            "Final.",
            8,
            1000
        ),
        vec![entry("user", "Hello"), entry("assistant", "Final.")]
    );

    // Empty or whitespace-only final answers are ignored.
    assert_eq!(
        build_visible_conversation(
            &[json!({"role": "user", "content": "Hello"})],
            "  \n ",
            8,
            1000
        ),
        vec![entry("user", "Hello")]
    );
    assert!(build_visible_conversation(&[], "   ", 8, 1000).is_empty());

    // Reasoning-only assistants, truthy tool_calls, system/tool/unknown roles,
    // non-object messages, and blank content are all dropped. An empty
    // tool_calls array is falsy and does not hide the assistant content.
    let messages = [
        json!({"role": "assistant", "content": "", "reasoning_content": "hidden"}),
        json!({"role": "assistant", "content": "before tool", "tool_calls": [{"id": "x"}]}),
        json!({"role": "assistant", "content": "kept", "tool_calls": []}),
        json!({"role": "system", "content": "sys"}),
        json!({"role": "tool", "content": "tool"}),
        json!({"role": 7, "content": "bad role"}),
        json!("not an object"),
        json!({"role": "user", "content": "   "}),
    ];
    assert_eq!(
        build_visible_conversation(&messages, "Final.", 8, 1000),
        vec![entry("assistant", "kept"), entry("assistant", "Final.")]
    );

    // Assistant content parts are joined with newlines; reasoning is ignored.
    let messages = [json!({
        "role": "assistant",
        "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}],
        "reasoning_content": "hidden",
    })];
    assert_eq!(
        build_visible_conversation(&messages, "", 8, 1000),
        vec![entry("assistant", "A\nB")]
    );

    // User media parts become short placeholders.
    let messages = [
        json!({"role": "user", "content": "Describe this image."}),
        json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Hi"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }),
    ];
    assert_eq!(
        build_visible_conversation(&messages, "", 8, 1000),
        vec![
            entry("user", "Describe this image."),
            entry("user", "Hi\n[image]")
        ]
    );

    // Assistant content list: bare strings and text parts count; other parts
    // are ignored.
    let messages = [json!({
        "role": "assistant",
        "content": [
            "part one",
            {"type": "text", "text": "part two"},
            {"type": "image_url", "image_url": {}},
        ],
    })];
    assert_eq!(
        build_visible_conversation(&messages, "", 8, 1000),
        vec![entry("assistant", "part one\npart two")]
    );
}

// ----- build_extraction_user_prompt -----

#[test]
fn build_extraction_user_prompt_formats_memories_and_conversation() {
    let facts = [
        fact(1, Some("favorite_color"), "User's favorite color is teal."),
        fact(2, None, "unkeyed ignored"),
        fact(3, Some(""), "empty key ignored"),
        fact(4, Some("timezone"), "User lives in Paris."),
    ];
    let conversation = [entry("user", "Hello"), entry("assistant", "Hi")];
    let prompt = build_extraction_user_prompt(&conversation, &facts, 220);
    assert_eq!(
        prompt,
        "Existing memories (key -> content):\n- favorite_color: User's favorite color is teal.\n- timezone: User lives in Paris.\n\nRecent conversation:\nUSER: Hello\nASSISTANT: Hi\n\nReturn the memory update JSON now."
    );
}

#[test]
fn build_extraction_user_prompt_handles_empty_clips_and_roles() {
    let empty = build_extraction_user_prompt(&[], &[], 220);
    assert_eq!(
        empty,
        "Existing memories (key -> content):\n- (none)\n\nRecent conversation:\nUSER: (no visible conversation)\n\nReturn the memory update JSON now."
    );

    // Only unkeyed facts count as none.
    let unkeyed = build_extraction_user_prompt(&[], &[fact(1, None, "no key")], 220);
    assert!(unkeyed.contains("- (none)\n"));
    assert!(!unkeyed.contains("no key"));

    // Existing fact content is clipped by Unicode character count.
    let clipped =
        build_extraction_user_prompt(&[], &[fact(1, Some("long"), "abcdefghijklmno")], 10);
    assert!(clipped.contains("- long: abcdefg...\n"));

    let unicode =
        build_extraction_user_prompt(&[], &[fact(1, Some("long"), "ééééééééééééééé")], 10);
    assert!(unicode.contains("- long: ééééééé...\n"));

    // A zero clip budget yields an empty content after the separator.
    let zero = build_extraction_user_prompt(&[], &[fact(1, Some("key"), "content")], 0);
    assert!(zero.contains("- key: \n"));

    // Entry roles are uppercased, including unusual roles.
    let roles = build_extraction_user_prompt(&[entry("user", "u"), entry("tool", "t")], &[], 220);
    assert!(roles.contains("USER: u\nTOOL: t\n"));
}

#[test]
fn default_existing_fact_view_shows_full_stored_fact() {
    let config = Config::default();
    let content = "x".repeat(config.extract_fact_max_chars);
    let prompt = build_extraction_user_prompt(
        &[],
        &[fact(1, Some("full_fact"), &content)],
        config.extract_existing_fact_chars,
    );
    assert!(prompt.contains(&format!("- full_fact: {content}\n")));
    assert_eq!(config.extract_existing_fact_chars, 500);
}

// ----- response_content -----

#[test]
fn response_content_extracts_string_and_list_content() {
    assert_eq!(
        response_content(&json!({"choices": [{"message": {"content": "hi"}}]})),
        Some("hi".to_string())
    );
    assert_eq!(
        response_content(&json!({"choices": [{"message": {"content": ""}}]})),
        Some(String::new())
    );

    let parts = json!({
        "choices": [{"message": {"content": [
            {"text": "a"},
            {"type": "text", "text": "b"},
            {"text": 1},
            "x",
            null,
        ]}}]
    });
    assert_eq!(response_content(&parts), Some("ab".to_string()));

    // A list with only an empty text part is present-but-empty, not None.
    assert_eq!(
        response_content(&json!({"choices": [{"message": {"content": [{"text": ""}]}}]})),
        Some(String::new())
    );
    // A list with no usable text parts is None.
    assert_eq!(
        response_content(&json!({"choices": [{"message": {"content": []}}]})),
        None
    );
    assert_eq!(
        response_content(&json!({"choices": [{"message": {"content": [{"type": "image_url"}]}}]})),
        None
    );

    // Only the first choice is used.
    let two = json!({
        "choices": [
            {"message": {"content": "first"}},
            {"message": {"content": "second"}},
        ]
    });
    assert_eq!(response_content(&two), Some("first".to_string()));

    // Extra fields are ignored.
    let extra = json!({
        "id": "chatcmpl-mock",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok", "tool_calls": []},
        }],
        "usage": {"total_tokens": 1},
    });
    assert_eq!(response_content(&extra), Some("ok".to_string()));
}

#[test]
fn response_content_rejects_non_string_list_and_bad_shapes() {
    for content in [json!(null), json!(3), json!(true), json!({"text": "x"})] {
        assert_eq!(
            response_content(&json!({"choices": [{"message": {"content": content}}]})),
            None,
            "unexpected content {content}"
        );
    }
    let bad = [
        json!([]),
        json!("x"),
        json!({"choices": []}),
        json!({"choices": "bad"}),
        json!({"choices": [1]}),
        json!({"choices": [{}]}),
        json!({"choices": [{"message": "bad"}]}),
        json!({"choices": [{"message": {}}]}),
        json!({}),
    ];
    for data in bad {
        assert_eq!(response_content(&data), None, "unexpected data {data}");
    }
}

// ----- Serialization -----

#[test]
fn serialization_matches_python_field_order() {
    assert_eq!(
        serde_json::to_string(&entry("user", "Hello")).expect("serialize entry"),
        "{\"role\":\"user\",\"content\":\"Hello\"}"
    );
    let counts = ExtractionCounts {
        remembered: 2,
        forgotten: 1,
    };
    assert_eq!(
        serde_json::to_string(&counts).expect("serialize counts"),
        "{\"remembered\":2,\"forgotten\":1}"
    );
}
