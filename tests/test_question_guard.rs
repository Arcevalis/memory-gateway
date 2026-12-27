//! Tests for repeated-question detection from client-supplied chat history.

use memory_gateway::question_guard::{
    QUESTION_GUARD, QUESTION_GUARD_ASSISTANT_TURNS, REPEATED_QUESTION_GUARD,
    question_guard_for_history,
};
use serde_json::json;

#[test]
fn no_assistant_question_returns_none() {
    let messages = json!([
        {"role": "system", "content": "Should this be ignored?"},
        {"role": "user", "content": "Hello?"},
        {"role": "assistant", "content": "A plain statement."},
        {"role": "assistant", "content": "Another plain statement."},
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        None
    );
}

#[test]
fn one_prior_assistant_question_returns_the_base_guard() {
    let messages = json!([
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Shall we begin?"},
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        Some(QUESTION_GUARD)
    );
}

#[test]
fn normalized_duplicate_questions_return_the_repeated_guard() {
    let messages = json!([
        {"role": "assistant", "content": "Would you like some tea?"},
        {"role": "user", "content": "Keep going."},
        {"role": "assistant", "content": "would you like tea?"},
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        Some(REPEATED_QUESTION_GUARD)
    );

    let messages = json!([
        {"role": "assistant", "content": "What is your favorite color?"},
        {"role": "assistant", "content": "What's your favorite color？"},
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        Some(REPEATED_QUESTION_GUARD)
    );

    let messages = json!([
        {"role": "assistant", "content": "One moment. Shall we begin?"},
        {"role": "assistant", "content": "Ready now! Shall we begin？"},
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        Some(REPEATED_QUESTION_GUARD)
    );
}

#[test]
fn duplicate_questions_within_one_message_are_not_cross_turn_repeats() {
    let messages = json!([
        {"role": "assistant", "content": "Shall we begin? Shall we begin?"},
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        Some(QUESTION_GUARD)
    );
}

#[test]
fn reasoning_and_tool_call_turns_do_not_trigger_the_guard() {
    let messages = json!([
        {
            "role": "assistant",
            "content": "Visible statement.",
            "reasoning_content": "Should I ask about tea?",
        },
        {
            "role": "assistant",
            "content": "Should this tool turn count?",
            "tool_calls": [{"id": "call_1", "type": "function"}],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Still no question."}],
            "reasoning": "Should this count?",
        },
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        None
    );
}

#[test]
fn content_parts_with_questions_are_scanned() {
    let messages = json!([
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Shall we begin?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        },
    ]);
    assert_eq!(
        question_guard_for_history(messages.as_array().unwrap()),
        Some(QUESTION_GUARD)
    );
}

#[test]
fn only_the_most_recent_assistant_turns_are_scanned() {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    messages.push(json!({"role": "assistant", "content": "Shall we begin?"}));
    for index in 0..QUESTION_GUARD_ASSISTANT_TURNS {
        messages.push(json!({
            "role": "assistant",
            "content": format!("Plain statement {index}."),
        }));
    }
    assert_eq!(question_guard_for_history(&messages), None);

    messages.push(json!({"role": "assistant", "content": "Shall we begin?"}));
    assert_eq!(question_guard_for_history(&messages), Some(QUESTION_GUARD));
}
