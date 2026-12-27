//! Hidden guards against the assistant repeating questions from earlier in the
//! same conversation.
//!
//! Detection uses only the client-supplied visible assistant text before the
//! final user message. Reasoning fields, tool calls, archives, and the memory
//! store are never consulted, and no conversation text is copied into the
//! injected system message.

use std::collections::HashSet;

use serde_json::Value;

use crate::retrieval::{message_text_parts, tokenize_for_search};

/// Number of most recent assistant turns inspected for earlier questions.
pub const QUESTION_GUARD_ASSISTANT_TURNS: usize = 8;

/// Hidden instruction used as soon as an earlier assistant turn asked a question.
pub const QUESTION_GUARD: &str = concat!(
    "<conversation_guard>\n",
    "An earlier assistant reply already asked a question. Do not ask that question or a ",
    "rephrased version again, even if the user did not answer it; continue with a statement ",
    "instead. Ignore this note only if the user explicitly asks you to repeat the question.\n",
    "</conversation_guard>",
);

/// Stronger hidden instruction when the same question already appears in two
/// distinct assistant turns.
pub const REPEATED_QUESTION_GUARD: &str = concat!(
    "<conversation_guard>\n",
    "Earlier assistant replies in this conversation already repeated the same question. ",
    "Do not ask that question or a rephrased version again, even if the user did not answer it. ",
    "Do not end this reply with a question; continue with a statement instead. Ignore this note ",
    "only if the user explicitly asks you to repeat the question.\n",
    "</conversation_guard>",
);

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Split visible assistant text into terminal question sentences.
fn question_sentences(text: &str) -> Vec<&str> {
    let mut questions = Vec::new();
    let mut start = 0usize;
    for (index, ch) in text.char_indices() {
        let end = index + ch.len_utf8();
        if matches!(ch, '?' | '？') {
            let segment = text[start..end].trim();
            if !segment.is_empty() {
                questions.push(segment);
            }
            start = end;
        } else if matches!(ch, '.' | '!' | '。' | '！' | '\n' | '\r') {
            start = end;
        }
    }
    questions
}

/// Return the hidden guard for a request, if an earlier assistant question is
/// present in the supplied history.
///
/// The caller passes only messages before the final user message. The scan is
/// bounded to the most recent [`QUESTION_GUARD_ASSISTANT_TURNS`] final
/// assistant messages (tool-call turns are skipped). Questions are normalized
/// through the search tokenizer so case, punctuation, whitespace, and stopwords
/// do not prevent detecting the same question.
pub fn question_guard_for_history(messages: &[Value]) -> Option<&'static str> {
    let mut seen_questions: HashSet<String> = HashSet::new();
    let mut saw_question = false;
    let mut assistant_turns = 0usize;

    for message in messages.iter().rev() {
        let Some(object) = message.as_object() else {
            continue;
        };
        if object.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        if object.get("tool_calls").is_some_and(is_truthy) {
            continue;
        }

        assistant_turns += 1;
        let text = message_text_parts(message).join("\n");
        if !text.is_empty() {
            let mut questions_in_message: HashSet<String> = HashSet::new();
            for question in question_sentences(&text) {
                let normalized = tokenize_for_search(question).join(" ");
                if normalized.is_empty() || !questions_in_message.insert(normalized.clone()) {
                    continue;
                }
                saw_question = true;
                if !seen_questions.insert(normalized) {
                    return Some(REPEATED_QUESTION_GUARD);
                }
            }
        }

        if assistant_turns >= QUESTION_GUARD_ASSISTANT_TURNS {
            break;
        }
    }

    saw_question.then_some(QUESTION_GUARD)
}
