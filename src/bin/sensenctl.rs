//! sensenctl: authenticated admin CLI for SenSen.

use std::os::unix::fs::PermissionsExt;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use reqwest::{Client, Method, Url};
use sensen::config::{Config, expand_tilde};
use serde_json::{Map, Value};

#[derive(Parser, Debug)]
#[command(name = "sensenctl", about = "Administer SenSen.")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Add or update an explicit fact
    #[command(name = "add-fact")]
    AddFact {
        content: String,
        #[arg(long)]
        key: Option<String>,
        #[arg(long, conflicts_with = "unpinned")]
        pinned: bool,
        #[arg(long, conflicts_with = "pinned")]
        unpinned: bool,
        #[arg(long)]
        source: Option<String>,
    },
    /// List explicit facts
    #[command(name = "list-facts")]
    ListFacts {
        #[arg(long, default_value_t = 100)]
        limit: i64,
    },
    /// Delete an explicit fact
    #[command(name = "delete-fact")]
    DeleteFact { id: i64 },
    /// Show a fact's change history and evidence
    #[command(name = "history-fact")]
    HistoryFact { id: i64 },
    /// List archived exchanges
    #[command(name = "list-exchanges")]
    ListExchanges {
        #[arg(long, default_value_t = 20)]
        limit: i64,
    },
    /// Delete an archived exchange
    #[command(name = "delete-exchange")]
    DeleteExchange { id: i64 },
    /// List conversation summaries
    #[command(name = "list-conversations")]
    ListConversations {
        #[arg(long, default_value_t = 100)]
        limit: i64,
        #[arg(long, default_value_t = 0)]
        offset: i64,
    },
    /// Delete a conversation summary
    #[command(name = "delete-conversation")]
    DeleteConversation { id: i64 },
    /// Retry failed evidence and drain pending consolidation
    Consolidate,
    /// Search facts and exchanges
    Search {
        query: String,
        #[arg(long, default_value_t = 8)]
        limit: i64,
    },
    /// Show memory counts and database size
    Stats,
    /// Export memory as JSON
    Export { file: String },
    /// Import a memory JSON export
    Import { file: String },
}

fn admin_url(config: &Config) -> String {
    let override_url = std::env::var("SENSEN_ADMIN_URL")
        .unwrap_or_default()
        .trim()
        .to_owned();
    if !override_url.is_empty() {
        return override_url.trim_end_matches('/').to_owned();
    }
    let mut host = config.bind.as_str();
    if matches!(host, "0.0.0.0" | "::" | "") {
        host = "127.0.0.1";
    }
    format!("http://{host}:{}", config.port)
}

fn make_client(config: &Config) -> Client {
    let mut headers = reqwest::header::HeaderMap::new();
    if !config.allow_no_auth
        && !config.token.is_empty()
        && let Ok(value) =
            reqwest::header::HeaderValue::from_str(&format!("Bearer {}", config.token))
    {
        headers.insert(reqwest::header::AUTHORIZATION, value);
    }
    Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .default_headers(headers)
        .build()
        .unwrap_or_else(|_| Client::new())
}

fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| other.to_string()),
    }
}

fn error_detail(text: &str) -> String {
    if let Ok(Value::Object(object)) = serde_json::from_str::<Value>(text)
        && let Some(error) = object.get("error")
    {
        match error {
            Value::Object(details) => {
                if let Some(message) = details.get("message") {
                    return python_str(message);
                }
                return python_str(error);
            }
            other => return python_str(other),
        }
    }
    text.to_owned()
}

fn exit_request_failed(error: impl std::fmt::Display) -> ! {
    eprintln!("request failed: {error}");
    std::process::exit(1);
}

fn exit_http_error(status: u16, text: &str) -> ! {
    eprintln!("HTTP {status}: {}", error_detail(text));
    std::process::exit(1);
}

async fn request(
    client: &Client,
    method: Method,
    url: Result<Url, String>,
    payload: Option<&Value>,
) -> Value {
    let url = match url {
        Ok(url) => url,
        Err(err) => exit_request_failed(err),
    };
    let mut builder = client.request(method, url);
    if let Some(payload) = payload {
        builder = builder.json(payload);
    }
    let response = match builder.send().await {
        Ok(response) => response,
        Err(err) => exit_request_failed(err),
    };
    let status = response.status();
    let body = match response.bytes().await {
        Ok(body) => body,
        Err(err) => exit_request_failed(err),
    };
    let text = String::from_utf8_lossy(&body);
    if status.as_u16() >= 400 {
        exit_http_error(status.as_u16(), &text);
    }
    match serde_json::from_str::<Value>(&text) {
        Ok(value) => value,
        Err(_) => Value::String(text.into_owned()),
    }
}

fn url_for(base: &str, path: &str, params: &[(&str, String)]) -> Result<Url, String> {
    let mut url = Url::parse(&format!("{base}{path}")).map_err(|err| err.to_string())?;
    if !params.is_empty() {
        let mut pairs = url.query_pairs_mut();
        for (key, value) in params {
            pairs.append_pair(key, value);
        }
    }
    Ok(url)
}

fn print_json(value: &Value) {
    match serde_json::to_string_pretty(value) {
        Ok(text) => println!("{text}"),
        Err(_) => println!("{value}"),
    }
}

async fn run(cli: Cli) -> Option<Value> {
    let config = Config::load();
    let base = admin_url(&config);
    let client = make_client(&config);
    match cli.command {
        Commands::AddFact {
            content,
            key,
            pinned,
            unpinned,
            source,
        } => {
            let mut payload = Map::new();
            payload.insert("content".to_owned(), Value::String(content));
            if let Some(key) = key {
                payload.insert("key".to_owned(), Value::String(key));
            }
            if pinned {
                payload.insert("pinned".to_owned(), Value::Bool(true));
            } else if unpinned {
                payload.insert("pinned".to_owned(), Value::Bool(false));
            }
            if let Some(source) = source {
                payload.insert("source".to_owned(), Value::String(source));
            }
            let value = Value::Object(payload);
            Some(
                request(
                    &client,
                    Method::POST,
                    url_for(&base, "/memory/facts", &[]),
                    Some(&value),
                )
                .await,
            )
        }
        Commands::ListFacts { limit } => Some(
            request(
                &client,
                Method::GET,
                url_for(&base, "/memory/facts", &[("limit", limit.to_string())]),
                None,
            )
            .await,
        ),
        Commands::DeleteFact { id } => Some(
            request(
                &client,
                Method::DELETE,
                url_for(&base, &format!("/memory/facts/{id}"), &[]),
                None,
            )
            .await,
        ),
        Commands::HistoryFact { id } => Some(
            request(
                &client,
                Method::GET,
                url_for(&base, &format!("/memory/facts/{id}/history"), &[]),
                None,
            )
            .await,
        ),
        Commands::ListExchanges { limit } => Some(
            request(
                &client,
                Method::GET,
                url_for(&base, "/memory/exchanges", &[("limit", limit.to_string())]),
                None,
            )
            .await,
        ),
        Commands::DeleteExchange { id } => Some(
            request(
                &client,
                Method::DELETE,
                url_for(&base, &format!("/memory/exchanges/{id}"), &[]),
                None,
            )
            .await,
        ),
        Commands::ListConversations { limit, offset } => Some(
            request(
                &client,
                Method::GET,
                url_for(
                    &base,
                    "/memory/conversations",
                    &[("limit", limit.to_string()), ("offset", offset.to_string())],
                ),
                None,
            )
            .await,
        ),
        Commands::DeleteConversation { id } => Some(
            request(
                &client,
                Method::DELETE,
                url_for(&base, &format!("/memory/conversations/{id}"), &[]),
                None,
            )
            .await,
        ),
        Commands::Consolidate => Some(
            request(
                &client,
                Method::POST,
                url_for(&base, "/memory/consolidate", &[]),
                None,
            )
            .await,
        ),
        Commands::Search { query, limit } => Some(
            request(
                &client,
                Method::GET,
                url_for(
                    &base,
                    "/memory/search",
                    &[("q", query), ("limit", limit.to_string())],
                ),
                None,
            )
            .await,
        ),
        Commands::Stats => Some(
            request(
                &client,
                Method::GET,
                url_for(&base, "/memory/stats", &[]),
                None,
            )
            .await,
        ),
        Commands::Export { file } => {
            let data = request(
                &client,
                Method::GET,
                url_for(&base, "/memory/export", &[]),
                None,
            )
            .await;
            let path = expand_tilde(&file);
            let mut encoded =
                serde_json::to_string_pretty(&data).unwrap_or_else(|_| "null".to_owned());
            encoded.push('\n');
            if let Err(err) = std::fs::write(&path, encoded) {
                eprintln!("could not write export file: {err}");
                std::process::exit(1);
            }
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            println!("wrote {}", path.display());
            None
        }
        Commands::Import { file } => {
            let path = expand_tilde(&file);
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(err) => {
                    eprintln!("could not read import file: {err}");
                    std::process::exit(1);
                }
            };
            let data: Value = match serde_json::from_str(&text) {
                Ok(value) => value,
                Err(err) => {
                    eprintln!("could not read import file: {err}");
                    std::process::exit(1);
                }
            };
            Some(
                request(
                    &client,
                    Method::POST,
                    url_for(&base, "/memory/import", &[]),
                    Some(&data),
                )
                .await,
            )
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Some(value) = run(cli).await {
        print_json(&value);
    }
    ExitCode::SUCCESS
}
