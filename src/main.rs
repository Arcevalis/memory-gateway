//! sensen server binary.

use std::io::IsTerminal;
use std::process::ExitCode;

use sensen::app::{GatewayApp, create_app};
use sensen::config::Config;
use tokio::net::TcpListener;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

fn init_logging() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new("info,reqwest=warn,hyper=warn,hyper_util=warn,rustls=warn")
    });
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .with_ansi(std::io::stderr().is_terminal())
        .with_writer(std::io::stderr)
        .try_init();
}

fn set_owner_only_umask() {
    // Match the Python service: new DB/WAL/SHM files are owner-only even when
    // the gateway is started without the run_sensen.sh wrapper.
    #[cfg(unix)]
    unsafe {
        libc::umask(0o077);
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let config = Config::load();
    if !config.allow_no_auth && config.token.is_empty() {
        eprintln!(
            "SENSEN_TOKEN is not set. Fill it in \
             ~/.config/sensen/sensen.env or set SENSEN_TOKEN. \
             For local testing only, SENSEN_ALLOW_NO_AUTH=1 disables authentication."
        );
        return ExitCode::FAILURE;
    }
    set_owner_only_umask();
    init_logging();

    let bind = config.bind.clone();
    let port = config.port;
    let app = match create_app(config) {
        Ok(app) => app,
        Err(err) => {
            error!(error = %err, "failed to start SenSen");
            return ExitCode::FAILURE;
        }
    };
    let GatewayApp { router, state } = app;
    let port_u16 = match u16::try_from(port) {
        Ok(port) => port,
        Err(_) => {
            error!(port, "invalid SENSEN_PORT");
            return ExitCode::FAILURE;
        }
    };
    let listener = match TcpListener::bind((bind.as_str(), port_u16)).await {
        Ok(listener) => listener,
        Err(err) => {
            error!(error = %err, bind = %bind, port = port_u16, "failed to bind gateway listener");
            return ExitCode::FAILURE;
        }
    };
    info!(
        bind = %bind,
        port = port_u16,
        upstream = %state.config.upstream,
        "SenSen listening"
    );
    let result = axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await;
    if let Err(ref err) = result {
        error!(error = %err, "gateway server error");
    }
    state.shutdown().await;
    info!("SenSen stopped");
    if result.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
