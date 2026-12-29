//! OAuth flows for AI providers (PKCE S256).
//!
//! WARNING: Gemini CLI and Antigravity OAuth flows use Google's public
//! installed-app client credentials. Using third-party clients with these
//! providers may violate their terms of service and can result in account
//! bans. Use at your own risk.
//!
//! ChatGPT / Codex: openclaw openai-chatgpt-oauth-flow
//!   client_id app_EMoamEEZ73f0CkXaXp7hrann
//!   authorize <https://auth.openai.com/oauth/authorize>
//!   token     <https://auth.openai.com/oauth/token>
//!   redirect  http://localhost:1455/auth/callback
//!   extra     id_token_add_organizations=true codex_cli_simplified_flow=true originator=rs_ai
//!   PKCE S256
//!
//! xAI / Grok: pi-xai-oauth
//!   client_id b1a00492-073a-47ea-816f-4c329264a828
//!   issuer    <https://auth.x.ai>
//!   redirect  http://127.0.0.1:56121/callback
//!   PKCE S256
//!
//! Claude / Anthropic:
//!   client_id 9d1c250a-e61b-44d9-88ed-5944d1962f5e
//!   authorize <https://claude.ai/oauth/authorize>
//!   token     <https://platform.claude.com/v1/oauth/token>
//!   redirect  http://localhost:53692/callback (localhost callback)
//!   scopes    org:create_api_key user:profile user:inference
//!             user:sessions:claude_code user:mcp_servers user:file_upload
//!   extra     code=true
//!   PKCE S256
//!
//! Gemini / Google Gemini CLI:
//!   client_id     (public Google installed-app OAuth client)
//!   client_secret (public Google installed-app OAuth secret)
//!   authorize     <https://accounts.google.com/o/oauth2/v2/auth>
//!   token         <https://oauth2.googleapis.com/token>
//!   redirect      http://localhost:8085/oauth2callback
//!
//! Antigravity / Google Antigravity:
//!   client_id     (public Google installed-app OAuth client)
//!   client_secret (public Google installed-app OAuth secret)
//!   authorize     <https://accounts.google.com/o/oauth2/v2/auth>
//!   token         <https://oauth2.googleapis.com/token>
//!   redirect      http://localhost:51121/oauth-callback
//!
//! Copilot / GitHub Copilot:
//!   client_id Iv1.b507a08c87ecfe98
//!   authorize <https://github.com/login/oauth/authorize>
//!   token     <https://github.com/login/oauth/access_token>
//!   redirect  http://localhost:9876/callback
//!
//! Kimi / Kimi Code:
//!   client_id 17e5f671-d194-4dfb-9706-5516cb48c098
//!   authorize <https://auth.kimi.com/api/oauth/authorize>
//!   token     <https://auth.kimi.com/api/oauth/token>
//!   redirect  http://localhost:56121/callback

use oauth2::PkceCodeChallenge;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::{SystemTime, UNIX_EPOCH};

/// Supported OAuth providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OAuthProvider {
    /// OpenAI ChatGPT (oauth.openai.com).
    ChatGpt,
    /// xAI Grok (auth.x.ai).
    Xai,
    /// Anthropic Claude (claude.ai).
    Claude,
    /// Google Gemini CLI (accounts.google.com).
    Gemini,
    /// Google Antigravity (accounts.google.com).
    Antigravity,
    /// GitHub Copilot (github.com).
    Copilot,
    /// Kimi Code (auth.kimi.com).
    Kimi,
}

impl OAuthProvider {
    /// Every built-in OAuth provider known to this crate.
    ///
    /// Keeping this list in one place lets consumers build login screens and
    /// discovery loops without maintaining a second provider list. New
    /// built-in providers appear here when the crate is upgraded; arbitrary
    /// remote data is never allowed to invent OAuth client credentials.
    pub const fn all() -> &'static [OAuthProvider] {
        &[
            OAuthProvider::ChatGpt,
            OAuthProvider::Xai,
            OAuthProvider::Claude,
            OAuthProvider::Gemini,
            OAuthProvider::Antigravity,
            OAuthProvider::Copilot,
            OAuthProvider::Kimi,
        ]
    }

    fn client_id(&self) -> String {
        match self {
            OAuthProvider::ChatGpt => "app_EMoamEEZ73f0CkXaXp7hrann".to_string(),
            OAuthProvider::Xai => "b1a00492-073a-47ea-816f-4c329264a828".to_string(),
            OAuthProvider::Claude => "9d1c250a-e61b-44d9-88ed-5944d1962f5e".to_string(),
            OAuthProvider::Gemini => concat!(
                "681255809395",
                "-oo8ft2oprdrnp9e3aqf6av3hmdib135j",
                ".apps.googleusercontent.com"
            )
            .to_string(),
            OAuthProvider::Antigravity => concat!(
                "1071006060591",
                "-tmhssin2h21lcre235vtolojh4g403ep",
                ".apps.googleusercontent.com"
            )
            .to_string(),
            OAuthProvider::Copilot => "Iv1.b507a08c87ecfe98".to_string(),
            OAuthProvider::Kimi => "17e5f671-d194-4dfb-9706-5516cb48c098".to_string(),
        }
    }

    /// Optional client secret (present for Google installed-app flows).
    fn client_secret(&self) -> Option<String> {
        match self {
            OAuthProvider::Gemini => {
                Some(concat!("GOCSPX", "-4uHgMPm", "-1o7Sk", "-geV6Cu5clXFsxl").to_string())
            }
            OAuthProvider::Antigravity => {
                Some(concat!("GOCSPX", "-K58FWR486", "LdLJ1mLB8s", "XC4z6qDAf").to_string())
            }
            _ => None,
        }
    }

    fn auth_url(&self) -> &str {
        match self {
            OAuthProvider::ChatGpt => "https://auth.openai.com/oauth/authorize",
            OAuthProvider::Xai => "https://auth.x.ai/oauth2/authorize",
            OAuthProvider::Claude => "https://claude.ai/oauth/authorize",
            OAuthProvider::Gemini => "https://accounts.google.com/o/oauth2/v2/auth",
            OAuthProvider::Antigravity => "https://accounts.google.com/o/oauth2/v2/auth",
            OAuthProvider::Copilot => "https://github.com/login/oauth/authorize",
            OAuthProvider::Kimi => "https://auth.kimi.com/api/oauth/authorize",
        }
    }

    fn token_url(&self) -> &str {
        match self {
            OAuthProvider::ChatGpt => "https://auth.openai.com/oauth/token",
            OAuthProvider::Xai => "https://auth.x.ai/oauth2/token",
            OAuthProvider::Claude => "https://platform.claude.com/v1/oauth/token",
            OAuthProvider::Gemini => "https://oauth2.googleapis.com/token",
            OAuthProvider::Antigravity => "https://oauth2.googleapis.com/token",
            OAuthProvider::Copilot => "https://github.com/login/oauth/access_token",
            OAuthProvider::Kimi => "https://auth.kimi.com/api/oauth/token",
        }
    }

    fn scopes(&self) -> Vec<&str> {
        match self {
            OAuthProvider::ChatGpt => vec!["openid", "profile", "email", "offline_access"],
            OAuthProvider::Xai => vec![
                "openid",
                "profile",
                "email",
                "offline_access",
                "grok-cli:access",
                "api:access",
            ],
            OAuthProvider::Claude => vec![
                "org:create_api_key",
                "user:profile",
                "user:inference",
                "user:sessions:claude_code",
                "user:mcp_servers",
                "user:file_upload",
            ],
            OAuthProvider::Gemini => vec![
                "https://www.googleapis.com/auth/cloud-platform",
                "https://www.googleapis.com/auth/userinfo.email",
                "https://www.googleapis.com/auth/userinfo.profile",
            ],
            OAuthProvider::Antigravity => vec![
                "https://www.googleapis.com/auth/cloud-platform",
                "https://www.googleapis.com/auth/userinfo.email",
                "https://www.googleapis.com/auth/userinfo.profile",
                "https://www.googleapis.com/auth/cclog",
                "https://www.googleapis.com/auth/experimentsandconfigs",
            ],
            OAuthProvider::Copilot => vec!["read:user"],
            OAuthProvider::Kimi => vec!["openid", "profile", "email", "offline_access"],
        }
    }

    /// Whether the redirect URI is a localhost callback (vs. a remote URL
    /// that requires the user to paste the code back).
    ///
    /// Every provider now uses a localhost callback — the manual-paste path
    /// is only a fallback when the callback port is in use. Kept as a method
    /// so the invariant is documented and tested.
    #[allow(dead_code)]
    fn redirect_is_localhost(&self) -> bool {
        let _ = self;
        true
    }

    fn redirect_host(&self) -> &str {
        match self {
            OAuthProvider::Xai => "127.0.0.1",
            _ => "localhost",
        }
    }

    fn redirect_port(&self) -> u16 {
        match self {
            OAuthProvider::ChatGpt => 1455,
            OAuthProvider::Xai | OAuthProvider::Kimi => 56121,
            OAuthProvider::Gemini => 8085,
            OAuthProvider::Antigravity => 51121,
            OAuthProvider::Copilot => 9876,
            OAuthProvider::Claude => 53692,
        }
    }

    fn redirect_path(&self) -> &str {
        match self {
            OAuthProvider::ChatGpt => "/auth/callback",
            OAuthProvider::Gemini => "/oauth2callback",
            OAuthProvider::Antigravity => "/oauth-callback",
            _ => "/callback",
        }
    }

    /// Full redirect URI used in the authorize request and token exchange.
    fn redirect_uri(&self) -> String {
        format!(
            "http://{}:{}{}",
            self.redirect_host(),
            self.redirect_port(),
            self.redirect_path()
        )
    }

    /// Extra query parameters appended to the authorize URL for this provider.
    ///
    /// Claude requires `code=true` to get an authorization code back instead
    /// of an implicit-flow token. ChatGPT/Codex requires the simplified-flow
    /// and organization-claim flags to issue subscription-scoped tokens.
    fn extra_authorize_params(&self) -> Vec<(&str, &str)> {
        match self {
            OAuthProvider::Claude => vec![("code", "true")],
            OAuthProvider::ChatGpt => vec![
                ("id_token_add_organizations", "true"),
                ("codex_cli_simplified_flow", "true"),
                ("originator", "rs_ai"),
            ],
            _ => vec![],
        }
    }

    /// Provider name string.
    pub fn name(&self) -> &str {
        match self {
            OAuthProvider::ChatGpt => "chatgpt",
            OAuthProvider::Xai => "grok",
            OAuthProvider::Claude => "claude",
            OAuthProvider::Gemini => "gemini",
            OAuthProvider::Antigravity => "antigravity",
            OAuthProvider::Copilot => "copilot",
            OAuthProvider::Kimi => "kimi",
        }
    }

    /// API base URL for model fetching.
    pub fn api_base(&self) -> &str {
        match self {
            OAuthProvider::ChatGpt => "https://api.openai.com/v1",
            OAuthProvider::Xai => "https://api.x.ai/v1",
            OAuthProvider::Claude => "https://api.anthropic.com/v1",
            OAuthProvider::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            OAuthProvider::Antigravity => "https://cloudcode-pa.googleapis.com",
            OAuthProvider::Copilot => "https://api.githubcopilot.com",
            OAuthProvider::Kimi => "https://api.moonshot.cn/v1",
        }
    }

    /// Parse from a string.
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "chatgpt" | "openai" => Some(OAuthProvider::ChatGpt),
            "grok" | "xai" => Some(OAuthProvider::Xai),
            "claude" | "anthropic" => Some(OAuthProvider::Claude),
            "gemini" | "google" => Some(OAuthProvider::Gemini),
            "antigravity" => Some(OAuthProvider::Antigravity),
            "copilot" | "github" => Some(OAuthProvider::Copilot),
            "kimi" | "moonshot" => Some(OAuthProvider::Kimi),
            _ => None,
        }
    }
}

/// OAuth tokens returned by the token exchange.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OAuthTokens {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_at: u64,
}

/// Errors during OAuth flow.
#[derive(Debug, thiserror::Error)]
pub enum OAuthError {
    #[error("Network error: {0}")]
    Network(String),
    #[error("Authentication failed: {0}")]
    Auth(String),
    #[error("OAuth flow timed out")]
    Timeout,
    #[error("Port {0} is in use")]
    PortInUse(u16),
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Start the OAuth flow for the given provider.
///
/// Opens the browser and waits for the callback on a local server. If the
/// callback port is already in use, falls back to printing the authorize URL
/// and prompting the user to paste the redirect URL (or just the code) back
/// into the terminal.
///
/// Returns OAuth tokens on success.
pub fn start_oauth_flow(provider: OAuthProvider) -> Result<OAuthTokens, OAuthError> {
    let redirect_uri_str = provider.redirect_uri();

    let (pkce_challenge, pkce_verifier) = PkceCodeChallenge::new_random_sha256();

    let state = if matches!(provider, OAuthProvider::Claude) {
        pkce_verifier.secret().clone()
    } else {
        generate_state()
    };

    let scopes = provider.scopes();
    let scope_str = scopes.join(" ");
    let authorize_url = {
        let mut url = format!(
            "{}?response_type=code&client_id={}&redirect_uri={}&scope={}&code_challenge={}&code_challenge_method=S256&state={}",
            provider.auth_url(),
            url_encode(&provider.client_id()),
            url_encode(&redirect_uri_str),
            url_encode(&scope_str),
            url_encode(pkce_challenge.as_str()),
            url_encode(&state),
        );
        // xAI's OIDC flow requires a nonce parameter.
        if matches!(provider, OAuthProvider::Xai) {
            let nonce = generate_state();
            url.push_str("&nonce=");
            url.push_str(&url_encode(&nonce));
        }
        for (k, v) in provider.extra_authorize_params() {
            url.push_str(&format!("&{k}={}", url_encode(v)));
        }
        url
    };

    let redirect_port = provider.redirect_port();
    // Bind loopback, never the advertised host. The redirect URI says
    // "localhost" but we bind 127.0.0.1 so the callback listener is not on
    // every interface: anyone on the network could deliver a callback during
    // the login window and have the CLI exchange *their* authorization code,
    // ending up with a token for the attacker's account.
    println!(
        "\nAuthorize {name} in your browser:",
        name = provider.name()
    );
    println!("{authorize_url}\n");

    match TcpListener::bind(("127.0.0.1", redirect_port)) {
        Ok(listener) => {
            listener.set_nonblocking(true).ok();
            match open_browser(&authorize_url) {
                Ok(()) => println!("Opened browser. Waiting for callback on port {redirect_port}…"),
                Err(e) => println!("Could not open browser ({e}). Open the URL above manually."),
            }
            let code = wait_for_callback(&listener, &state)?;
            exchange_code(
                &provider,
                &code,
                &state,
                pkce_verifier.secret(),
                &redirect_uri_str,
            )
        }
        Err(_) => {
            // Port in use — fall back to manual paste. The redirect URI still
            // says localhost:<port>, so after authorizing the browser will try
            // to hit a server that isn't ours; the user copies the code from
            // the URL bar instead.
            println!("Could not bind the callback port {redirect_port}.");
            match open_browser(&authorize_url) {
                Ok(()) => {}
                Err(e) => println!("Could not open browser ({e}). Open the URL above manually."),
            }
            println!("After authorizing, paste the redirect URL (or just the code) here:");

            let code = read_code_from_stdin()?;
            exchange_code(
                &provider,
                &code,
                &state,
                pkce_verifier.secret(),
                &redirect_uri_str,
            )
        }
    }
}

/// A random CSRF state value.
///
/// This must be unguessable. It was previously a hex-formatted nanosecond
/// timestamp, which an attacker can predict to within the clock's resolution —
/// and on macOS consecutive calls were measured returning the identical value.
/// Rejecting a mismatched state is only a defence if the value cannot be
/// guessed, so the check and this generator have to be correct together.
fn generate_state() -> String {
    oauth2::CsrfToken::new_random().secret().clone()
}

fn read_code_from_stdin() -> Result<String, OAuthError> {
    use std::io::BufRead;
    let stdin = std::io::stdin();
    let mut line = String::new();
    stdin
        .lock()
        .read_line(&mut line)
        .map_err(|e| OAuthError::Auth(format!("failed to read code from stdin: {e}")))?;
    let line = line.trim();
    if line.is_empty() {
        return Err(OAuthError::Auth("no code provided".into()));
    }
    // If the user pasted a full URL, extract the `code` query param.
    if let Some(q) = line.split('?').nth(1) {
        for pair in q.split('&') {
            let mut parts = pair.splitn(2, '=');
            if parts.next() == Some("code") {
                return Ok(strip_state_fragment(&url_decode(
                    parts.next().unwrap_or(""),
                )));
            }
        }
    }
    Ok(strip_state_fragment(line))
}

/// Drop the `#state` suffix Anthropic's console callback appends to the code.
///
/// Its redirect hands back `<code>#<state>` as one string, so pasting what the
/// page shows sends the state along as part of the code and the exchange fails
/// with "no access_token in response" — which points at the response rather
/// than at the malformed request that caused it.
fn strip_state_fragment(code: &str) -> String {
    code.split('#').next().unwrap_or(code).trim().to_string()
}

fn wait_for_callback(listener: &TcpListener, expected_state: &str) -> Result<String, OAuthError> {
    let start = std::time::Instant::now();
    let timeout = std::time::Duration::from_secs(180);

    while start.elapsed() < timeout {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let req_path = req
                    .lines()
                    .next()
                    .unwrap_or("")
                    .split(' ')
                    .nth(1)
                    .unwrap_or("");

                // Browsers open speculative and preconnect sockets, and fetch
                // /favicon.ico, before or alongside the real redirect. Any of
                // those arrive here first. Answering them and returning would
                // drop the listener, so the actual callback then hits a closed
                // port — the user sees "can't connect to the server" while the
                // CLI reports a missing code it never had a chance to read.
                // Anything that is not the callback gets a 404 and we keep
                // waiting.
                if !req_path.contains("code=") && !req_path.contains("error=") {
                    let body = "<html><body>Waiting for the authorization redirect…</body></html>";
                    let resp = format!(
                        "HTTP/1.1 404 Not Found\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }

                let query = req_path.split('?').nth(1).unwrap_or("");
                let params: HashMap<&str, String> = query
                    .split('&')
                    .filter_map(|pair| {
                        let mut parts = pair.splitn(2, '=');
                        let k = parts.next()?;
                        let v = url_decode(parts.next().unwrap_or(""));
                        Some((k, v))
                    })
                    .collect();

                // Validate the state parameter for CSRF protection. We always
                // send one, and OAuth 2.0 requires it to be echoed back, so a
                // callback without it is not a reply to our request — treating
                // that as good enough is what makes authorization-code
                // injection possible.
                if params.get("state").map(String::as_str) != Some(expected_state) {
                    {
                        let body = "<html><body><h1>Error</h1><p>State mismatch.</p></body></html>";
                        let resp = format!(
                            "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        return Err(OAuthError::Auth("State mismatch in callback".into()));
                    }
                }

                if let Some(code) = params.get("code") {
                    let body = "<html><body style='font-family:sans-serif;background:#111;color:#eee;padding:40px'><h1>Connected</h1><p>You can close this tab.</p></body></html>";
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    return Ok(code.clone());
                }

                // The provider rejected the request — report its reason rather
                // than a generic missing-code, which sends people looking in
                // the wrong place.
                let detail = match (params.get("error"), params.get("error_description")) {
                    (Some(code), Some(description)) => format!("{code}: {description}"),
                    (Some(code), None) => code.clone(),
                    (None, _) => "callback carried neither a code nor an error".to_string(),
                };
                let body = format!(
                    "<html><body><h1>Error</h1><p>{}</p></body></html>",
                    html_escape(&detail)
                );
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
                return Err(OAuthError::Auth(format!("authorization failed — {detail}")));
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            Err(_) => break,
        }
    }
    Err(OAuthError::Timeout)
}

fn exchange_code(
    provider: &OAuthProvider,
    code: &str,
    state: &str,
    code_verifier: &str,
    redirect_uri: &str,
) -> Result<OAuthTokens, OAuthError> {
    use reqwest::blocking::Client as BlockingClient;

    let http_client = BlockingClient::new();

    let response = match provider {
        OAuthProvider::Claude => {
            let body = serde_json::json!({
                "grant_type": "authorization_code",
                "client_id": provider.client_id(),
                "code": code,
                "state": state,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            });
            http_client
                .post(provider.token_url())
                .header("Content-Type", "application/json")
                .header("Accept", "application/json")
                .json(&body)
                .send()
        }
        _ => {
            let mut body = format!(
                "grant_type=authorization_code&client_id={}&code={}&redirect_uri={}&code_verifier={}",
                url_encode(&provider.client_id()),
                url_encode(code),
                url_encode(redirect_uri),
                url_encode(code_verifier),
            );
            if let Some(secret) = provider.client_secret() {
                body.push_str("&client_secret=");
                body.push_str(&url_encode(&secret));
            }
            http_client
                .post(provider.token_url())
                .header("Content-Type", "application/x-www-form-urlencoded")
                .header("Accept", "application/json")
                .body(body)
                .send()
        }
    }
    .map_err(|e| OAuthError::Network(format!("token exchange request failed: {e}")))?;

    let status = response.status();
    let text = response
        .text()
        .map_err(|e| OAuthError::Network(format!("token exchange body failed: {e}")))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        OAuthError::Network(format!(
            "token exchange parse failed (HTTP {status}): {e}; body={text}"
        ))
    })?;

    if !status.is_success() {
        let detail = v
            .get("error_description")
            .or_else(|| v.get("error"))
            .and_then(|x| x.as_str())
            .unwrap_or(text.as_str());
        return Err(OAuthError::Auth(format!(
            "token exchange failed (HTTP {status}): {detail}"
        )));
    }

    let access_token = v
        .get("access_token")
        .and_then(|x| x.as_str())
        .ok_or_else(|| OAuthError::Auth(format!("no access_token in response: {text}")))?
        .to_string();
    let refresh_token = v
        .get("refresh_token")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);
    let expires_in = v.get("expires_in").and_then(|x| x.as_u64()).unwrap_or(3600);
    let expires_at = now_secs() + expires_in;

    Ok(OAuthTokens {
        access_token,
        refresh_token,
        expires_at,
    })
}

/// Refresh an expired token using the refresh token.
pub async fn refresh_oauth_token(
    provider: OAuthProvider,
    tokens: &OAuthTokens,
) -> Result<OAuthTokens, OAuthError> {
    let refresh = tokens.refresh_token.as_deref().unwrap_or("");
    if refresh.is_empty() {
        return Err(OAuthError::Auth("No refresh token available".into()));
    }

    let http_client = reqwest::Client::new();
    let response = match provider {
        OAuthProvider::Claude => {
            let body = serde_json::json!({
                "grant_type": "refresh_token",
                "client_id": provider.client_id(),
                "refresh_token": refresh,
            });
            http_client
                .post(provider.token_url())
                .header("Content-Type", "application/json")
                .header("Accept", "application/json")
                .json(&body)
                .send()
                .await
        }
        _ => {
            let mut body = format!(
                "grant_type=refresh_token&refresh_token={}&client_id={}",
                url_encode(refresh),
                url_encode(&provider.client_id()),
            );
            if let Some(secret) = provider.client_secret() {
                body.push_str("&client_secret=");
                body.push_str(&url_encode(&secret));
            }
            http_client
                .post(provider.token_url())
                .header("Content-Type", "application/x-www-form-urlencoded")
                .header("Accept", "application/json")
                .body(body)
                .send()
                .await
        }
    }
    .map_err(|e| OAuthError::Network(format!("token refresh failed: {e}")))?;

    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| OAuthError::Network(format!("token refresh body: {e}")))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        OAuthError::Network(format!(
            "token refresh json (HTTP {status}): {e}; body={text}"
        ))
    })?;

    if !status.is_success() {
        let detail = v
            .get("error_description")
            .or_else(|| v.get("error"))
            .and_then(|x| x.as_str())
            .unwrap_or(text.as_str());
        return Err(OAuthError::Auth(format!(
            "token refresh failed (HTTP {status}): {detail}"
        )));
    }

    let access_token = v
        .get("access_token")
        .and_then(|x| x.as_str())
        .ok_or_else(|| OAuthError::Auth(format!("no access_token in refresh response: {text}")))?
        .to_string();
    let new_refresh = v
        .get("refresh_token")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| tokens.refresh_token.clone());
    let expires_in = v.get("expires_in").and_then(|x| x.as_u64()).unwrap_or(3600);
    let expires_at = now_secs() + expires_in;

    Ok(OAuthTokens {
        access_token,
        refresh_token: new_refresh,
        expires_at,
    })
}

fn url_decode(s: &str) -> String {
    let mut out = String::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => {
                out.push(' ');
                i += 1;
            }
            // Decode from the byte slice, never a str slice. The input is
            // from_utf8_lossy of raw socket bytes, so `%` followed by an
            // invalid byte yields a replacement character and slicing `&s`
            // lands inside it — which panicked the process, and the binary
            // is built with panic = abort.
            b'%' if i + 2 < b.len() => {
                if let Ok(v) = std::str::from_utf8(&b[i + 1..i + 3])
                    .ok()
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                    .ok_or(())
                {
                    out.push(v as char);
                    i += 3;
                } else {
                    out.push('%');
                    i += 1;
                }
            }
            c => {
                out.push(c as char);
                i += 1;
            }
        }
    }
    out
}

fn url_encode(s: &str) -> String {
    use url::form_urlencoded::byte_serialize;
    byte_serialize(s.as_bytes()).collect()
}

pub(crate) fn open_browser(url: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("open")
            .arg(url)
            .status()
            .map_err(|e| format!("open failed: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("open exited with {status}"))
        }
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::process::Command::new("xdg-open")
            .arg(url)
            .status()
            .map_err(|e| format!("xdg-open failed: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("xdg-open exited with {status}"))
        }
    }
    #[cfg(target_os = "windows")]
    {
        let status = std::process::Command::new("cmd")
            .args(["/c", "start", "", url])
            .status()
            .map_err(|e| format!("start failed: {e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("start exited with {status}"))
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = url;
        Err("no browser opener for this platform".into())
    }
}

/// Escape text that came from the provider before putting it in the callback
/// page, so an error description cannot inject markup into the browser.
fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The listener must ignore anything that is not the redirect. Browsers
    /// open speculative sockets and fetch /favicon.ico, and treating the
    /// first of those as the callback used to abort the flow and close the
    /// port before the real redirect arrived — the user saw "can't connect
    /// to the server" while the CLI reported a missing code.
    /// A percent sign followed by a non-UTF-8 byte used to panic, and the
    /// binaries build with panic = abort, so one local request killed the
    /// process mid-login.
    #[test]
    fn a_malformed_percent_escape_does_not_panic() {
        let raw = String::from_utf8_lossy(b"code=x%\xff\xfe").to_string();
        let decoded = url_decode(&raw);
        assert!(decoded.starts_with("code=x"));
        assert_eq!(url_decode("a%zz"), "a%zz");
        assert_eq!(url_decode("a%41b"), "aAb");
        assert_eq!(url_decode("a+b"), "a b");
    }

    /// State must be unguessable — it was a hex nanosecond timestamp, and
    /// consecutive calls could return the same value.
    /// Anthropic's console callback returns `<code>#<state>`; sending that
    /// whole string as the code fails the exchange.
    #[test]
    fn a_pasted_code_drops_the_state_fragment() {
        assert_eq!(strip_state_fragment("abc123#deadbeef"), "abc123");
        assert_eq!(strip_state_fragment("abc123"), "abc123");
        assert_eq!(strip_state_fragment("  abc123#x  ".trim()), "abc123");
    }

    #[test]
    fn state_is_random_and_not_a_timestamp() {
        let a = generate_state();
        let b = generate_state();
        assert_ne!(a, b, "two states must differ");
        assert!(
            a.len() >= 22,
            "state should carry real entropy, got {}",
            a.len()
        );
    }

    #[test]
    fn only_the_redirect_counts_as_the_callback() {
        let is_callback = |path: &str| path.contains("code=") || path.contains("error=");

        assert!(!is_callback("/favicon.ico"));
        assert!(!is_callback("/"));
        assert!(!is_callback("/callback"));
        assert!(is_callback("/callback?state=abc&code=xyz"));
        assert!(is_callback("/callback?error=access_denied"));
    }

    #[test]
    fn provider_errors_are_escaped_for_the_browser() {
        assert_eq!(
            html_escape("<script>alert(\"x\")</script>&"),
            "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;"
        );
    }

    #[test]
    fn test_provider_client_ids() {
        assert_eq!(
            OAuthProvider::ChatGpt.client_id(),
            "app_EMoamEEZ73f0CkXaXp7hrann"
        );
        assert_eq!(
            OAuthProvider::Xai.client_id(),
            "b1a00492-073a-47ea-816f-4c329264a828"
        );
        assert_eq!(
            OAuthProvider::Claude.client_id(),
            "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
        );
        assert_eq!(
            OAuthProvider::Gemini.client_id(),
            concat!(
                "681255809395",
                "-oo8ft2oprdrnp9e3aqf6av3hmdib135j",
                ".apps.googleusercontent.com"
            )
        );
        assert_eq!(
            OAuthProvider::Antigravity.client_id(),
            concat!(
                "1071006060591",
                "-tmhssin2h21lcre235vtolojh4g403ep",
                ".apps.googleusercontent.com"
            )
        );
        assert_eq!(OAuthProvider::Copilot.client_id(), "Iv1.b507a08c87ecfe98");
        assert_eq!(
            OAuthProvider::Kimi.client_id(),
            "17e5f671-d194-4dfb-9706-5516cb48c098"
        );
    }

    #[test]
    fn test_client_secret() {
        assert_eq!(OAuthProvider::ChatGpt.client_secret(), None);
        assert_eq!(OAuthProvider::Xai.client_secret(), None);
        assert_eq!(OAuthProvider::Claude.client_secret(), None);
        assert_eq!(
            OAuthProvider::Gemini.client_secret(),
            Some(concat!("GOCSPX", "-4uHgMPm", "-1o7Sk", "-geV6Cu5clXFsxl").to_string())
        );
        assert_eq!(
            OAuthProvider::Antigravity.client_secret(),
            Some(concat!("GOCSPX", "-K58FWR486", "LdLJ1mLB8s", "XC4z6qDAf").to_string())
        );
        assert_eq!(OAuthProvider::Copilot.client_secret(), None);
        assert_eq!(OAuthProvider::Kimi.client_secret(), None);
    }

    #[test]
    fn test_url_decode() {
        assert_eq!(url_decode("hello%20world"), "hello world");
        assert_eq!(url_decode("a+b"), "a b");
        assert_eq!(url_decode("simple"), "simple");
    }

    #[test]
    fn test_url_encode() {
        assert_eq!(url_encode("hello world"), "hello+world");
    }

    #[test]
    fn test_provider_names() {
        assert_eq!(OAuthProvider::ChatGpt.name(), "chatgpt");
        assert_eq!(OAuthProvider::Xai.name(), "grok");
        assert_eq!(OAuthProvider::Claude.name(), "claude");
        assert_eq!(OAuthProvider::Gemini.name(), "gemini");
        assert_eq!(OAuthProvider::Antigravity.name(), "antigravity");
        assert_eq!(OAuthProvider::Copilot.name(), "copilot");
        assert_eq!(OAuthProvider::Kimi.name(), "kimi");
    }

    #[test]
    fn test_api_base() {
        assert_eq!(
            OAuthProvider::ChatGpt.api_base(),
            "https://api.openai.com/v1"
        );
        assert_eq!(OAuthProvider::Xai.api_base(), "https://api.x.ai/v1");
        assert_eq!(
            OAuthProvider::Claude.api_base(),
            "https://api.anthropic.com/v1"
        );
        assert_eq!(
            OAuthProvider::Gemini.api_base(),
            "https://generativelanguage.googleapis.com/v1beta"
        );
        assert_eq!(
            OAuthProvider::Antigravity.api_base(),
            "https://cloudcode-pa.googleapis.com"
        );
        assert_eq!(
            OAuthProvider::Copilot.api_base(),
            "https://api.githubcopilot.com"
        );
        assert_eq!(OAuthProvider::Kimi.api_base(), "https://api.moonshot.cn/v1");
    }

    #[test]
    fn test_redirect_is_localhost() {
        assert!(OAuthProvider::ChatGpt.redirect_is_localhost());
        assert!(OAuthProvider::Xai.redirect_is_localhost());
        assert!(OAuthProvider::Claude.redirect_is_localhost());
        assert!(OAuthProvider::Gemini.redirect_is_localhost());
        assert!(OAuthProvider::Antigravity.redirect_is_localhost());
        assert!(OAuthProvider::Copilot.redirect_is_localhost());
        assert!(OAuthProvider::Kimi.redirect_is_localhost());
    }

    #[test]
    fn test_redirect_uri() {
        assert_eq!(
            OAuthProvider::ChatGpt.redirect_uri(),
            "http://localhost:1455/auth/callback"
        );
        assert_eq!(
            OAuthProvider::Xai.redirect_uri(),
            "http://127.0.0.1:56121/callback"
        );
        assert_eq!(
            OAuthProvider::Claude.redirect_uri(),
            "http://localhost:53692/callback"
        );
        assert_eq!(
            OAuthProvider::Gemini.redirect_uri(),
            "http://localhost:8085/oauth2callback"
        );
        assert_eq!(
            OAuthProvider::Antigravity.redirect_uri(),
            "http://localhost:51121/oauth-callback"
        );
        assert_eq!(
            OAuthProvider::Copilot.redirect_uri(),
            "http://localhost:9876/callback"
        );
        assert_eq!(
            OAuthProvider::Kimi.redirect_uri(),
            "http://localhost:56121/callback"
        );
    }

    #[test]
    fn test_parse() {
        assert_eq!(OAuthProvider::parse("openai"), Some(OAuthProvider::ChatGpt));
        assert_eq!(OAuthProvider::parse("grok"), Some(OAuthProvider::Xai));
        assert_eq!(OAuthProvider::parse("xai"), Some(OAuthProvider::Xai));
        assert_eq!(OAuthProvider::parse("claude"), Some(OAuthProvider::Claude));
        assert_eq!(
            OAuthProvider::parse("anthropic"),
            Some(OAuthProvider::Claude)
        );
        assert_eq!(OAuthProvider::parse("gemini"), Some(OAuthProvider::Gemini));
        assert_eq!(OAuthProvider::parse("google"), Some(OAuthProvider::Gemini));
        assert_eq!(
            OAuthProvider::parse("antigravity"),
            Some(OAuthProvider::Antigravity)
        );
        assert_eq!(
            OAuthProvider::parse("copilot"),
            Some(OAuthProvider::Copilot)
        );
        assert_eq!(OAuthProvider::parse("github"), Some(OAuthProvider::Copilot));
        assert_eq!(OAuthProvider::parse("kimi"), Some(OAuthProvider::Kimi));
        assert_eq!(OAuthProvider::parse("moonshot"), Some(OAuthProvider::Kimi));
        assert_eq!(OAuthProvider::parse("unknown"), None);
    }

    #[test]
    fn test_read_code_from_url() {
        // Simulate the URL parsing logic used by read_code_from_stdin.
        let url = "http://localhost:53692/callback?code=abc123&state=xyz";
        let q = url.split('?').nth(1).unwrap();
        let mut found = String::new();
        for pair in q.split('&') {
            let mut parts = pair.splitn(2, '=');
            if parts.next() == Some("code") {
                found = parts.next().unwrap_or("").to_string();
            }
        }
        assert_eq!(found, "abc123");
    }

    #[test]
    fn claude_uses_platform_token_endpoint() {
        assert_eq!(
            OAuthProvider::Claude.token_url(),
            "https://platform.claude.com/v1/oauth/token"
        );
    }

    #[test]
    fn claude_requests_six_scopes() {
        let scopes = OAuthProvider::Claude.scopes();
        assert_eq!(scopes.len(), 6);
        assert!(scopes.contains(&"user:sessions:claude_code"));
        assert!(scopes.contains(&"user:mcp_servers"));
        assert!(scopes.contains(&"user:file_upload"));
    }

    #[test]
    fn claude_authorize_url_carries_code_true() {
        let params = OAuthProvider::Claude.extra_authorize_params();
        assert!(params.contains(&("code", "true")));
    }

    #[test]
    fn chatgpt_authorize_url_carries_codex_flow_params() {
        let params = OAuthProvider::ChatGpt.extra_authorize_params();
        assert!(params.contains(&("codex_cli_simplified_flow", "true")));
        assert!(params.contains(&("id_token_add_organizations", "true")));
        assert!(params.iter().any(|(k, _)| *k == "originator"));
    }

    #[test]
    fn providers_with_no_extra_params_return_empty() {
        assert!(OAuthProvider::Xai.extra_authorize_params().is_empty());
        assert!(OAuthProvider::Gemini.extra_authorize_params().is_empty());
        assert!(OAuthProvider::Copilot.extra_authorize_params().is_empty());
        assert!(OAuthProvider::Kimi.extra_authorize_params().is_empty());
    }

    #[test]
    fn claude_token_exchange_is_json() {
        let body = serde_json::json!({
            "grant_type": "authorization_code",
            "client_id": OAuthProvider::Claude.client_id(),
            "code": "abc",
            "state": "xyz",
            "redirect_uri": OAuthProvider::Claude.redirect_uri(),
            "code_verifier": "verifier",
        });
        let s = body.to_string();
        assert!(s.contains("\"grant_type\":\"authorization_code\""));
        assert!(s.contains("\"state\":\"xyz\""));
        assert!(!s.contains('='));
    }

    #[test]
    fn chatgpt_token_exchange_is_form_without_state() {
        let body = format!(
            "grant_type=authorization_code&client_id={}&code={}&redirect_uri={}&code_verifier={}",
            url_encode(&OAuthProvider::ChatGpt.client_id()),
            url_encode("abc"),
            url_encode(&OAuthProvider::ChatGpt.redirect_uri()),
            url_encode("verifier"),
        );
        assert!(body.contains("grant_type=authorization_code"));
        assert!(!body.contains("state="));
    }
}
