//! Blocking Google desktop authorization using the calling application's registration.
//! Run on a worker thread. Open the URL in the system browser, never a webview.
//! [Connect with Gemini](https://aistudio.google.com/docs/google-ai-ultra-coding-app-interest)
//! requires Google approval. An API project grant is not a subscription grant.

use crate::{browser_auth::AuthorizationAttempt, OAuthError, OAuthTokens};
use serde::Deserialize;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Select one grant. Store refresh tokens separately by client ID and grant.
#[derive(Clone, Copy)]
pub enum Grant {
    /// Gemini API using the caller's Cloud project and its quota.
    Project,
    /// Connect with Gemini for approved clients using per-user quota.
    Plan,
}

impl Grant {
    fn scope(self) -> &'static str {
        match self {
            Self::Project => "https://www.googleapis.com/auth/cloud-platform",
            Self::Plan => "https://www.googleapis.com/auth/generative-language.peruserquota",
        }
    }
}

/// Your own Google OAuth Desktop app registration, not a Gemini CLI client.
pub struct DesktopClient<'a> {
    /// Google Cloud client ID.
    pub client_id: &'a str,
    /// Client secret from the desktop registration, if issued.
    pub client_secret: Option<&'a str>,
    /// The only access scope to request and accept.
    pub grant: Grant,
}

impl DesktopClient<'_> {
    /// Start a fresh consent flow. The callback has three minutes to arrive.
    /// `open` must launch the system browser and return immediately.
    pub fn login(
        &self,
        open: impl FnOnce(&str) -> std::io::Result<()>,
    ) -> Result<OAuthTokens, OAuthError> {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).map_err(network)?;
        let redirect = format!("http://{}/", listener.local_addr().map_err(network)?);
        let attempt = AuthorizationAttempt::generate()
            .map_err(|_| OAuthError::Auth("Cannot start PKCE".into()))?;
        let mut url = attempt
            .authorization_url(
                "https://accounts.google.com/o/oauth2/v2/auth",
                self.client_id,
                &redirect,
                &[self.grant.scope()],
            )
            .map_err(|_| OAuthError::Auth("Invalid Google desktop registration".into()))?;
        url.query_pairs_mut()
            .append_pair("access_type", "offline")
            .append_pair("prompt", "consent");
        open(url.as_str()).map_err(network)?;
        let code = callback(listener, &attempt)?;
        let (verifier, _) = attempt.into_parts();
        self.exchange(
            &[
                ("grant_type", "authorization_code"),
                ("code", &code),
                ("code_verifier", &verifier),
                ("redirect_uri", &redirect),
            ],
            None,
        )
    }

    /// Refresh with the same registration and grant. Retains the old refresh
    /// token when Google does not return a replacement.
    pub fn refresh(&self, refresh_token: &str) -> Result<OAuthTokens, OAuthError> {
        self.exchange(
            &[
                ("grant_type", "refresh_token"),
                ("refresh_token", refresh_token),
            ],
            Some(refresh_token),
        )
    }

    fn exchange(
        &self,
        fields: &[(&str, &str)],
        previous: Option<&str>,
    ) -> Result<OAuthTokens, OAuthError> {
        let mut form = fields.to_vec();
        form.push(("client_id", self.client_id));
        if let Some(secret) = self.client_secret {
            form.push(("client_secret", secret));
        }
        let response = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(network)?
            .post("https://oauth2.googleapis.com/token")
            .form(&form)
            .send()
            .map_err(network)?;
        if !response.status().is_success() {
            return Err(OAuthError::Auth(format!(
                "Google token request failed ({})",
                response.status().as_u16()
            )));
        }
        let reply: Reply = response
            .json()
            .map_err(|_| OAuthError::Auth("Invalid Google token response".into()))?;
        reply.tokens(self.grant, previous)
    }
}

fn network(_: impl std::fmt::Display) -> OAuthError {
    OAuthError::Network("Google authorization transport failed".into())
}

fn callback(listener: TcpListener, attempt: &AuthorizationAttempt) -> Result<String, OAuthError> {
    listener.set_nonblocking(true).map_err(network)?;
    let deadline = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline {
        let mut stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(e) => return Err(network(e)),
        };
        stream.set_nonblocking(false).map_err(network)?;
        stream
            .set_write_timeout(Some(Duration::from_secs(1)))
            .map_err(network)?;
        let mut reader = BufReader::new((&stream).take(8192));
        let mut line = String::new();
        let end = deadline.min(Instant::now() + Duration::from_secs(2));
        while Instant::now() < end {
            stream
                .set_read_timeout(Some(Duration::from_millis(500)))
                .map_err(network)?;
            let Ok(bytes) = reader.fill_buf() else { break };
            if bytes.is_empty() {
                break;
            }
            let length = bytes
                .iter()
                .position(|&b| b == b'\n')
                .map_or(bytes.len(), |n| n + 1);
            line.push_str(&String::from_utf8_lossy(&bytes[..length]));
            reader.consume(length);
            if line.ends_with('\n') {
                break;
            }
        }
        let Some(query) = line
            .strip_prefix("GET /?")
            .and_then(|s| s.strip_suffix(" HTTP/1.1\r\n"))
        else {
            continue;
        };
        #[derive(Deserialize)]
        struct Callback {
            state: String,
            code: Option<String>,
            error: Option<String>,
        }
        let Ok(result) = serde_urlencoded::from_str::<Callback>(query) else {
            continue;
        };
        if !attempt.validate_state(Some(&result.state)) {
            continue;
        }
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\nConnection: close\r\n\r\nReturn to the application to check sign-in.");
        return result
            .code
            .filter(|s| !s.is_empty() && result.error.is_none())
            .ok_or_else(|| OAuthError::Auth("Google authorization was not granted".into()));
    }
    Err(OAuthError::Timeout)
}

#[derive(Deserialize)]
struct Reply {
    access_token: String,
    token_type: String,
    expires_in: u64,
    refresh_token: Option<String>,
    scope: String,
}

impl Reply {
    fn tokens(self, grant: Grant, previous: Option<&str>) -> Result<OAuthTokens, OAuthError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let invalid = || OAuthError::Auth("Missing or invalid Google grant".into());
        if !self
            .scope
            .split_ascii_whitespace()
            .any(|scope| scope == grant.scope())
            || !self.token_type.eq_ignore_ascii_case("Bearer")
            || self.access_token.trim().is_empty()
            || self.expires_in == 0
        {
            return Err(invalid());
        }
        Ok(OAuthTokens {
            access_token: self.access_token,
            expires_at: now.checked_add(self.expires_in).ok_or_else(invalid)?,
            refresh_token: self
                .refresh_token
                .filter(|s| !s.is_empty())
                .or_else(|| previous.map(str::to_owned)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;

    #[test]
    fn consent_uses_own_registration_and_ignores_unrelated_callbacks() {
        let client = DesktopClient {
            client_id: "fixture",
            client_secret: Some("private"),
            grant: Grant::Plan,
        };
        let result = client.login(|url| {
            let url = url::Url::parse(url).unwrap();
            let params: std::collections::HashMap<_, _> = url.query_pairs().collect();
            assert_eq!(params["client_id"], "fixture");
            assert_eq!(
                params["scope"],
                "https://www.googleapis.com/auth/generative-language.peruserquota"
            );
            assert_eq!(params["code_challenge_method"], "S256");
            assert_eq!(params["access_type"], "offline");
            assert!(!params.contains_key("client_secret") && !params.contains_key("code_verifier"));
            let addr = params["redirect_uri"]
                .strip_prefix("http://")
                .unwrap()
                .trim_end_matches('/');
            assert!(addr.starts_with("127.0.0.1:"));
            let state = &params["state"];
            for query in [
                "state=wrong&error=ignored".to_owned(),
                format!("state={state}&state=other&error=ignored"),
                format!("state={state}&error=access_denied"),
            ] {
                write!(TcpStream::connect(addr)?, "GET /?{query} HTTP/1.1\r\n\r\n")?;
            }
            Ok(())
        });
        assert!(
            matches!(result, Err(OAuthError::Auth(message)) if message == "Google authorization was not granted")
        );
    }

    #[test]
    fn grant_and_refresh_are_bound_to_the_requested_scope() {
        let reply = || Reply {
            access_token: "fixture".into(),
            token_type: "Bearer".into(),
            expires_in: 3600,
            refresh_token: None,
            scope: Grant::Project.scope().into(),
        };
        assert!(reply().tokens(Grant::Plan, None).is_err());
        assert_eq!(
            reply()
                .tokens(Grant::Project, Some("old"))
                .unwrap()
                .refresh_token
                .as_deref(),
            Some("old")
        );
        assert_eq!(
            Reply {
                refresh_token: Some("new".into()),
                ..reply()
            }
            .tokens(Grant::Project, Some("old"))
            .unwrap()
            .refresh_token
            .as_deref(),
            Some("new")
        );
    }
}
