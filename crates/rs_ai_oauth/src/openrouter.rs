//! [OpenRouter PKCE](https://openrouter.ai/docs/guides/overview/auth/oauth) for local apps.
//! The result spends the authorizing user's credits. It is not a subscription grant.

use crate::{browser_auth::AuthorizationAttempt, OAuthError};
use reqwest::blocking::Client;
use serde::Deserialize;
use std::num::NonZeroU16;
use std::time::{Duration, Instant};
use url::Url;

const EXCHANGE: &str = "https://openrouter.ai/api/v1/auth/keys";
const LIFETIME: Duration = Duration::from_secs(600);

/// Open the system browser and wait for an OpenRouter API key on loopback.
/// This blocks and must run outside an async runtime.
pub fn login() -> Result<ApiKey, OAuthError> {
    use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
    use std::net::TcpListener;

    let network = |e: std::io::Error| OAuthError::Network(e.to_string());
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).map_err(network)?;
    listener.set_nonblocking(true).map_err(network)?;
    let port = listener.local_addr().map_err(network)?.port();
    let login = Login::new(NonZeroU16::new(port).expect("bound TCP port"))?;
    crate::flow::open_browser(login.authorization_url().as_str())
        .map_err(|_| OAuthError::Auth("Could not open the system browser".into()))?;
    while login.started.elapsed() < LIFETIME {
        let (mut stream, _) = match listener.accept() {
            Ok(connection) => connection,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(e) => return Err(network(e)),
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .map_err(network)?;
        let mut line = String::new();
        if BufReader::new((&stream).take(8192))
            .read_line(&mut line)
            .is_err()
        {
            continue;
        }
        let Some((path, _)) = line
            .strip_prefix("GET ")
            .and_then(|s| s.split_once(" HTTP/"))
            .filter(|(path, _)| path.starts_with("/callback?"))
        else {
            let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
            continue;
        };
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nCache-Control: no-store\r\nConnection: close\r\n\r\nReturn to your terminal to check the login result.");
        drop(stream);
        return login.finish(&format!("http://localhost:{port}{path}"));
    }
    Err(OAuthError::Timeout)
}

/// One local session. Drop it to cancel before exchange. Never share between users.
pub struct Login {
    attempt: AuthorizationAttempt,
    callback: String,
    started: Instant,
}

/// Store only in the initiating user's secure credential store.
pub struct ApiKey(String);

impl ApiKey {
    pub fn expose_secret(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey([redacted])")
    }
}

impl Login {
    /// Supply the port of your already-bound localhost listener.
    pub fn new(port: NonZeroU16) -> Result<Self, OAuthError> {
        Ok(Self {
            attempt: AuthorizationAttempt::generate()
                .map_err(|_| OAuthError::Auth("Cannot generate PKCE attempt".into()))?,
            callback: format!("http://localhost:{port}/callback"),
            started: Instant::now(),
        })
    }

    /// Open in the system browser. Do not log this URL or the callback.
    pub fn authorization_url(&self) -> Url {
        let mut url = Url::parse("https://openrouter.ai/auth").unwrap();
        url.query_pairs_mut()
            .append_pair("callback_url", &self.callback)
            .append_pair("state", self.attempt.state())
            .append_pair("code_challenge", &self.attempt.code_challenge())
            .append_pair("code_challenge_method", "S256");
        url
    }

    /// Pass the full callback URL. This blocks and consumes the login even on failure.
    pub fn finish(self, callback: &str) -> Result<ApiKey, OAuthError> {
        self.exchange(callback, EXCHANGE)
    }

    fn exchange(self, callback: &str, endpoint: &str) -> Result<ApiKey, OAuthError> {
        #[derive(Deserialize)]
        struct Callback {
            state: Option<String>,
            code: Option<String>,
            error: Option<String>,
        }
        #[derive(Deserialize)]
        struct Reply {
            key: String,
            error: Option<serde_json::Value>,
        }
        let invalid = || OAuthError::Auth("Invalid OpenRouter callback".into());
        let remaining = LIFETIME.saturating_sub(self.started.elapsed());
        if remaining.is_zero() {
            return Err(OAuthError::Timeout);
        }
        let (target, query) = callback.split_once('?').ok_or_else(invalid)?;
        if target != self.callback || callback.contains('#') {
            return Err(invalid());
        }
        let reply: Callback = serde_urlencoded::from_str(query).map_err(|_| invalid())?;
        // OpenRouter omits state on denial. A denial can never authorize an exchange.
        if reply.error.is_some() {
            return Err(
                if reply.code.is_none() && reply.error.as_deref() == Some("access_denied") {
                    OAuthError::Auth("OpenRouter authorization cancelled".into())
                } else {
                    invalid()
                },
            );
        }
        let verifier = self
            .attempt
            .into_verifier(reply.state.as_deref())
            .map_err(|_| OAuthError::Auth("OpenRouter state mismatch".into()))?;
        let code = reply
            .code
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(invalid)?;
        let network = |_| OAuthError::Network("OpenRouter key exchange failed".into());
        let response = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(remaining.min(Duration::from_secs(30)))
            .build()
            .map_err(network)?
            .post(endpoint)
            .json(&serde_json::json!({
                "code": code,
                "code_verifier": verifier,
                "code_challenge_method": "S256"
            }))
            .send()
            .map_err(network)?;
        if !response.status().is_success() {
            return Err(OAuthError::Auth(format!(
                "OpenRouter rejected exchange (HTTP {})",
                response.status().as_u16()
            )));
        }
        let bad_key = || OAuthError::Auth("Invalid OpenRouter key response".into());
        let reply: Reply = response.json().map_err(|_| bad_key())?;
        if reply.error.is_some()
            || reply.key.is_empty()
            || !reply.key.bytes().all(|b| b.is_ascii_graphic())
        {
            return Err(bad_key());
        }
        Ok(ApiKey(reply.key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
    use sha2::{Digest, Sha256};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    fn login() -> Login {
        Login::new(51423.try_into().unwrap()).unwrap()
    }

    fn callback(login: &Login) -> String {
        format!(
            "{}?code=a%2Bb&state={}",
            login.callback,
            login.attempt.state()
        )
    }

    #[test]
    fn rejects_cross_session_missing_and_ambiguous_callbacks_before_io() {
        let first = login();
        let second = login();
        assert_ne!(
            first.attempt.code_challenge(),
            second.attempt.code_challenge()
        );
        let wrong = callback(&first);
        assert!(
            matches!(second.exchange(&wrong, ""), Err(OAuthError::Auth(e)) if e.contains("state mismatch"))
        );
        for suffix in ["&state=x", "&%63ode=y", "&error=access_denied", "#fragment"] {
            let attempt = login();
            let url = callback(&attempt) + suffix;
            assert!(matches!(
                attempt.exchange(&url, ""),
                Err(OAuthError::Auth(_))
            ));
        }
        let missing = format!("{}?code=secret", first.callback);
        assert!(
            matches!(first.exchange(&missing, ""), Err(OAuthError::Auth(e)) if e.contains("state mismatch"))
        );
        for (from, to) in [(":51423/", ":51424/"), ("/callback", "/other")] {
            let attempt = login();
            let url = callback(&attempt).replace(from, to);
            assert!(matches!(
                attempt.exchange(&url, ""),
                Err(OAuthError::Auth(_))
            ));
        }
    }

    #[test]
    fn cancellation_and_local_expiry_do_not_exchange() {
        let attempt = login();
        let denied = format!(
            "{}?error=access_denied&error_description=secret",
            attempt.callback
        );
        let err = attempt.exchange(&denied, "").unwrap_err();
        assert!(err.to_string().contains("cancelled"));
        assert!(!format!("{err:?}").contains("secret"));
        let mut expired = login();
        let url = callback(&expired);
        expired.started -= LIFETIME;
        assert!(matches!(
            expired.exchange(&url, ""),
            Err(OAuthError::Timeout)
        ));
    }

    fn fixture(login: Login, status: u16, body: &'static str) -> Result<ApiKey, OAuthError> {
        let url = login.authorization_url();
        assert_eq!(
            url.as_str().split_once('?').unwrap().0,
            "https://openrouter.ai/auth"
        );
        let params: std::collections::HashMap<_, _> = url.query_pairs().into_owned().collect();
        assert_eq!(params.len(), 4);
        assert_eq!(params["callback_url"], "http://localhost:51423/callback");
        assert_eq!(params["code_challenge_method"], "S256");
        let redirect = format!(
            "{}?state={}&code=a%2Bb",
            params["callback_url"], params["state"]
        );
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/api/v1/auth/keys", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut input = BufReader::new(&socket);
            let mut lines = input.by_ref().lines().map(Result::unwrap);
            assert_eq!(lines.next().unwrap(), "POST /api/v1/auth/keys HTTP/1.1");
            let headers = lines
                .take_while(|line| !line.is_empty())
                .map(|line| line.to_ascii_lowercase())
                .collect::<Vec<_>>();
            assert!(headers
                .iter()
                .any(|h| h == "content-type: application/json"));
            assert!(!headers.iter().any(|h| h.starts_with("authorization:")));
            let len = headers
                .iter()
                .find_map(|h| h.strip_prefix("content-length: "))
                .unwrap();
            let mut bytes = vec![0; len.parse().unwrap()];
            input.read_exact(&mut bytes).unwrap();
            let request: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(request.as_object().unwrap().len(), 3);
            assert_eq!(request["code"], "a+b");
            assert_eq!(request["code_challenge_method"], "S256");
            let verifier = request["code_verifier"].as_str().unwrap();
            assert!(!url.as_str().contains(verifier));
            assert_eq!(
                URL_SAFE_NO_PAD.encode(Sha256::digest(verifier)),
                params["code_challenge"]
            );
            let location = if status == 307 {
                "Location: /other\r\n"
            } else {
                ""
            };
            write!(socket, "HTTP/1.1 {status} Fixture\r\n{location}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        });
        let result = login.exchange(&redirect, &endpoint);
        server.join().unwrap();
        result
    }

    #[test]
    fn each_session_returns_only_its_own_redacted_key() {
        let first = login();
        let second = login();
        let b = fixture(second, 200, r#"{"key":"fixture-b"}"#).unwrap();
        let a = fixture(first, 200, r#"{"key":"fixture-a"}"#).unwrap();
        assert_eq!(a.expose_secret(), "fixture-a");
        assert_eq!(b.expose_secret(), "fixture-b");
        assert!(!format!("{a:?} {b:?}").contains("fixture"));
    }

    #[test]
    fn rejects_expired_codes_redirects_and_bad_keys_without_echoing_bodies() {
        for (status, body) in [
            (403, r#"{"error":"Authorization code expired: secret"}"#),
            (307, r#"{"key":"secret"}"#),
            (200, r#"{"key":"secret","error":"denied"}"#),
            (200, r#"{"key":""}"#),
            (200, "secret"),
        ] {
            let err = fixture(login(), status, body).unwrap_err();
            if status != 200 {
                assert!(err.to_string().contains(&format!("HTTP {status}")));
            }
            assert!(!format!("{err} {err:?}").contains("secret"));
        }
    }
}
