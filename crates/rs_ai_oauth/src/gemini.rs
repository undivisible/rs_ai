//! Blocking Google desktop authorization using the calling application's registration.
//! Run on a worker thread. Open the URL in the system browser, never a webview.
//! [Connect with Gemini](https://aistudio.google.com/docs/google-ai-ultra-coding-app-interest)
//! requires Google approval. An API project grant is not a subscription grant.

use crate::{browser_auth::AuthorizationAttempt, OAuthError, OAuthTokens};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine};
use ring::{
    rand::SystemRandom,
    signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_FIXED_SIGNING as ES256},
};
use serde::Deserialize;
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";

/// Device-bound Plan state. Serialize only into secure local storage after
/// each exchange, since Google can rotate the nonce on success.
#[derive(serde::Serialize, Deserialize)]
pub struct DeviceKey {
    pkcs8: Vec<u8>,
    nonce: std::cell::RefCell<Option<String>>,
}

/// Generate a fresh P-256 PKCS#8 key for one Plan connection. Keep it in
/// device-local secure storage alongside the refresh token, never in logs.
pub fn generate_device_key() -> Result<DeviceKey, OAuthError> {
    EcdsaKeyPair::generate_pkcs8(&ES256, &SystemRandom::new())
        .map(|doc| DeviceKey {
            pkcs8: doc.as_ref().to_vec(),
            nonce: Default::default(),
        })
        .map_err(|_| OAuthError::Auth("Cannot create device key".into()))
}

fn proof(key: &DeviceKey, code: Option<&str>, time: SystemTime) -> Result<String, OAuthError> {
    use sha2::{Digest, Sha256};
    let invalid = || OAuthError::Auth("Cannot sign device proof".into());
    let rng = SystemRandom::new();
    let pair = EcdsaKeyPair::from_pkcs8(&ES256, &key.pkcs8, &rng).map_err(|_| invalid())?;
    let point = pair.public_key().as_ref();
    let header = json!({"typ":"dpop+jwt", "alg":"ES256", "jwk": {
        "kty":"EC", "crv":"P-256", "x":B64.encode(&point[1..33]), "y":B64.encode(&point[33..])
    }});
    // Google binds the first proof to the decoded code, unlike a refresh.
    let jti = if let Some(code) = code {
        B64.encode(Sha256::digest(code.as_bytes()))
    } else {
        let mut id = [0; 16];
        getrandom::getrandom(&mut id).map_err(|_| invalid())?;
        B64.encode(id)
    };
    let mut claims = json!({"jti":jti, "htm":"POST", "htu":TOKEN_URL,
        "iat":time.duration_since(UNIX_EPOCH).map_err(|_| invalid())?.as_secs()});
    if let Some(nonce) = key.nonce.borrow().as_deref() {
        claims["nonce"] = nonce.into();
    }
    let input = format!(
        "{}.{}",
        B64.encode(header.to_string()),
        B64.encode(claims.to_string())
    );
    let signature = pair.sign(&rng, input.as_bytes()).map_err(|_| invalid())?;
    Ok(format!("{input}.{}", B64.encode(signature.as_ref())))
}

/// Select one grant. Store refresh tokens separately by client ID and grant.
#[derive(Clone, Copy)]
pub enum Grant<'a> {
    /// Gemini API using the caller's Cloud project and its quota.
    Project,
    /// Approved clients only. Supply the same key from [`generate_device_key`]
    /// on login and refresh. Reconnect if the key is lost.
    Plan(&'a DeviceKey),
}

impl Grant<'_> {
    fn scope(self) -> &'static str {
        match self {
            Self::Project => "https://www.googleapis.com/auth/cloud-platform",
            Self::Plan(_) => "https://www.googleapis.com/auth/generative-language.peruserquota",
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
    pub grant: Grant<'a>,
    #[cfg(test)]
    token_url: &'a str,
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
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(network)?;
        #[cfg(not(test))]
        let endpoint = TOKEN_URL;
        #[cfg(test)]
        let endpoint = self.token_url;
        let code = fields
            .iter()
            .find_map(|&(name, value)| (name == "code").then_some(value));
        let mut retried_nonce = false;
        let mut server_time = None;
        let response = loop {
            let mut request = client.post(endpoint).form(&form);
            if let Grant::Plan(key) = self.grant {
                request = request.header(
                    "DPoP",
                    proof(key, code, server_time.unwrap_or_else(SystemTime::now))?,
                );
            }
            let response = request.send().map_err(network)?;
            let nonce = response
                .headers()
                .get("DPoP-Nonce")
                .and_then(|v| v.to_str().ok())
                .filter(|v| !v.is_empty());
            if let (Grant::Plan(key), Some(value)) = (self.grant, nonce) {
                key.nonce.replace(Some(value.to_owned()));
            }
            let received_nonce = nonce.is_some();
            if response.status().is_success() {
                break response;
            }
            let status = response.status().as_u16();
            if matches!(self.grant, Grant::Plan(_)) && matches!(status, 400 | 401) {
                let headers = response.headers().clone();
                let error = response.json::<serde_json::Value>().unwrap_or_default();
                match error["error"].as_str() {
                    Some("use_dpop_nonce") if received_nonce && !retried_nonce => {
                        retried_nonce = true;
                        continue;
                    }
                    Some("invalid_dpop_proof") if server_time.is_none() => {
                        server_time = headers
                            .get("date")
                            .and_then(|v| v.to_str().ok())
                            .and_then(|v| httpdate::parse_http_date(v).ok());
                        if server_time.is_some() {
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            return Err(OAuthError::Auth(format!(
                "Google token request failed ({status})"
            )));
        };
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
    fn tokens(self, grant: Grant<'_>, previous: Option<&str>) -> Result<OAuthTokens, OAuthError> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let invalid = || OAuthError::Auth("Missing or invalid Google grant".into());
        if !self.scope.split_ascii_whitespace().eq([grant.scope()])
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
    fn login_and_refresh_sign_fresh_proofs_on_challenge() {
        use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_FIXED};
        use sha2::{Digest, Sha256};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/token", listener.local_addr().unwrap());
        let key = generate_device_key().unwrap();
        let pair = EcdsaKeyPair::from_pkcs8(&ES256, &key.pkcs8, &SystemRandom::new()).unwrap();
        let server = std::thread::spawn(move || {
            let mut ids = std::collections::HashSet::new();
            let mut authorization = None;
            for step in 0..4 {
                let (mut socket, _) = listener.accept().unwrap();
                let mut input = BufReader::new(&socket);
                let mut lines = input.by_ref().lines().map(Result::unwrap);
                assert_eq!(lines.next().unwrap(), "POST /token HTTP/1.1");
                let headers: std::collections::HashMap<_, _> = lines
                    .take_while(|l| !l.is_empty())
                    .map(|l| {
                        let (name, value) = l.split_once(": ").unwrap();
                        (name.to_ascii_lowercase(), value.to_owned())
                    })
                    .collect();
                let mut body = vec![0; headers["content-length"].parse().unwrap()];
                input.read_exact(&mut body).unwrap();
                let form: std::collections::HashMap<String, String> =
                    serde_urlencoded::from_bytes(&body).unwrap();
                assert_eq!(form["client_id"], "fixture");
                assert_eq!(form["client_secret"], "secret");
                if step == 0 {
                    assert_eq!(form["grant_type"], "authorization_code");
                    assert_eq!(form["code"], "a+b");
                    authorization = Some((
                        form["redirect_uri"].clone(),
                        B64.encode(Sha256::digest(form["code_verifier"].as_bytes())),
                    ));
                } else {
                    assert_eq!(form["grant_type"], "refresh_token");
                    assert_eq!(form["refresh_token"], "original");
                }
                let (signed, sig) = headers["dpop"].rsplit_once('.').unwrap();
                UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, pair.public_key().as_ref())
                    .verify(signed.as_bytes(), &B64.decode(sig).unwrap())
                    .unwrap();
                let (header, claims) = signed.split_once('.').unwrap();
                let decode = |s| {
                    serde_json::from_slice::<serde_json::Value>(&B64.decode(s).unwrap()).unwrap()
                };
                assert_eq!(decode(header)["typ"], "dpop+jwt");
                let claims = decode(claims);
                assert!(ids.insert(claims["jti"].as_str().unwrap().to_owned()));
                assert_eq!(claims["htu"], TOKEN_URL);
                assert_eq!(claims["htm"], "POST");
                if step == 0 {
                    assert_eq!(claims["jti"], B64.encode(Sha256::digest(b"a+b")));
                    assert!(claims.get("nonce").is_none());
                } else if step == 1 {
                    assert_eq!(claims["nonce"], "initial");
                } else {
                    assert_eq!(claims["nonce"], "challenge");
                }
                if step == 3 {
                    assert_eq!(claims["iat"], 784111777);
                }
                let (status, reply) = match step {
                    1 => ("400 Bad Request", json!({"error":"use_dpop_nonce"})),
                    2 => ("400 Bad Request", json!({"error":"invalid_dpop_proof"})),
                    _ => (
                        "200 OK",
                        json!({"access_token":"access","token_type":"Bearer","expires_in":3600,"refresh_token":if step == 0 {"original"} else {"rotated"},"scope":"https://www.googleapis.com/auth/generative-language.peruserquota"}),
                    ),
                };
                let nonce = if step == 0 { "initial" } else { "challenge" };
                write!(socket,"HTTP/1.1 {status}\r\nDate: Sun, 06 Nov 1994 08:49:37 GMT\r\nDPoP-Nonce: {nonce}\r\nConnection: close\r\n\r\n{reply}").unwrap();
            }
            authorization.unwrap()
        });
        let client = DesktopClient {
            client_id: "fixture",
            client_secret: Some("secret"),
            grant: Grant::Plan(&key),
            token_url: &endpoint,
        };
        let mut sent = None;
        let tokens = client
            .login(|url| {
                let url = url::Url::parse(url).unwrap();
                let params: std::collections::HashMap<_, _> = url.query_pairs().collect();
                let redirect = &params["redirect_uri"];
                sent = Some((redirect.to_string(), params["code_challenge"].to_string()));
                let mut stream = TcpStream::connect(
                    redirect
                        .strip_prefix("http://")
                        .unwrap()
                        .trim_end_matches('/'),
                )?;
                write!(
                    stream,
                    "GET /?state={}&code=a%2Bb HTTP/1.1\r\n\r\n",
                    params["state"]
                )
            })
            .unwrap();
        let refreshed = client
            .refresh(tokens.refresh_token.as_deref().unwrap())
            .unwrap();
        assert_eq!(refreshed.refresh_token.as_deref(), Some("rotated"));
        assert_eq!(server.join().unwrap(), sent.unwrap());
    }

    #[test]
    fn consent_uses_own_registration_and_ignores_unrelated_callbacks() {
        let key = generate_device_key().unwrap();
        let client = DesktopClient {
            client_id: "fixture",
            client_secret: Some("private"),
            grant: Grant::Plan(&key),
            token_url: "http://127.0.0.1:1",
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
        let key = generate_device_key().unwrap();
        assert!(reply().tokens(Grant::Plan(&key), None).is_err());
        for grant in [Grant::Project, Grant::Plan(&key)] {
            let mixed = || Reply {
                scope: format!("{} {}", Grant::Project.scope(), Grant::Plan(&key).scope()),
                ..reply()
            };
            assert!(mixed().tokens(grant, None).is_err());
            assert!(mixed().tokens(grant, Some("previous")).is_err());
        }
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
