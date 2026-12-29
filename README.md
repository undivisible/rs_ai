# rs_ai — Rust AI SDK (v0.3.0, unreleased)

Comprehensive Rust SDK for AI applications. Cloud + local providers, streaming, agent loop, image/video generation, realtime voice, and a clean async-first API.

**For agents:** see [AGENTS.md](AGENTS.md) for workspace layout, trait definitions, provider internals, and testing conventions.

## OpenRouter on localhost

The native `rs_ai_oauth::openrouter::Login` implements [OpenRouter PKCE](https://openrouter.ai/docs/guides/overview/auth/oauth). It returns an **API key that spends the user's credits**, not a subscription or a refresh token. The key can outlive the login and may have no spending limit or expiry.

Bind a loopback listener first. Create one `Login::new(port)` per local user session, open `authorization_url()` in the system browser and route only that listener's `/callback` to `finish` with the full URL on a worker thread. Drop the login and close the listener on cancellation. The library limits the whole attempt to ten minutes; OpenRouter separately expires single-use codes ten minutes after issuance. Restart after failure. Never log either URL. Store `ApiKey::expose_secret()` in the initiating user's OS keychain only. The exchange does not verify a particular account identity.

## Connect with Gemini on desktop

Use `rs_ai_oauth` 0.3.1 with your own [Google Desktop app registration](https://developers.google.com/identity/protocols/oauth2/native-app). `gemini::DesktopClient::login` binds a random loopback port and passes the consent URL to your system-browser opener. Run it off the UI thread. Store refresh tokens in the OS credential store by client ID and grant. Call `refresh` with the same registration and replace the stored token with the returned one. Never log the URL or tokens.

Choose `gemini::Grant::Plan(&key)` only for [Google-approved Connect with Gemini clients](https://aistudio.google.com/docs/google-ai-ultra-coding-app-interest). Generate one key per login with `gemini::generate_device_key()`. Keep it in device-local secure storage with that refresh token and supply it again on refresh. The client signs both exchanges with DPoP and requests only `generative-language.peruserquota` for `interactions:createPerUserQuota`. This pilot path has synthetic test coverage only. Reconnect when Google expires the session.

`Grant::Project` requests `cloud-platform` for the [Gemini API](https://ai.google.dev/gemini-api/docs/oauth). Send the resulting access token as a Bearer credential with `x-goog-user-project` set to your authorized Cloud billing project. The library rejects mixed scopes and never switches grants. Neither flow uses the legacy Gemini CLI preset.

## Quick Start

Add the SDK and pick a provider. Pass your API key with `.api_key(...)`.
The example below reads it from the `ANTHROPIC_API_KEY` environment variable.
Version 0.3.0 is unreleased; the dependency examples apply after publication.

```toml
[dependencies]
rs_ai = "0.3"
tokio = { version = "1", features = ["full"] }
```

```rust
use rs_ai::claude;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let answer = claude()
        .api_key(std::env::var("ANTHROPIC_API_KEY")?)
        .model("claude-sonnet-4-6")
        .generate("What is 2+2?")
        .await?;
    println!("{}", answer);
    Ok(())
}
```

```bash
ANTHROPIC_API_KEY=sk-ant-... cargo run
```

### Streaming

```rust
use rs_ai::claude;
use futures::StreamExt;

let mut stream = claude()
    .api_key(std::env::var("ANTHROPIC_API_KEY")?)
    .model("claude-sonnet-4-6")
    .stream("Write a poem")
    .await?;
while let Some(chunk) = stream.next().await {
    print!("{}", chunk?);
}
```

### Agent Loop (auto tool execution)

```rust
use rs_ai_core::agent_loop;
use rs_ai_core::tool::ToolSet;

let mut tools = ToolSet::new();
tools.add(MyWeatherTool);

let result = agent_loop(&model, "What's the weather?".into(),
    Default::default().max_steps(5), Some(&tools)).await?;
// result.steps holds each intermediate step
```

### Provider Registry

```rust
use rs_ai_core::create_provider_registry;
use rs_ai_providers::chatgpt::ChatGptProvider;

let registry = create_provider_registry()
    .register("openai", ChatGptProvider::new("sk-..."));
let model = registry.model("openai/gpt-4o")?;
```

### Image Generation

```rust
let image = rs_ai::chatgpt()
    .model("dall-e-3")
    .generate_image("A cat in space", Default::default())
    .await?;
// image.data holds the bytes
```

## Providers

| Function | Provider | Example key variable | Extras |
|---|---|---|---|
| `rs_ai::claude()` | Anthropic Claude | `ANTHROPIC_API_KEY` | streaming, tools, vision |
| `rs_ai::chatgpt()` | OpenAI ChatGPT | `OPENAI_API_KEY` | DALL-E, TTS, STT, realtime |
| `rs_ai::gemini()` | Google Gemini | `GOOGLE_API_KEY` | Imagen, Veo, live API |
| `rs_ai::xai()` | xAI Grok | `XAI_API_KEY` | Grok Imagine |
| `rs_ai::cloudflare(id)` | Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN` | — |
| `rs_ai::compatible(url)` | Any OpenAI-compatible | `OPENAI_API_KEY` | OpenRouter, vLLM, Ollama, etc. |

## Real TTS/STT

```rust
let audio = rs_ai::chatgpt()
    .model("tts-1")
    .speak("Hello world!")  // Returns real MP3 bytes via OpenAI TTS
    .await?;

let text = rs_ai::chatgpt()
    .model("whisper-1")
    .transcribe(audio_bytes, "audio/webm")
    .await?;
```

## Reranking (Cohere / Voyage)

```rust
use rs_ai_providers::cohere::CohereRerankingModel;
use rs_ai_core::RerankOptions;

let model = CohereRerankingModel::new("rerank-v3.5", api_key);
let result = model.rerank("my query", vec!["doc1".into(), "doc2".into()], RerankOptions::default()).await?;
```

## Local Runtimes

```toml
[dependencies]
rs_ai_local = { version = "0.3", features = ["browser"] }       # WASM browser AI
rs_ai_local = { version = "0.3", features = ["gemini-nano"] }   # Android Gemini Nano
rs_ai_local = { version = "0.3", features = ["foundationmodels"] } # macOS Apple FM
rs_ai_local = { version = "0.3", features = ["phi-silica"] }    # Windows Phi Silica
```

## Testing

```bash
make ci        # fmt + check + clippy + test + doc (152 tests)
cargo test     # same
```

## License

ISC
