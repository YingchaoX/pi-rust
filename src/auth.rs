use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;

const AUTH: &str = "https://auth.openai.com";
const CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
static AUTH_WRITE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CodexCredential {
    #[serde(rename = "type")]
    kind: String,
    access: String,
    #[serde(default)]
    refresh: String,
    #[serde(default)]
    expires: u64,
    account_id: String,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: String,
    expires_in: u64,
}

fn http_client() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()?)
}

pub async fn login_codex(agent_dir: &Path) -> Result<()> {
    let client = http_client()?;
    let credential = device_login(&client, AUTH, |url, code| {
        eprintln!("Open {url} and enter code {code}. Press Ctrl-C to cancel.");
    })
    .await?;
    let _guard = AUTH_WRITE.lock().await;
    let auth = read_auth(agent_dir).await?;
    save_codex(agent_dir, auth, &credential).await
}

async fn device_login(
    client: &reqwest::Client,
    auth_base: &str,
    on_code: impl FnOnce(&str, &str),
) -> Result<CodexCredential> {
    #[derive(Deserialize)]
    struct DeviceCode {
        device_auth_id: String,
        user_code: String,
        interval: Value,
    }
    #[derive(Deserialize)]
    struct Approved {
        authorization_code: String,
        code_verifier: String,
    }
    let response = client
        .post(format!("{auth_base}/api/accounts/deviceauth/usercode"))
        .json(&json!({"client_id":CLIENT_ID}))
        .send()
        .await?
        .error_for_status()?;
    let device: DeviceCode = response
        .json()
        .await
        .context("invalid Codex device authorization response")?;
    let interval = device
        .interval
        .as_u64()
        .or_else(|| device.interval.as_str()?.trim().parse().ok())
        .context("invalid Codex device polling interval")?
        .max(1);
    on_code(&format!("{auth_base}/codex/device"), &device.user_code);
    let approved =
        tokio::time::timeout(Duration::from_secs(900), async {
            loop {
                tokio::time::sleep(Duration::from_secs(interval)).await;
                let response = client.post(format!("{auth_base}/api/accounts/deviceauth/token"))
                .json(&json!({"device_auth_id":device.device_auth_id,"user_code":device.user_code}))
                .send().await?;
                if matches!(response.status().as_u16(), 403 | 404) {
                    continue;
                }
                return response
                    .error_for_status()?
                    .json::<Approved>()
                    .await
                    .context("invalid Codex device token response");
            }
        })
        .await
        .context("Codex device code expired")??;
    let redirect = format!("{auth_base}/deviceauth/callback");
    exchange(
        client,
        auth_base,
        &[
            ("grant_type", "authorization_code"),
            ("client_id", CLIENT_ID),
            ("code", &approved.authorization_code),
            ("code_verifier", &approved.code_verifier),
            ("redirect_uri", &redirect),
        ],
    )
    .await
}

pub(crate) async fn codex_credentials(agent_dir: &Path) -> Result<(String, String)> {
    if let Ok(access) = std::env::var("OPENAI_CODEX_ACCESS_TOKEN") {
        let account = std::env::var("OPENAI_CODEX_ACCOUNT_ID")
            .ok()
            .or_else(|| account_id(&access))
            .context("set OPENAI_CODEX_ACCOUNT_ID")?;
        return Ok((access, account));
    }
    load_codex(&http_client()?, AUTH, agent_dir).await
}

async fn load_codex(
    client: &reqwest::Client,
    auth_base: &str,
    agent_dir: &Path,
) -> Result<(String, String)> {
    let _guard = AUTH_WRITE.lock().await;
    let auth = read_auth(agent_dir).await?;
    let mut credential: CodexCredential = serde_json::from_value(auth["openai-codex"].clone())
        .context("run pi-rust --login openai-codex or set OPENAI_CODEX_ACCESS_TOKEN")?;
    if credential.expires != 0
        && credential.expires <= crate::protocol::now_ms().saturating_add(30_000)
    {
        ensure!(
            !credential.refresh.is_empty(),
            "Codex login expired. Log in again."
        );
        credential = exchange(
            client,
            auth_base,
            &[
                ("grant_type", "refresh_token"),
                ("client_id", CLIENT_ID),
                ("refresh_token", &credential.refresh),
            ],
        )
        .await?;
        save_codex(agent_dir, auth, &credential).await?;
    }
    Ok((credential.access, credential.account_id))
}

async fn exchange(
    client: &reqwest::Client,
    auth_base: &str,
    fields: &[(&str, &str)],
) -> Result<CodexCredential> {
    let token: TokenResponse = client
        .post(format!("{auth_base}/oauth/token"))
        .form(fields)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("invalid Codex token response")?;
    let account_id =
        account_id(&token.access_token).context("access token has no ChatGPT account ID")?;
    Ok(CodexCredential {
        kind: "oauth".into(),
        access: token.access_token,
        refresh: token.refresh_token,
        expires: crate::protocol::now_ms().saturating_add(token.expires_in.saturating_mul(1000)),
        account_id,
    })
}

fn account_id(access: &str) -> Option<String> {
    let encoded = access.split('.').nth(1)?;
    let decoded = URL_SAFE_NO_PAD.decode(encoded).ok()?;
    let claims: Value = serde_json::from_slice(&decoded).ok()?;
    claims
        .pointer("/https:~1~1api.openai.com~1auth/chatgpt_account_id")?
        .as_str()
        .map(str::to_owned)
}

async fn read_auth(agent_dir: &Path) -> Result<Value> {
    match tokio::fs::read(agent_dir.join("auth.json")).await {
        Ok(data) => {
            let auth: Value = serde_json::from_slice(&data).context("invalid agent auth.json")?;
            ensure!(auth.is_object(), "agent auth.json must contain an object");
            Ok(auth)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(json!({})),
        Err(error) => Err(error.into()),
    }
}

async fn save_codex(agent_dir: &Path, mut auth: Value, credential: &CodexCredential) -> Result<()> {
    auth["openai-codex"] = serde_json::to_value(credential)?;
    tokio::fs::create_dir_all(agent_dir).await?;
    let temporary = agent_dir.join(format!(".auth-{}.tmp", uuid::Uuid::new_v4()));
    let result = async {
        let mut options = tokio::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(&temporary).await?;
        file.write_all(&serde_json::to_vec_pretty(&auth)?).await?;
        file.sync_all().await?;
        drop(file);
        tokio::fs::rename(&temporary, agent_dir.join("auth.json")).await?;
        Ok(())
    }
    .await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&temporary).await;
    }
    result
}

pub async fn login(provider: &str, agent_dir: &Path) -> Result<()> {
    if provider != "openai-codex" {
        bail!(
            "OAuth login is available for openai-codex. Other providers use API keys or their existing environment-based credentials."
        );
    }
    login_codex(agent_dir).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;

    #[tokio::test]
    async fn device_login_and_refresh_rotate_isolated_credentials() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let claims = json!({"https://api.openai.com/auth":{"chatgpt_account_id":"test-account"}});
        let access = format!(
            "head.{}.signature",
            URL_SAFE_NO_PAD.encode(claims.to_string())
        );
        let tokens = [
            json!({"access_token":access,"refresh_token":"refresh-a","expires_in":0}),
            json!({"access_token":access,"refresh_token":"refresh-b","expires_in":600}),
        ];
        let results = [
            (
                "/api/accounts/deviceauth/usercode",
                "client_id",
                json!({
                    "device_auth_id":"dev-id", "user_code":"MOCKCODE", "interval":"0"
                }),
            ),
            (
                "/api/accounts/deviceauth/token",
                "MOCKCODE",
                json!({
                    "authorization_code":"code", "code_verifier":"verifier"
                }),
            ),
            (
                "/oauth/token",
                "grant_type=authorization_code",
                tokens[0].clone(),
            ),
            ("/oauth/token", "refresh_token=refresh-a", tokens[1].clone()),
        ];
        let server = std::thread::spawn(move || {
            for (path, expected, result) in results {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert_eq!(line.split_whitespace().nth(1), Some(path));
                let mut length = 0;
                loop {
                    line.clear();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(raw) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = raw.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                assert!(String::from_utf8(body).unwrap().contains(expected));
                let result = result.to_string();
                write!(stream, "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{result}", result.len()).unwrap();
            }
        });

        let home = tempfile::tempdir().unwrap();
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        let flow = device_login(&client, &origin, |url, code| {
            assert!(url.ends_with("/codex/device"));
            assert_eq!(code, "MOCKCODE");
        });
        let credential = flow.await.unwrap();
        save_codex(
            home.path(),
            json!({"other":{"type":"api_key","key":"mock"}}),
            &credential,
        )
        .await
        .unwrap();
        let (_, account) = load_codex(&client, &origin, home.path()).await.unwrap();
        assert_eq!(account, "test-account");
        let stored = read_auth(home.path()).await.unwrap();
        assert_eq!(stored["openai-codex"]["refresh"], "refresh-b");
        assert_eq!(stored["other"]["key"], "mock");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let metadata = std::fs::metadata(home.path().join("auth.json")).unwrap();
            assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        }
        server.join().unwrap();
    }
}
