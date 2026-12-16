// Authentication token resolution/storage (`hf.Token`) and `HF_*` environment
// variable helpers, matching the official Hugging Face clients.

package hf

import { SecretString } from "crypto"
import { Arc } from "sync"
import { Debug, Formatter, Result as FmtResult } from "fmt"
import { Path } from "path"
import { Duration } from "time"
import "env"
import "fs"
import "io"

/// Default Hugging Face Hub endpoint.
public const DEFAULT_ENDPOINT: &static string = "https://huggingface.co"

/// A Hugging Face Hub authentication token, backed by `crypto.SecretString`.
///
/// Cloning shares the underlying secret without copying its bytes; `Debug`
/// prints only `SecretString(N bytes)`.
@derive(Clone)
public struct Token {
    secret: Arc<SecretString>
}

implement Token {
    /// Wraps `text` in a `Token`. The bytes are zeroed when the last clone drops.
    public func new(text: string) -> Token {
        Token { secret: Arc.new(SecretString.new(text)) }
    }

    /// Wraps an existing `crypto.SecretString`.
    public func fromSecret(secret: SecretString) -> Token {
        Token { secret: Arc.new(secret) }
    }

    /// Exposes the raw token string for setting an `Authorization` header.
    public func exposeSecret(&self) -> &string {
        self.secret.exposeSecret()
    }

    /// Length of the token in bytes.
    public func len(&self) -> uint {
        self.secret.len()
    }

    /// Returns the path where the token file is stored (`HF_TOKEN_PATH`, else
    /// `$HF_HOME/token`).
    public func path() -> Path {
        if let Some(p) = nonEmptyEnv("HF_TOKEN_PATH") {
            return Path.fromString(p)
        }
        resolveHfHome().join("token")
    }

    /// Resolves a token from `HF_TOKEN`, legacy `HUGGING_FACE_HUB_TOKEN`, or
    /// the token file at `Token.path()`.
    public async func load() -> HfResult<Option<Token>> {
        if let Some(tok) = envToken() {
            return Ok(Some(tok))
        }
        let p = Token.path()
        match fs.readText(p.asStr()).await {
            Ok(text) => {
                let trimmed = text.trim()
                if trimmed.isEmpty() {
                    Ok(None)
                } else {
                    Ok(Some(Token.new(String.from(trimmed))))
                }
            }
            Err(e) => {
                if e.kind() == io.ErrorKind.NotFound {
                    Ok(None)
                } else {
                    Err(Error.fromIo(e))
                }
            }
        }
    }

    /// Blocking form of `Token.load()`.
    public func loadBlocking() -> HfResult<Option<Token>> {
        if let Some(tok) = envToken() {
            return Ok(Some(tok))
        }
        let p = Token.path()
        match fs.readTextBlocking(p.asStr()) {
            Ok(text) => {
                let trimmed = text.trim()
                if trimmed.isEmpty() {
                    Ok(None)
                } else {
                    Ok(Some(Token.new(String.from(trimmed))))
                }
            }
            Err(e) => {
                if e.kind() == io.ErrorKind.NotFound {
                    Ok(None)
                } else {
                    Err(Error.fromIo(e))
                }
            }
        }
    }

    /// Saves `token` to `Token.path()` with mode `0600` (owner read/write only),
    /// matching `hf auth login`.
    public async func save(token: &string) -> HfResult<()> {
        let p = Token.path()
        if let Some(parent) = p.parent() {
            if !parent.isEmpty() {
                fs.createDirAll(parent).await?
            }
        }
        var opts = fs.OpenOptions.new()
        var file = opts.write(true).create(true).truncate(true).mode(0o600).open(p.asStr()).await?
        file.writeAll(token.trim().asBytes()).await?
        file.flush().await?
        Ok(())
    }

    /// Blocking form of `Token.save()`.
    public func saveBlocking(token: &string) -> HfResult<()> {
        let p = Token.path()
        if let Some(parent) = p.parent() {
            if !parent.isEmpty() {
                fs.createDirAllBlocking(parent)?
            }
        }
        var opts = fs.OpenOptions.new()
        var file = opts.write(true).create(true).truncate(true).mode(0o600).openBlocking(p.asStr())?
        file.writeAllBlocking(token.trim().asBytes())?
        file.flushBlocking()?
        Ok(())
    }

    /// Removes the saved token file at `Token.path()`, if it exists.
    public async func remove() -> HfResult<()> {
        let p = Token.path()
        match fs.removeFile(p.asStr()).await {
            Ok(()) => Ok(())
            Err(e) => {
                if e.kind() == io.ErrorKind.NotFound {
                    Ok(())
                } else {
                    Err(Error.fromIo(e))
                }
            }
        }
    }

    /// Blocking form of `Token.remove()`.
    public func removeBlocking() -> HfResult<()> {
        let p = Token.path()
        match fs.removeFileBlocking(p.asStr()) {
            Ok(()) => Ok(())
            Err(e) => {
                if e.kind() == io.ErrorKind.NotFound {
                    Ok(())
                } else {
                    Err(Error.fromIo(e))
                }
            }
        }
    }
}

implement PartialEq for Token {
    func eq(&self, other: &Token) -> bool {
        *self.secret == *other.secret
    }
}

implement Eq for Token {}

implement Debug for Token {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        Debug.fmt(&*self.secret, f)
    }
}

// --- Environment resolution helpers ---

internal func nonEmptyEnv(key: &string) -> Option<string> {
    match env.get(key) {
        Some(v) => {
            let trimmed = v.trim()
            if trimmed.isEmpty() { None } else { Some(String.from(trimmed)) }
        }
        None => None
    }
}

internal func envToken() -> Option<Token> {
    if let Some(t) = nonEmptyEnv("HF_TOKEN") {
        return Some(Token.new(t))
    }
    if let Some(t) = nonEmptyEnv("HUGGING_FACE_HUB_TOKEN") {
        return Some(Token.new(t))
    }
    None
}

/// Resolves `$HF_HOME` (default `$XDG_CACHE_HOME/huggingface` or `~/.cache/huggingface`).
public func resolveHfHome() -> Path {
    if let Some(h) = nonEmptyEnv("HF_HOME") {
        return Path.fromString(h)
    }
    if let Some(xdg) = nonEmptyEnv("XDG_CACHE_HOME") {
        return Path.fromString(xdg).join("huggingface")
    }
    match env.homeDir() {
        Some(home) => home.join(".cache").join("huggingface")
        None => Path.from(".cache/huggingface")
    }
}

/// Resolves `$HF_HUB_CACHE` (else legacy `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`).
public func resolveHubCache() -> Path {
    if let Some(c) = nonEmptyEnv("HF_HUB_CACHE") {
        return Path.fromString(c)
    }
    if let Some(c) = nonEmptyEnv("HUGGINGFACE_HUB_CACHE") {
        return Path.fromString(c)
    }
    resolveHfHome().join("hub")
}

/// Resolves `$HF_ENDPOINT` (default `https://huggingface.co`), without trailing `/`.
internal func resolveEndpoint() -> string {
    var ep = match nonEmptyEnv("HF_ENDPOINT") {
        Some(v) => v
        None => String.from(DEFAULT_ENDPOINT)
    }
    while ep.endsWith("/") {
        let _ = ep.pop()
    }
    ep
}

internal func envBool(key: &string) -> bool {
    match nonEmptyEnv(key) {
        Some(v) => {
            let s = v.asStr()
            s == "1" || s == "true" || s == "TRUE" || s == "True" || s == "yes" || s == "YES" || s == "on" || s == "ON"
        }
        None => false
    }
}

internal func envTimeout(key: &string, defaultSecs: uint64) -> Duration {
    match nonEmptyEnv(key) {
        Some(v) => {
            match parseUint64(v.asStr()) {
                Some(secs) if secs > 0 => Duration.fromSecs(secs)
                _ => Duration.fromSecs(defaultSecs)
            }
        }
        None => Duration.fromSecs(defaultSecs)
    }
}

internal func parseUint64(s: &string) -> Option<uint64> {
    let b = s.trim().asBytes()
    if b.isEmpty() {
        return None
    }
    var n: uint64 = 0
    var i: uint = 0
    while i < b.len() {
        if b[i] < b'0' || b[i] > b'9' {
            return None
        }
        let d = (b[i] - b'0') as uint64
        if n > (uint64.MAX - d) / 10 {
            return None
        }
        n = n * 10 + d
        i += 1
    }
    Some(n)
}
