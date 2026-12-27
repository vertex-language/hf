// Error types (`hf.Error`, `hf.ErrorKind`, `hf.HfResult`).

package hf

import { Debug, Display, Formatter, Error as FmtError } from "fmt"
import { Error as CoreError } from "error"
import { Error as IoError } from "io"
import { Error as HttpError } from "http"
import { Error as JsonError } from "json"
import { ParseError as UrlParseError } from "url"

/// Categories of errors returned by the `hf` Hub client.
@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum ErrorKind {
    RepoNotFound
    RevisionNotFound
    EntryNotFound
    GatedRepo
    Unauthorized
    Forbidden
    RateLimited
    Offline
    NotCached
    Checksum
    InvalidRepoId
    InvalidResponse
    Http
    Io
}

/// An error returned by a Hugging Face Hub request, download, or cache operation.
public struct Error {
    kind: ErrorKind
    message: string
    httpError: Option<HttpError>
    ioError: Option<IoError>
}

/// Result alias for `hf` operations.
public type HfResult<T> = Result<T, Error>

implement Error {
    public func new(kind: ErrorKind, message: &string) -> Error {
        Error { kind, message: String.from(message), httpError: None, ioError: None }
    }

    public func fromString(kind: ErrorKind, message: string) -> Error {
        Error { kind, message, httpError: None, ioError: None }
    }

    public func fromHttp(err: HttpError) -> Error {
        let msg = format("{err}")
        Error { kind: ErrorKind.Http, message: msg, httpError: Some(err), ioError: None }
    }

    public func fromIo(err: IoError) -> Error {
        let msg = format("{err}")
        Error { kind: ErrorKind.Io, message: msg, httpError: None, ioError: Some(err) }
    }

    public func kind(&self) -> ErrorKind { self.kind }
    public func message(&self) -> &string { self.message.asStr() }
    public func httpError(&self) -> Option<&HttpError> { self.httpError.asRef() }
    public func ioError(&self) -> Option<&IoError> { self.ioError.asRef() }
}

implement From<HttpError> for Error {
    func from(err: HttpError) -> Error { Error.fromHttp(err) }
}

implement From<IoError> for Error {
    func from(err: IoError) -> Error { Error.fromIo(err) }
}

implement From<JsonError> for Error {
    func from(err: JsonError) -> Error {
        Error.fromString(ErrorKind.InvalidResponse, format("invalid JSON from Hub: {err}"))
    }
}

implement From<UrlParseError> for Error {
    func from(err: UrlParseError) -> Error {
        Error.fromString(ErrorKind.InvalidResponse, format("invalid URL: {err}"))
    }
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) -> error<FmtError> {
        f.writeStr(self.message.asStr())?
    }
}

implement Debug for Error {
    func fmt(&self, f: &mut Formatter) -> error<FmtError> {
        f.debugStruct("Error")
            .field("kind", &self.kind)
            .field("message", &self.message)
            .finish()?
    }
}

implement CoreError for Error {}
