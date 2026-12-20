//! Local append telemetry. A receipt grants no action or retry authority.
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::ffi::OsStr;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppendStatus { AppendedAndSynced, OpenFailed, WriteFailed, SyncFailed }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppendReceipt {
    pub status: AppendStatus,
    pub expected_bytes: u64,
    pub acknowledged_bytes: u64,
    pub path: PathBuf,
    pub error: Option<String>,
}
impl AppendReceipt {
    /// Preserve historical success feedback exactly. Failure text is stable and
    /// excludes platform-specific errors/paths; it reports no whole-action retry.
    pub fn feedback_summary(&self, original: &str) -> String {
        let status=match self.status {
            AppendStatus::AppendedAndSynced => return original.to_owned(),
            AppendStatus::OpenFailed => "OpenFailed",
            AppendStatus::WriteFailed => "WriteFailed",
            AppendStatus::SyncFailed => "SyncFailed",
        };
        format!("{original} [artifact_delivery={status}; acknowledged_bytes={}; expected_bytes={}]",
            self.acknowledged_bytes,self.expected_bytes)
    }
}

trait AppendSink: Write { fn sync_data(&mut self) -> io::Result<()>; }
impl AppendSink for File {
    fn sync_data(&mut self) -> io::Result<()> { File::sync_data(self) }
}
fn write_and_sync(sink: &mut impl AppendSink, path: &Path, bytes: &[u8]) -> AppendReceipt {
    let mut receipt=AppendReceipt {status:AppendStatus::AppendedAndSynced,
        expected_bytes:bytes.len() as u64,acknowledged_bytes:0,path:path.to_path_buf(),error:None};
    let mut offset=0;
    while offset<bytes.len() {
        match sink.write(&bytes[offset..]) {
            Ok(0)=>{
                receipt.status=AppendStatus::WriteFailed;
                receipt.error=Some(io::Error::new(io::ErrorKind::WriteZero,"append wrote zero bytes").to_string());
                return receipt;
            },
            Ok(n)=>{offset+=n;receipt.acknowledged_bytes=offset as u64;},
            Err(error) if error.kind()==io::ErrorKind::Interrupted=>continue,
            Err(error)=>{
                receipt.status=AppendStatus::WriteFailed;receipt.error=Some(error.to_string());return receipt;
            },
        }
    }
    if let Err(error)=sink.sync_data() {
        receipt.status=AppendStatus::SyncFailed;receipt.error=Some(error.to_string());
    }
    receipt
}

/// Local append mechanism; callers retain their respective existing gates.
/// This helper grants no action authority. Repeats Interrupted syscalls, never
/// the action. A failed append may already have changed the file. sync_data ACK
/// is not evidence of crash durability or receipt by a human.
pub(crate) fn append_and_sync(path: &Path, bytes: &[u8]) -> AppendReceipt {
    match OpenOptions::new().create(true).append(true).open(path) {
        Ok(mut file)=>write_and_sync(&mut file,path,bytes),
        Err(error)=>AppendReceipt {status:AppendStatus::OpenFailed,expected_bytes:bytes.len() as u64,
            acknowledged_bytes:0,path:path.to_path_buf(),error:Some(error.to_string())},
    }
}

const VOICE_PATH_ENV: &str = "POLARIS_VOICE_ARTIFACT_PATH";
const LEGACY_VOICE_PATH: &str = crate::polaris_path!("her_voice.log");

// Resolution is pure: invalid overrides never reach any file operation.
fn voice_path(override_path: Option<&OsStr>) -> Result<&Path, (&Path, &'static str)> {
    match override_path {
        None => Ok(Path::new(LEGACY_VOICE_PATH)),
        Some(value) => {
            let text = value.to_str().ok_or((Path::new(""), "voice override is not UTF-8"))?;
            let path = Path::new(text);
            if text.is_empty() || !path.is_absolute() {
                return Err((path, "voice override must be a nonempty absolute UTF-8 path"));
            }
            Ok(path)
        }
    }
}

/// Called only after the caller's existing gates; no retry or fallback.
pub(crate) fn append_voice(bytes: &[u8]) -> AppendReceipt {
    let override_path = std::env::var_os(VOICE_PATH_ENV);
    append_voice_at(override_path.as_deref(), bytes)
}

/// Qualification seam. Raw destination configuration confers no action authority.
pub(crate) fn append_voice_at(override_path: Option<&OsStr>, bytes: &[u8]) -> AppendReceipt {
    match voice_path(override_path) {
        Ok(path) => append_and_sync(path, bytes),
        Err((path, error)) => AppendReceipt { status: AppendStatus::OpenFailed,
            expected_bytes: bytes.len() as u64, acknowledged_bytes: 0,
            path: path.to_path_buf(), error: Some(error.to_owned()) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64,Ordering};
    struct Temp(PathBuf);
    impl Temp {
        fn new()->Self {
            static NEXT:AtomicU64=AtomicU64::new(0);
            let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let path=std::env::temp_dir().join(format!("speak-delivery-{}-{stamp}-{}",
                std::process::id(),NEXT.fetch_add(1,Ordering::Relaxed)));
            std::fs::create_dir(&path).unwrap();Self(path)
        }
    }
    impl Drop for Temp { fn drop(&mut self) { let _=std::fs::remove_dir_all(&self.0); } }
    enum Event { Interrupted, Short(usize), Failed, Zero }
    struct Sink { bytes:Vec<u8>,events:VecDeque<Event>,sync_fails:bool,sync_calls:usize }
    impl Sink {
        fn new(events:Vec<Event>,sync_fails:bool)->Self {
            Self {bytes:Vec::new(),events:events.into(),sync_fails,sync_calls:0}
        }
    }
    impl Write for Sink {
        fn write(&mut self,bytes:&[u8])->io::Result<usize> {
            match self.events.pop_front().unwrap_or(Event::Short(bytes.len())) {
                Event::Interrupted=>Err(io::Error::new(io::ErrorKind::Interrupted,"fixture interrupted")),
                Event::Failed=>Err(io::Error::new(io::ErrorKind::Other,"fixture write error")),
                Event::Zero=>Ok(0),
                Event::Short(limit)=>{let n=limit.min(bytes.len());self.bytes.extend_from_slice(&bytes[..n]);Ok(n)},
            }
        }
        fn flush(&mut self)->io::Result<()> {Ok(())}
    }
    impl AppendSink for Sink {
        fn sync_data(&mut self)->io::Result<()> {
            self.sync_calls+=1;
            if self.sync_fails {Err(io::Error::new(io::ErrorKind::Other,"fixture sync error"))} else {Ok(())}
        }
    }
    #[test]
    fn real_append_preserves_prefix() {
        let dir=Temp::new();let path=dir.0.join("voice.log");std::fs::write(&path,b"prior\n").unwrap();
        let receipt=append_and_sync(&path,"c7: речь\n".as_bytes());
        assert_eq!(receipt.status,AppendStatus::AppendedAndSynced);
        assert_eq!(receipt.acknowledged_bytes,receipt.expected_bytes);
        assert_eq!(std::fs::read(&path).unwrap(),"prior\nc7: речь\n".as_bytes());
    }
    #[test]
    fn directory_open_failure_acknowledges_zero() {
        let dir=Temp::new();let receipt=append_and_sync(&dir.0,b"payload");
        assert_eq!(receipt.status,AppendStatus::OpenFailed);assert_eq!(receipt.acknowledged_bytes,0);
        assert!(receipt.error.is_some());assert!(dir.0.is_dir());
    }
    #[test]
    fn partial_write_error_retains_exact_acknowledged_prefix() {
        let mut sink=Sink::new(vec![Event::Short(3),Event::Failed],false);
        let receipt=write_and_sync(&mut sink,Path::new("fixture"),b"abcdef");
        assert_eq!(receipt.status,AppendStatus::WriteFailed);assert_eq!(receipt.acknowledged_bytes,3);
        assert_eq!(receipt.expected_bytes,6);assert_eq!(sink.bytes,b"abc");assert_eq!(sink.sync_calls,0);
    }
    #[test]
    fn write_zero_is_failure_without_retry() {
        let mut sink=Sink::new(vec![Event::Zero],false);
        let receipt=write_and_sync(&mut sink,Path::new("fixture"),b"abcdef");
        assert_eq!(receipt.status,AppendStatus::WriteFailed);assert_eq!(receipt.acknowledged_bytes,0);
        assert_eq!(sink.sync_calls,0);assert!(sink.bytes.is_empty());
    }
    #[test]
    fn interrupted_and_short_writes_complete_once() {
        let mut sink=Sink::new(vec![Event::Interrupted,Event::Short(2),Event::Interrupted,Event::Short(1)],false);
        let receipt=write_and_sync(&mut sink,Path::new("fixture"),b"abcdef");
        assert_eq!(receipt.status,AppendStatus::AppendedAndSynced);assert_eq!(receipt.acknowledged_bytes,6);
        assert_eq!(sink.bytes,b"abcdef");assert_eq!(sink.sync_calls,1);
    }
    #[test]
    fn sync_failure_keeps_acknowledged_bytes() {
        let mut sink=Sink::new(vec![],true);
        let receipt=write_and_sync(&mut sink,Path::new("fixture"),b"abcdef");
        assert_eq!(receipt.status,AppendStatus::SyncFailed);assert_eq!(receipt.acknowledged_bytes,6);
        assert_eq!(sink.bytes,b"abcdef");assert_eq!(sink.sync_calls,1);
    }
    #[test]
    fn receipt_serde_roundtrip() {
        let receipt=AppendReceipt {status:AppendStatus::WriteFailed,expected_bytes:9,acknowledged_bytes:3,
            path:"fixture".into(),error:Some("fixture error".into())};
        assert_eq!(serde_json::from_slice::<AppendReceipt>(&serde_json::to_vec(&receipt).unwrap()).unwrap(),receipt);
    }
    #[test]
    fn success_summary_is_identical_and_failures_are_distinct() {
        let phrase="«своя речь»";let mut receipt=AppendReceipt {status:AppendStatus::AppendedAndSynced,
            expected_bytes:9,acknowledged_bytes:9,path:"secret fixture path".into(),error:Some("platform fixture error".into())};
        assert_eq!(receipt.feedback_summary(phrase).as_bytes(),phrase.as_bytes());
        let mut summaries=std::collections::BTreeSet::new();
        for status in [AppendStatus::OpenFailed,AppendStatus::WriteFailed,AppendStatus::SyncFailed] {
            receipt.status=status;let text=receipt.feedback_summary(phrase);
            assert!(text.starts_with(phrase));assert!(text.contains("acknowledged_bytes=9"));
            assert!(text.contains("expected_bytes=9"));assert!(!text.contains("secret fixture path"));
            assert!(!text.contains("platform fixture error"));summaries.insert(text);
        }
        assert_eq!(summaries.len(),3);
    }
    #[test]
    fn voice_absolute_unicode_appends_prefix() {
        let dir=Temp::new();let path=dir.0.join("голос.log");
        std::fs::write(&path,b"prior\n").unwrap();
        let receipt=append_voice_at(Some(path.as_os_str()),"c3: речь\n".as_bytes());
        assert_eq!(receipt.status,AppendStatus::AppendedAndSynced);
        assert_eq!(receipt.acknowledged_bytes,receipt.expected_bytes);
        assert_eq!(std::fs::read(&path).unwrap(),"prior\nc3: речь\n".as_bytes());
    }
    #[test]
    fn voice_relative_override_rejected_before_io() {
        // The pure resolver rejects before append_and_sync: no cwd mutation or legacy I/O.
        assert!(voice_path(Some(OsStr::new("relative.log"))).is_err());
        let receipt=append_voice_at(Some(OsStr::new("relative.log")),b"payload");
        assert_eq!(receipt.status,AppendStatus::OpenFailed);
        assert_eq!((receipt.expected_bytes,receipt.acknowledged_bytes),(7,0));
        assert_eq!(receipt.path,Path::new("relative.log"));assert!(receipt.error.is_some());
    }
    #[test]
    fn voice_empty_override_rejected_before_io() {
        assert!(voice_path(Some(OsStr::new(""))).is_err());
        let receipt=append_voice_at(Some(OsStr::new("")),b"payload");
        assert_eq!(receipt.status,AppendStatus::OpenFailed);
        assert_eq!((receipt.expected_bytes,receipt.acknowledged_bytes),(7,0));
        assert_eq!(receipt.path,Path::new(""));assert!(receipt.error.is_some());
    }
    #[cfg(unix)]
    #[test]
    fn voice_non_utf8_rejection_remains_serializable() {
        use std::os::unix::ffi::OsStrExt;
        let receipt=append_voice_at(Some(OsStr::from_bytes(b"/tmp/voice-\xff")),b"payload");
        assert_eq!(receipt.status,AppendStatus::OpenFailed);
        assert_eq!((receipt.expected_bytes,receipt.acknowledged_bytes),(7,0));
        assert_eq!(receipt.path,Path::new(""));
        assert_eq!(receipt.error.as_deref(),Some("voice override is not UTF-8"));
        assert_eq!(serde_json::from_slice::<AppendReceipt>(&serde_json::to_vec(&receipt).unwrap()).unwrap(),receipt);
    }
    #[test]
    fn voice_invalid_parent_and_directory_report_open_failed() {
        let dir=Temp::new();
        for path in [dir.0.join("missing/voice.log"),dir.0.clone()] {
            let receipt=append_voice_at(Some(path.as_os_str()),b"payload");
            assert_eq!(receipt.status,AppendStatus::OpenFailed);
            assert_eq!((receipt.expected_bytes,receipt.acknowledged_bytes),(7,0));
            assert!(receipt.error.is_some());
        }
        assert!(!dir.0.join("missing").exists());
    }
    #[test]
    fn voice_absent_override_preserves_legacy_selection_without_io() {
        assert_eq!(voice_path(None).unwrap(),Path::new(crate::polaris_path!("her_voice.log")));
    }
    #[test]
    fn voice_environment_route_and_serde_load_do_not_reappend() {
        // Run qualification with --test-threads=1: the environment is process-global.
        struct Restore(Option<std::ffi::OsString>);
        impl Drop for Restore {
            fn drop(&mut self) {
                match self.0.take() {
                    Some(value)=>std::env::set_var(VOICE_PATH_ENV,value),
                    None=>std::env::remove_var(VOICE_PATH_ENV),
                }
            }
        }
        let _restore=Restore(std::env::var_os(VOICE_PATH_ENV));
        let dir=Temp::new();let path=dir.0.join("environment-голос.log");
        std::env::set_var(VOICE_PATH_ENV,&path);
        let receipt=append_voice(b"once\n");
        assert_eq!(receipt.status,AppendStatus::AppendedAndSynced);
        assert_eq!(receipt.path,path);
        let before=std::fs::read(&path).unwrap();
        assert_eq!(before,b"once\n");
        let loaded:AppendReceipt=serde_json::from_slice(&serde_json::to_vec(&receipt).unwrap()).unwrap();
        assert_eq!(loaded,receipt);assert_eq!(std::fs::read(&path).unwrap(),before);
    }

    #[cfg(unix)]
    #[test]
    fn voice_invalid_overrides_preserve_isolated_legacy_canary() {
        use std::os::unix::ffi::OsStrExt;
        // Qualification requires --test-threads=1: cwd is process-global.
        struct RestoreCwd(PathBuf);
        impl Drop for RestoreCwd {
            fn drop(&mut self) { std::env::set_current_dir(&self.0).unwrap(); }
        }
        let dir=Temp::new();
        let _restore=RestoreCwd(std::env::current_dir().unwrap());
        std::env::set_current_dir(&dir.0).unwrap();
        let legacy=Path::new(LEGACY_VOICE_PATH);
        assert!(!legacy.is_absolute()); // The legacy path is under the relative home, so it stays inside this Temp.
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(legacy,b"legacy-canary\n").unwrap();
        let before=std::fs::read(legacy).unwrap();
        let invalid_absolute=dir.0.join("missing/voice.log");
        let nul_absolute=std::ffi::OsString::from(format!("{}/invalid\0voice",dir.0.display()));
        for value in [OsStr::new("relative.log"),OsStr::new(""),
            invalid_absolute.as_os_str(),OsStr::from_bytes(b"/tmp/voice-\xff"),
            nul_absolute.as_os_str()] {
            let receipt=append_voice_at(Some(value),b"must-not-append\n");
            assert_eq!(receipt.status,AppendStatus::OpenFailed);
            assert_eq!(receipt.acknowledged_bytes,0);
            assert_eq!(receipt.expected_bytes,16);
            assert_eq!(std::fs::read(legacy).unwrap(),before);
            assert!(!Path::new("relative.log").exists());
            assert!(!invalid_absolute.exists());
            let entries:Vec<_>=std::fs::read_dir(&dir.0).unwrap().collect();
            assert_eq!(entries.len(),1,"invalid override created a filesystem artifact");
        }
    }

}
