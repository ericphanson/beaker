use crate::cache_common;
use crate::color_utils::symbols;
use anyhow::Result;
use log::Level;
use once_cell::sync::OnceCell;
use ort::{
    environment::Environment,
    ep::{ExecutionProviderDispatch, CPU},
    logging::LogLevel,
    session::Session,
};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::sync::Arc;

/// The process-wide ONNX Runtime environment. Sessions keep only a weak reference to it, so it is
/// held here for the life of the process.
fn environment() -> Result<&'static Environment> {
    static ENVIRONMENT: OnceCell<Environment> = OnceCell::new();
    ENVIRONMENT.get_or_try_init(|| {
        ort::init()
            .with_name("beaker")
            .with_telemetry(false)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to initialise ONNX Runtime: {e}"))
    })
}

/// Whether this build and machine can run models with CoreML
#[cfg(target_os = "macos")]
pub fn coreml_available() -> bool {
    matches!(
        <ort::ep::CoreML as ort::ep::ExecutionProvider>::is_available(),
        Ok(true)
    )
}
#[cfg(not(target_os = "macos"))]
pub fn coreml_available() -> bool {
    false
}

/// Whether this build was compiled with the `cuda` feature
#[cfg(feature = "cuda")]
pub fn cuda_available() -> bool {
    matches!(
        <ort::ep::CUDA as ort::ep::ExecutionProvider>::is_available(),
        Ok(true)
    )
}
#[cfg(not(feature = "cuda"))]
pub fn cuda_available() -> bool {
    false
}

#[cfg(target_os = "macos")]
fn coreml_provider(cache_dir: Option<&Path>) -> ExecutionProviderDispatch {
    let provider = ort::ep::CoreML::default();
    match cache_dir.and_then(Path::to_str) {
        Some(dir) => provider.with_model_cache_dir(dir).build(),
        None => provider.build(),
    }
}

/// Execution providers for a device, in order of preference. The CPU is always the last resort.
fn execution_providers(
    device: &str,
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))] coreml_cache: Option<&Path>,
) -> (Vec<String>, Vec<ExecutionProviderDispatch>) {
    let mut names = Vec::new();
    let mut providers = Vec::new();
    match device {
        "cpu" => {}
        "coreml" => {
            #[cfg(target_os = "macos")]
            if coreml_available() {
                names.push("CoreMLExecutionProvider".to_string());
                providers.push(coreml_provider(coreml_cache));
            }
            if providers.is_empty() {
                log::warn!("{}CoreML not available, using the CPU", symbols::warning());
            }
        }
        "cuda" => {
            #[cfg(feature = "cuda")]
            if cuda_available() {
                // error_on_failure: a missing CUDA library should be reported, not hidden behind
                // a slow run on the CPU
                names.push("CUDAExecutionProvider".to_string());
                providers.push(ort::ep::CUDA::default().build().error_on_failure());
            }
            if providers.is_empty() {
                log::warn!(
                    "{}CUDA not available (build with `--features cuda`), using the CPU",
                    symbols::warning()
                );
            }
        }
        other => log::warn!(
            "{}Unknown device '{other}', using the CPU",
            symbols::warning()
        ),
    }
    names.push("CPUExecutionProvider".to_string());
    providers.push(CPU::default().build());
    (names, providers)
}

/// Generate stable CoreML cache directory based on model content and ORT version
fn get_stable_coreml_cache_dir(model_bytes: &[u8]) -> Result<std::path::PathBuf> {
    let base_dir = crate::model_access::get_coreml_cache_dir()?;

    // Create MD5 hash of model content using shared function
    let model_hash = cache_common::calculate_md5_bytes(model_bytes);

    // Get ORT version for cache versioning
    let ort_version = env!("CARGO_PKG_VERSION"); // Use beaker version as proxy

    // Create stable cache key: model_hash + ort_version
    let cache_key = format!("{}_{}", &model_hash[..8], ort_version.replace('.', "_"));
    let stable_dir = base_dir.join(cache_key);

    log::debug!(
        "🔑 Generated stable CoreML cache key: {}",
        stable_dir.display()
    );
    Ok(stable_dir)
}

/// Generate a unique CoreML cache directory to avoid conflicts (fallback only)
fn get_unique_coreml_cache_dir() -> Result<std::path::PathBuf> {
    use std::process;
    use std::time::{SystemTime, UNIX_EPOCH};

    let base_dir = crate::model_access::get_coreml_cache_dir()?;
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis();
    let pid = process::id();

    // Create a unique subdirectory using timestamp and process ID
    let unique_dir = base_dir.join(format!("session_{pid}_{timestamp}"));

    log::debug!(
        "🆔 Generated unique CoreML cache directory: {}",
        unique_dir.display()
    );
    Ok(unique_dir)
}

fn log_level_from_ort(level: LogLevel) -> Level {
    match level {
        LogLevel::Verbose => Level::Trace,
        LogLevel::Info => Level::Trace,
        LogLevel::Warning => Level::Debug,
        LogLevel::Error => Level::Info,
        LogLevel::Fatal => Level::Error,
    }
}
fn ort_level_from_log(level: Level) -> LogLevel {
    match level {
        // we skip mapping to info because ONNX's info is so verbose
        // that it is more like debug or trace
        Level::Trace => LogLevel::Verbose,
        Level::Debug => LogLevel::Warning,
        Level::Info => LogLevel::Error,
        Level::Warn => LogLevel::Error,
        Level::Error => LogLevel::Fatal,
    }
}

/// Configuration for creating ONNX sessions
pub struct SessionConfig<'a> {
    pub device: &'a str,
    /// Intra-op thread count; None lets ONNX Runtime use all cores
    pub threads: Option<u16>,
}

/// Model source for loading ONNX models
pub enum ModelSource<'a> {
    EmbeddedBytes(&'a [u8]),
    FilePath(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub model_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    pub model_size_bytes: usize,
    pub description: String,
    pub execution_providers: Vec<String>,
    pub model_checksum: String,
}

/// Device selection result
#[derive(Debug, Clone)]
pub struct DeviceSelection {
    pub device: String,
    #[allow(dead_code)]
    pub reason: String,
}

/// Determine optimal device based on user preference
pub fn determine_optimal_device(requested_device: &str, tool_name: &str) -> DeviceSelection {
    match requested_device {
        "auto" if cuda_available() => DeviceSelection {
            device: "cuda".to_string(),
            reason: "Auto-selected CUDA (available)".to_string(),
        },
        "auto" => match tool_name {
            "detect" => DeviceSelection {
                device: "cpu".to_string(),
                reason: "Multi-detect does not work on CoreML currently".to_string(),
            },
            "quality" => DeviceSelection {
                device: "cpu".to_string(),
                reason: "Quality is faster on CPU than CoreML".to_string(),
            },
            _other_tool if coreml_available() => DeviceSelection {
                device: "coreml".to_string(),
                reason: "Auto-selected CoreML (available)".to_string(),
            },
            _other_tool => DeviceSelection {
                device: "cpu".to_string(),
                reason: "Auto-selected CPU (CoreML not available)".to_string(),
            },
        },
        other => DeviceSelection {
            device: other.to_string(),
            reason: format!("User explicitly chose {other}"),
        },
    }
}

/// Create an ONNX Runtime session with the specified configuration
/// Returns (Session, ModelInfo, CoremlCacheStats) where CoremlCacheStats contain CoreML cache information when CoreML is used
pub fn create_onnx_session(
    model_source: ModelSource,
    config: &SessionConfig,
) -> Result<(
    Session,
    ModelInfo,
    Option<crate::shared_metadata::CoremlCacheStats>,
)> {
    let mut coreml_cache_stats: Option<crate::shared_metadata::CoremlCacheStats> = None;

    // Get model bytes for cache key generation and session creation
    let (bytes, model_info_base) = match model_source {
        ModelSource::EmbeddedBytes(bytes) => {
            let model_checksum = cache_common::calculate_md5_bytes(bytes);
            let model_info = ModelInfo {
                model_source: "Embedded".to_string(),
                model_path: None,
                model_size_bytes: bytes.len(),
                description: "Embedded model bytes".to_string(),
                execution_providers: vec![], // Will be populated later
                model_checksum,
            };
            (bytes.to_vec(), model_info)
        }
        ModelSource::FilePath(path) => {
            let bytes = fs::read(&path)?;
            let model_checksum = cache_common::calculate_md5_bytes(&bytes);
            let model_info = ModelInfo {
                model_source: "File".to_string(),
                model_path: Some(path.clone()),
                model_size_bytes: bytes.len(),
                description: format!("Model loaded from: {path}"),
                execution_providers: vec![], // Will be populated later
                model_checksum,
            };
            (bytes, model_info)
        }
    };

    // Set up stable CoreML cache directory if using CoreML
    let coreml_cache_dir = if config.device == "coreml" {
        match get_stable_coreml_cache_dir(&bytes) {
            Ok(cache_dir) => {
                // Create the cache directory if it doesn't exist
                if let Err(e) = std::fs::create_dir_all(&cache_dir) {
                    let colored_error: String =
                        crate::color_utils::colors::error_level(&e.to_string());
                    log::warn!(
                        "{}Failed to create CoreML cache directory: {colored_error}",
                        symbols::warning()
                    );
                    None
                } else {
                    // Check if cache already exists - this determines cache hit/miss
                    let cache_hit = cache_dir.is_dir()
                        && std::fs::read_dir(&cache_dir)
                            .map(|mut dir| dir.next().is_some())
                            .unwrap_or(false);

                    if cache_hit {
                        log::debug!("♻️  Reusing existing CoreML cache: {}", cache_dir.display());
                    } else {
                        log::debug!("🆕 Creating new CoreML cache: {}", cache_dir.display());
                    }

                    // Collect CoreML cache statistics (single traversal) - only when CoreML is used
                    let mut coreml_stats = crate::shared_metadata::CoremlCacheStats {
                        cache_hit: Some(cache_hit),
                        ..Default::default()
                    };

                    if let Ok(base_coreml_cache) = crate::model_access::get_coreml_cache_dir() {
                        if let Ok((count, size_mb)) =
                            crate::shared_metadata::get_cache_info(&base_coreml_cache)
                        {
                            coreml_stats.cache_count = Some(count);
                            coreml_stats.cache_size_mb = Some(size_mb);
                        }
                    }

                    // Set CoreML cache stats
                    coreml_cache_stats = Some(coreml_stats);

                    Some(cache_dir)
                }
            }
            Err(e) => {
                let colored_error: String = crate::color_utils::colors::error_level(&e.to_string());
                log::warn!(
                    "{}Failed to get CoreML cache directory: {colored_error}",
                    symbols::warning()
                );
                None
            }
        }
    } else {
        None
    };

    let (ep_names, mut execution_providers) =
        execution_providers(config.device, coreml_cache_dir.as_deref());

    // Choose the ORT log level based on what is enabled for us
    let ort_log_level = [
        Level::Trace,
        Level::Debug,
        Level::Info,
        Level::Warn,
        Level::Error,
    ]
    .into_iter()
    .find(|&lvl| log::log_enabled!(lvl))
    .map(ort_level_from_log)
    .unwrap_or(LogLevel::Fatal);

    let mut build_session_with_retry = |bytes: &[u8]| -> Result<Session> {
        for retry_count in 0..=3 {
            let mut builder = Session::builder(environment()?)
                .map_err(|e| anyhow::anyhow!("Failed to create session builder: {}", e))?;
            if let Some(threads) = config.threads {
                builder = builder
                    .with_intra_threads(threads.into())
                    .map_err(|e| anyhow::anyhow!("Failed to set intra-op threads: {}", e))?;
            }
            let result = builder
                .with_logger(Arc::new(|level, _: &str, _: &str, _: &str, msg: &str| {
                    // we will just relog to our standard logger with `log!`
                    // after choosing the appropriate log level
                    let log_level = log_level_from_ort(level);
                    log::log!(log_level, "[onnx] {msg}")
                }))
                .map_err(|e| anyhow::anyhow!("Failed to set logger: {}", e))?
                .with_log_level(ort_log_level)
                .map_err(|e| anyhow::anyhow!("Failed to set log level: {}", e))?
                .with_execution_providers(execution_providers.clone())
                .map_err(|e| anyhow::anyhow!("Failed to set execution providers: {}", e))?
                .commit_from_memory(bytes);

            match result {
                Ok(session) => return Ok(session),
                Err(e) => {
                    let error_msg = e.to_string();

                    // Check if this is a CoreML cache conflict and we can retry
                    if error_msg.contains("item with the same name already exists")
                        && error_msg.contains("compiled_model.mlmodelc")
                        && retry_count < 3
                    {
                        log::warn!("🔄 CoreML cache conflict detected, switching to unique cache directory (attempt {}/3)", retry_count + 1);
                        log::warn!("   Error: {error_msg}");

                        // Generate a new unique cache directory for this retry
                        match get_unique_coreml_cache_dir() {
                            Ok(unique_cache_dir) => {
                                log::debug!(
                                    "🔄 Using unique cache directory: {}",
                                    unique_cache_dir.display()
                                );

                                // Create the unique cache directory
                                if let Err(e) = std::fs::create_dir_all(&unique_cache_dir) {
                                    log::warn!(
                                        "{}Failed to create unique cache directory: {e}",
                                        symbols::warning()
                                    );
                                    return Err(anyhow::anyhow!(
                                        "Failed to create unique cache directory: {e}"
                                    ));
                                }

                                execution_providers = self::execution_providers(
                                    config.device,
                                    Some(&unique_cache_dir),
                                )
                                .1;

                                continue; // Retry the operation with new cache directory
                            }
                            Err(e) => {
                                log::warn!(
                                    "{}Failed to generate unique cache directory: {e}",
                                    symbols::warning()
                                );
                                return Err(anyhow::anyhow!(
                                    "Failed to generate unique cache directory: {e}"
                                ));
                            }
                        }
                    }

                    // If not a retryable error or max retries reached
                    return Err(anyhow::anyhow!("Failed to load model from memory: {}", e));
                }
            }
        }
        unreachable!("Loop should have returned before this point")
    };

    let session = build_session_with_retry(&bytes)?;

    // Update model info with execution providers
    let mut model_info = model_info_base;
    model_info.execution_providers = ep_names;

    // Log execution provider information
    log::debug!(
        "{} Execution providers registered: {}",
        crate::color_utils::symbols::system_setup(),
        model_info.execution_providers.join(" -> ")
    );

    Ok((session, model_info, coreml_cache_stats))
}
