//! Beaker: Bird detection and analysis toolkit
//!
//! This library provides unified infrastructure for AI-powered bird image analysis,
//! including head detection and background removal capabilities.

pub mod blur_detection;
pub mod cache_common;
pub mod cli;
pub mod color_utils;
pub mod commands;
pub mod config;
pub mod cutout;
pub mod cutout_postprocessing;
pub mod cutout_preprocessing;
pub mod cutout_processing;
pub mod detection;
pub mod detection_obj;
pub mod detector;
pub mod geometry;
pub mod image_input;
pub mod mask_encoding;
pub mod model_access;
pub mod model_processing;
pub mod models;
pub mod onnx_session;
pub mod output_manager;
pub mod outputs;
pub mod overlay;
pub mod photo;
pub mod pipeline;
pub mod progress;
pub mod quality;
pub mod quality_processing;
pub mod quality_types;
pub mod quality_visualization;
pub mod report;
pub mod rfdetr;
pub mod series;
pub mod session;
pub mod shared_metadata;
pub mod sharpness;
