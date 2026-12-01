// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The connection to an engine's native gRPC or HTTP server: endpoints,
//! the gRPC channel pool, `Struct` <-> JSON conversion and gRPC status mapping.

use std::num::NonZeroUsize;
use std::time::Duration;

mod endpoint;
mod json;
mod pool;
mod status;

#[cfg(feature = "tonic-v14")]
pub mod v14 {
    use tonic_v14 as tonic;

    pub use super::status::status_to_dynamo_v14 as status_to_dynamo;
    pub use super::status::{
        is_broken_stream_v14 as is_broken_stream,
        stream_status_to_dynamo_v14 as stream_status_to_dynamo,
    };

    // Keep connection policy identical across Tonic versions.
    include!("transport/pool.rs");
}

pub use endpoint::{GrpcEndpoint, HttpEndpoint};
pub use json::{json_to_struct, struct_to_json};
#[cfg(feature = "tonic-v14")]
pub use json::{json_to_struct_v14, struct_to_json_v14};
pub use pool::{
    DEFAULT_MAX_GRPC_MESSAGE_SIZE, GrpcChannelPool, format_error_chain, startup_deadline,
};
pub use status::{
    cancelled, is_broken_stream, protocol_error, status_to_dynamo, stream_status_to_dynamo,
};

const DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS: u64 = 30;
const DEFAULT_GRPC_CONNECTIONS: NonZeroUsize = NonZeroUsize::new(32).unwrap();
const DEFAULT_GRPC_RETRY_INTERVAL_SECS: u64 = 1;
const DEFAULT_GRPC_STARTUP_DEADLINE_SECS: u64 = 1800;

#[derive(Clone, Copy, Debug)]
pub struct GrpcTransportConfig {
    pub connections: NonZeroUsize,
    pub connect_attempt_timeout: Duration,
    pub retry_interval: Duration,
    pub startup_deadline: Duration,
}

impl Default for GrpcTransportConfig {
    fn default() -> Self {
        Self {
            connections: DEFAULT_GRPC_CONNECTIONS,
            connect_attempt_timeout: Duration::from_secs(DEFAULT_GRPC_CONNECT_ATTEMPT_TIMEOUT_SECS),
            retry_interval: Duration::from_secs(DEFAULT_GRPC_RETRY_INTERVAL_SECS),
            startup_deadline: Duration::from_secs(DEFAULT_GRPC_STARTUP_DEADLINE_SECS),
        }
    }
}

#[cfg(test)]
mod tests;
