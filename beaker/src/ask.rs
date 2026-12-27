//! Lets the same code run a model natively, where the call blocks, and in a browser, where the result is a promise.
//!
//! Functions that run a model are written once, as `async` functions. Native models never wait, so `now` turns such a
//! function into an ordinary one, and native callers need no async runtime.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use anyhow::Result;
    use ndarray::{Array2, Array4, ArrayD};

    use crate::session::Model;

    impl Model {
        /// `infer` under the name that `session_web` uses, where the caller has to wait for the result.
        pub async fn ask(
            &self,
            input: Array4<f32>,
            facts: Option<Array2<f32>>,
        ) -> Result<Vec<ArrayD<f32>>> {
            self.infer(input, facts)
        }
    }

    /// Runs a future that never waits.
    pub fn now<T>(future: impl Future<Output = T>) -> T {
        match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(result) => result,
            Poll::Pending => unreachable!("native models do not wait"),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::now;
