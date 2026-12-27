//! One way to ask a model, whether it answers at once or, as in a browser, only after the page did other things.
//!
//! What asks a model is an `async` function. Native models answer at once, so there `now` makes an ordinary
//! function of it, and nobody needs a runtime for futures.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    use anyhow::Result;
    use ndarray::{Array2, Array4, ArrayD};

    use crate::session::Model;

    impl Model {
        /// `infer`, for code that has to wait for the answer in a browser.
        pub async fn ask(
            &self,
            input: Array4<f32>,
            facts: Option<Array2<f32>>,
        ) -> Result<Vec<ArrayD<f32>>> {
            self.infer(input, facts)
        }
    }

    /// The result of a future that never waits.
    pub fn now<T>(future: impl Future<Output = T>) -> T {
        match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(result) => result,
            Poll::Pending => unreachable!("only models in a browser answer later"),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::now;
