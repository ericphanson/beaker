//! The same flight for both measurements. A few birds start far from the others.
use beaker_collage::geometry::Dice;
use beaker_world::flock::{Flock, Input};
use std::sync::Mutex;

static FLIGHT: Mutex<Option<Flock>> = Mutex::new(None);

#[no_mangle]
pub extern "C" fn gather(n: u32) {
    let mut dice = Dice::new(n.into());
    let mut flock = Flock::new(1, [0.; 3]);
    for i in 0..n {
        let x = if i < 4 { 140. } else { -25. };
        flock.add(
            i,
            [x + 9. * dice.bell(), 6. * dice.bell(), 3. * dice.bell()],
            [1., 0., 0.],
        );
    }
    *FLIGHT.lock().unwrap() = Some(flock);
}

#[no_mangle]
pub extern "C" fn fly() {
    let mut flight = FLIGHT.lock().unwrap();
    let flock = flight.as_mut().unwrap();
    let input = match flock.step {
        0 => Input::Avoid {
            center: [-12., 0., 0.],
            radius: 4.,
        },
        140 => Input::Dive {
            from: [-16., 0., 15.],
            to: [16., 0., -15.],
            steps: 40,
        },
        240 => Input::Shape {
            outline: vec![[0., 0., 14.], [14., 0., 0.], [0., 0., -14.], [-14., 0., 0.]],
            steps: 270,
        },
        60 | 520 => {
            let mut dice = Dice::new((flock.birds.len() as u64) << 32 | u64::from(flock.step));
            Input::Go([(); 3].map(|_| dice.between(-10., 10.)))
        }
        _ => return flock.step(&[]),
    };
    flock.step(&[(flock.step, input)]);
}

#[no_mangle]
pub extern "C" fn check_flock() -> u64 {
    let flight = FLIGHT.lock().unwrap();
    let mut sum = 0xcbf2_9ce4_8422_2325u64;
    for b in &flight.as_ref().unwrap().birds {
        for v in
            b.at.into_iter()
                .chain(b.velocity)
                .chain(b.up)
                .chain([b.phase])
        {
            sum = (sum ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3);
        }
    }
    sum
}
