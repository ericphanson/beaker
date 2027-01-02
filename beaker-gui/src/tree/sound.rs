//! The audio clock runs at the same rate at every game speed and stops on pause.
use std::cell::OnceCell;

use beaker_tree::{dice, Reason, Trait, World};
use playback::{Output, Track};

include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tree/sounds/files.rs"));

#[derive(Default)]
pub(super) struct Sound {
    call: Option<(usize, Track)>,
    music: Option<Track>,
    output: OnceCell<Option<Output>>,
    paused: bool,
    next_bird: usize,
    next_call: f64,
    next_music: f64,
}

fn recording(world: &World, cast: &[Trait], i: usize) -> Option<&'static [u8]> {
    let bird = world.birds.get(i)?;
    let t = cast.get(i)?;
    if bird.seat.is_none() || bird.reason == Reason::Sleep || t.night != world.dark() {
        return None;
    }
    CALLS
        .iter()
        .find(|(latin, _)| *latin == t.latin)
        .map(|c| c.1)
}

impl Sound {
    pub(super) fn update(
        &mut self,
        world: &World,
        cast: &[Trait],
        running: bool,
        calls: bool,
        music: bool,
    ) {
        if !calls && !music {
            if self.output.get().is_some() {
                *self = Self::default();
            }
            return;
        }
        if !running {
            if !self.paused {
                if let Some(Some(output)) = self.output.get() {
                    output.pause(true);
                    self.paused = true;
                }
            }
            return;
        }
        // A missing audio device shouldn't prevent playing the game, or cause a retry every frame.
        let Some(output) = self.output.get_or_init(playback::open) else {
            return;
        };
        let now = output.seconds();
        let was_calling = self.call.is_some();
        if !calls {
            self.call = None;
            self.next_call = now;
        } else if let Some((i, track)) = &self.call {
            if track.ended() || recording(world, cast, *i).is_none() {
                self.call = None;
                self.next_call = now + 5. + f64::from(dice(world.seed, world.frame, 1) % 7);
            }
        } else if now >= self.next_call {
            // Rotate through the cast so a frequent visitor doesn't drown out the others.
            for i in (self.next_bird..cast.len()).chain(0..self.next_bird) {
                if let Some(bytes) = recording(world, cast, i) {
                    self.next_bird = (i + 1) % cast.len();
                    self.call = output.play(bytes, 0.65).map(|track| (i, track));
                    self.next_call = now + 5.;
                    break;
                }
            }
        }

        let level = if self.call.is_some() { 0.12 } else { 0.32 };
        if !music {
            self.music = None;
            self.next_music = now;
        } else if let Some(track) = &self.music {
            if track.ended() {
                self.music = None;
                self.next_music = now + 75. + f64::from(dice(world.seed, world.frame, 2) % 46);
            } else if was_calling != self.call.is_some() {
                track.fade(level);
            }
        } else if now >= self.next_music {
            self.music = output.play(SHORE, level);
            self.next_music = now + 75.;
        }
        if self.paused {
            output.pause(false);
            self.paused = false;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod playback {
    use maudio::{
        data_source::sources::decoder::{Borrowed, Decoder, DecoderBuilder},
        engine::Engine,
        sound::Sound,
    };
    use std::{cell::Cell, time::Instant};

    pub(super) struct Output {
        pub(super) engine: Engine,
        // The engine's clock stops when its last sound is dropped, even between calls.
        pub(super) elapsed: Cell<f64>,
        pub(super) started: Cell<Option<Instant>>,
    }

    pub(super) struct Track {
        sound: Sound,
        // The sound borrows the decoder. Drop the sound first.
        _decoder: Decoder<f32, Borrowed<'static>>,
    }

    pub(super) fn open() -> Option<Output> {
        Some(Output {
            engine: Engine::new().ok()?,
            elapsed: Cell::new(0.),
            started: Cell::new(Some(Instant::now())),
        })
    }

    impl Output {
        pub(super) fn seconds(&self) -> f64 {
            self.elapsed.get()
                + self
                    .started
                    .get()
                    .map_or(0., |start| start.elapsed().as_secs_f64())
        }

        pub(super) fn pause(&self, paused: bool) {
            if paused {
                self.elapsed.set(self.seconds());
                self.started.set(None);
                let _ = self.engine.stop();
            } else {
                self.started.set(Some(Instant::now()));
                let _ = self.engine.start();
            }
        }

        pub(super) fn play(&self, bytes: &'static [u8], level: f32) -> Option<Track> {
            let decoder = DecoderBuilder::new_f32().from_memory(bytes).ok()?;
            let sound = self.engine.new_sound_from_source(&decoder).ok()?;
            sound.set_fade_mili(level, level, 0);
            sound.play_sound().ok()?;
            Some(Track {
                sound,
                _decoder: decoder,
            })
        }
    }

    impl Track {
        pub(super) fn ended(&self) -> bool {
            self.sound.ended()
        }

        pub(super) fn fade(&self, level: f32) {
            self.sound.set_fade_mili(-1., level, 450);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod playback {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = beaker, js_name = treeAudio)]
        fn tree_audio() -> Option<Audio>;
        type Audio;
        #[wasm_bindgen(method)]
        fn seconds(this: &Audio) -> f64;
        #[wasm_bindgen(method)]
        fn pause(this: &Audio, paused: bool);
        #[wasm_bindgen(method)]
        fn play(this: &Audio, bytes: &[u8], level: f32) -> Option<Source>;
        #[wasm_bindgen(method)]
        fn close(this: &Audio);

        type Source;
        #[wasm_bindgen(method)]
        fn ended(this: &Source) -> bool;
        #[wasm_bindgen(method)]
        fn fade(this: &Source, level: f32);
        #[wasm_bindgen(method)]
        fn stop(this: &Source);
    }

    pub(super) struct Output(Audio);
    pub(super) struct Track(Source);

    pub(super) fn open() -> Option<Output> {
        tree_audio().map(Output)
    }

    impl Output {
        pub(super) fn seconds(&self) -> f64 {
            self.0.seconds()
        }
        pub(super) fn pause(&self, paused: bool) {
            self.0.pause(paused);
        }
        pub(super) fn play(&self, bytes: &[u8], level: f32) -> Option<Track> {
            self.0.play(bytes, level).map(Track)
        }
    }

    impl Track {
        pub(super) fn ended(&self) -> bool {
            self.0.ended()
        }
        pub(super) fn fade(&self, level: f32) {
            self.0.fade(level);
        }
    }

    impl Drop for Track {
        fn drop(&mut self) {
            self.0.stop();
        }
    }

    impl Drop for Output {
        fn drop(&mut self) {
            self.0.close();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use maudio::{audio::sample_rate::SampleRate, engine::engine_builder::EngineBuilder};

    fn cast() -> Vec<Trait> {
        serde_json::from_str(include_str!("../../tree/cast.json")).unwrap()
    }

    fn offline() -> Output {
        Output {
            engine: EngineBuilder::new()
                .no_device(2, SampleRate::Sr44100)
                .build()
                .unwrap(),
            started: Default::default(),
            elapsed: Default::default(),
        }
    }

    #[test]
    fn only_a_seated_awake_bird_can_call_in_its_own_voice() {
        let mut cast = cast();
        let mut world = World::new(1, &cast);
        for &(name, bytes) in CALLS {
            let i = cast.iter().position(|t| t.latin == name).unwrap();
            world.frame = if cast[i].night {
                beaker_tree::DAY * 3 / 4
            } else {
                0
            };
            assert!(recording(&world, &cast, i).is_none());
            world.birds[i].seat = Some(0);
            assert_eq!(recording(&world, &cast, i), Some(bytes));
            world.birds[i].reason = Reason::Sleep;
            assert!(recording(&world, &cast, i).is_none());
            world.birds[i].reason = Reason::Feed;
            cast[i].night = !cast[i].night;
            assert!(recording(&world, &cast, i).is_none());
            cast[i].night = !cast[i].night;
            cast[i].latin.clear();
            assert!(recording(&world, &cast, i).is_none());
        }
    }

    #[test]
    fn every_clip_plays_without_a_sound_card() {
        for bytes in CALLS.iter().map(|c| c.1).chain([SHORE]) {
            let output = offline();
            let track = output.play(bytes, 0.5).unwrap();
            let mut reader = output.engine.try_acquire_reader().unwrap();
            let mut samples = [0.; 4096];
            assert!((0..44).any(|_| {
                reader.read_pcm_frames_into(&mut samples).unwrap();
                samples.iter().any(|v| v.abs() > 0.0001)
            }));
            assert!(!track.ended());
        }
    }

    #[test]
    fn music_leaves_a_long_rest_after_it_ends() {
        let cast = cast();
        let world = World::new(1, &cast);
        let output = offline();
        let mut reader = output.engine.try_acquire_reader().unwrap();
        let mut sound = Sound {
            output: OnceCell::from(Some(output)),
            ..Sound::default()
        };
        let mut second = vec![0.; 2 * 44100];
        let mut advance = |seconds| {
            for _ in 0..seconds {
                reader.read_pcm_frames_into(&mut second).unwrap();
            }
            let output = sound.output.get().unwrap().as_ref().unwrap();
            output.elapsed.set(output.seconds() + f64::from(seconds));
            sound.update(&world, &cast, true, false, true);
            sound.music.is_some()
        };
        assert!(advance(0));
        assert!(!advance(60));
        assert!(!advance(60));
        assert!(advance(65));
    }

    #[test]
    fn a_departure_stops_the_call_and_leaves_a_gap_before_the_next_one() {
        let cast = cast();
        let mut world = World::new(1, &cast);
        for bird in &mut world.birds {
            bird.seat = Some(0);
        }
        let mut sound = Sound::default();
        sound.update(&world, &cast, false, true, true);
        assert!(sound.output.get().is_none());
        assert!(sound.output.set(Some(offline())).is_ok());
        sound.update(&world, &cast, true, true, true);
        let first = sound.call.as_ref().unwrap().0;
        world.birds[first].seat = None;
        sound.update(&world, &cast, true, true, true);
        assert!(sound.call.is_none());
        sound.update(&world, &cast, true, true, true);
        assert!(sound.call.is_none());
        let output = sound.output.get().unwrap().as_ref().unwrap();
        output.elapsed.set(20.);
        sound.update(&world, &cast, true, true, false);
        assert_ne!(sound.call.as_ref().unwrap().0, first);
        assert!(sound.music.is_none());
        sound.update(&world, &cast, true, false, false);
        assert!(sound.call.is_none());
        assert!(sound.output.get().is_none());
    }
}
