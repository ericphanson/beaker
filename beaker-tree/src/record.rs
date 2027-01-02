//! File, undo, remembered flights and films share the same playback clock.
use super::*;

pub const SAVE_VERSION: u32 = 5;

#[derive(Serialize, Deserialize)]
pub struct Record {
    pub version: u32,
    pub seed: u32,
    pub frame: u32,
    pub record: Vec<(u32, Input)>,
    // Both coordinates matter. The player can make another gesture while
    // still paused on the exact tick at which an older tree was imported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy: Option<(u32, usize)>,
    // The second handover may coincide with the first if v2 was skipped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abilities_at: Option<(u32, usize)>,
    // The dry summer applies only to weather after this handover.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub later_at: Option<(u32, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morning: Option<Morning>,
    // Health starts with an edit, so only its position in the log matters.
    #[serde(default)]
    pub health_from: usize,
}

impl Record {
    pub fn start(&self, cast: &[Trait]) -> Option<World> {
        let now = Some((self.frame, self.record.len()));
        let (legacy, abilities_at, later_at) =
            match (self.version, self.legacy, self.abilities_at, self.later_at) {
                (1, None, None, None) => (now, now, now),
                (2, a, None, None) => (a, now, now),
                (3, a, b, None) => (a, b, now),
                (4 | SAVE_VERSION, a, b, c) => (a, b, c),
                _ => return None,
            };
        // Absent boundaries precede the start of the record. A player can
        // skip versions, so several changes may have the same coordinates.
        if legacy > abilities_at || abilities_at > later_at {
            return None;
        }
        if self.frame > LAST
            || self.record.len() > LIMIT
            || self.record.last().is_some_and(|e| e.0 > self.frame)
            || self.record.windows(2).any(|p| p[0].0 > p[1].0)
        {
            return None;
        }
        let dawn = self.morning.map(|m| (m.frame, m.edits));
        for (at, count) in [legacy, abilities_at, later_at, dawn].into_iter().flatten() {
            let (before, after) = self.record.split_at_checked(count)?;
            if at > self.frame
                || before.last().is_some_and(|e| e.0 > at)
                || after.first().is_some_and(|e| e.0 < at)
            {
                return None;
            }
        }
        if self.health_from > self.record.len() || (self.version < 5 && self.health_from != 0) {
            return None;
        }
        let mut world = World::start(self.seed, cast, legacy, abilities_at, later_at);
        world.health_from = if self.version < 5 {
            self.record.len()
        } else {
            self.health_from
        };
        Some(world)
    }

    pub fn replay(&self, cast: &[Trait]) -> Option<World> {
        let mut world = self.start(cast)?;
        self.play_to(&mut world, cast, self.frame)?;
        Some(world)
    }

    // For a film, consume the whole prefix once, then one frame at a time.
    pub fn play_to(&self, world: &mut World, cast: &[Trait], end: u32) -> Option<()> {
        if end > self.frame {
            return None;
        }
        let n = self.record.partition_point(|(at, _)| *at <= end);
        world.play(cast, &self.record[..n], end)?;
        world.morning = self.morning.filter(|m| m.frame <= end);
        Some(())
    }
}

impl World {
    pub fn save(&self) -> Record {
        let clip = |(at, n): (u32, usize)| (at.min(self.frame), n.min(self.record.len()));
        Record {
            version: SAVE_VERSION,
            morning: self.morning,
            health_from: self.health_from.min(self.record.len()),
            seed: self.seed,
            frame: self.frame,
            record: self.record.clone(),
            legacy: self.legacy.map(clip),
            abilities_at: self.abilities_at.map(clip),
            later_at: self.later_at.map(clip),
        }
    }

    pub fn replay(seed: u32, cast: &[Trait], record: &[(u32, Input)], end: u32) -> Option<Self> {
        let mut world = Self::new(seed, cast);
        world.play(cast, record, end)?;
        Some(world)
    }

    pub fn rewind(&self, cast: &[Trait], count: usize, end: u32) -> Option<Self> {
        // Undo before the switch starts a new timeline at the earlier tick.
        let clip = |(at, n): (u32, usize)| (at.min(end), n.min(count));
        let mut world = Self::start(
            self.seed,
            cast,
            self.legacy.map(clip),
            self.abilities_at.map(clip),
            self.later_at.map(clip),
        );
        world.health_from = self.health_from.min(count);
        world.play(cast, self.record.get(..count)?, end)?;
        world.morning = self.morning.filter(|m| m.frame <= end && m.edits <= count);
        Some(world)
    }

    pub fn play(&mut self, cast: &[Trait], edits: &[(u32, Input)], end: u32) -> Option<()> {
        if end > LAST || edits.len() > LIMIT || end < self.frame {
            return None;
        }
        // A plate on the very tick of a handover may precede its last edits.
        // Keep those edits under the rules they were originally made with.
        let reached = |&when: &(u32, usize)| when <= (end, edits.len());
        if let Some((at, count)) = self.legacy.filter(|p| self.legacy() && reached(p)) {
            self.segment(cast, edits.get(..count)?, at)?;
            self.old_rules = false;
        }
        if let Some((at, count)) = self
            .abilities_at
            .filter(|p| self.before_abilities && reached(p))
        {
            self.segment(cast, edits.get(..count)?, at)?;
            self.before_abilities = false;
        }
        if let Some((at, count)) = self.later_at.filter(|p| self.before_v4 && reached(p)) {
            self.segment(cast, edits.get(..count)?, at)?;
            self.before_v4 = false;
        }
        self.segment(cast, edits, end)
    }

    fn segment(&mut self, cast: &[Trait], edits: &[(u32, Input)], end: u32) -> Option<()> {
        for &(at, input) in edits.get(self.record.len()..)? {
            if at < self.frame || at > end {
                return None;
            }
            self.advance(at - self.frame, cast);
            if !self.apply(input, cast) {
                return None;
            }
        }
        self.advance(end - self.frame, cast);
        (self.frame == end).then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn old_tree() -> Record {
        let dig = Input {
            tool: Tool::Dig,
            site: CENTER - 4,
            x: 0,
            y: 0,
            at: 1000,
        };
        Record {
            version: 1,
            seed: 2,
            frame: PULSE * 3,
            record: vec![(PULSE, dig), (PULSE * 3, dig)],
            legacy: None,
            abilities_at: None,
            later_at: None,
            morning: None,
            health_from: 0,
        }
    }

    #[test]
    fn old_and_new_edits_share_one_tick_in_film_and_undo() {
        let old = old_tree();
        let mut world = old.replay(&[]).unwrap();
        let imported = world.clone();
        assert!(!world.legacy());
        let raise = Input {
            tool: Tool::Raise,
            ..old.record[0].1
        };
        assert!(world.apply(raise, &[]));
        world.advance(DAY, &[]);
        let file: Record =
            serde_json::from_slice(&serde_json::to_vec(&world.save()).unwrap()).unwrap();
        assert_eq!(file.replay(&[]).unwrap(), world);
        assert_eq!(world.rewind(&[], 2, old.frame).unwrap(), imported);
        let earlier = world.rewind(&[], 1, PULSE).unwrap();
        assert_eq!(earlier.save().legacy, Some((PULSE, 1)));
        assert_eq!(earlier.save().replay(&[]).unwrap(), earlier);

        let mut film = file.start(&[]).unwrap();
        file.play_to(&mut film, &[], old.frame - 1).unwrap();
        assert!(film.legacy());
        file.play_to(&mut film, &[], old.frame).unwrap();
        assert!(!film.legacy());
        assert_eq!(film.record, world.record);
        file.play_to(&mut film, &[], file.frame).unwrap();
        assert_eq!(film, world);
    }

    #[test]
    fn a_plate_can_start_before_both_handovers_on_one_tick() {
        let mut v2 = old_tree();
        v2.version = 2;
        let at = v2.frame;
        v2.legacy = Some((at, 2));
        let raise = Input {
            tool: Tool::Raise,
            ..v2.record[0].1
        };
        v2.record.push((at, raise));
        let mut tree = v2.replay(&[]).unwrap();
        assert!(tree.abilities());
        assert!(tree.apply(raise, &[]));
        tree.advance(PULSE, &[]);
        let file = tree.save();
        assert_eq!(file.legacy, Some((at, 2)));
        assert_eq!(file.abilities_at, Some((at, 3)));
        assert_eq!(file.replay(&[]).unwrap(), tree);

        // The camera catches a visit at the start of this tick. Two imports
        // and three changes by the player then happen before time resumes.
        let mut view = file.start(&[]).unwrap();
        for (n, v1, v3) in [(1, true, false), (2, false, false), (3, false, true)] {
            view.play(&[], &file.record[..n], at).unwrap();
            assert_eq!((view.legacy(), view.abilities()), (v1, v3));
            let undo = tree.rewind(&[], n, at).unwrap();
            assert!(undo.abilities());
            assert_eq!(undo.sites, view.sites);
            assert_eq!(undo, undo.save().replay(&[]).unwrap());
        }
        file.play_to(&mut view, &[], tree.frame).unwrap();
        assert_eq!(view, tree);
    }

    #[test]
    fn importing_during_summer_preserves_today_and_the_previous_summers() {
        let mut file = old_tree();
        file.version = 3;
        file.frame = YEAR * 6 + DAY * 2 + PULSE;
        let mut before = file.start(&[]).unwrap();
        before.segment(&[], &file.record, file.frame).unwrap();
        let mut resumed = file.replay(&[]).unwrap();
        assert_eq!(resumed.weather, before.weather);
        assert_eq!(resumed.water, before.water);
        assert_eq!(resumed.sites, before.sites);
        assert_eq!(resumed.forecast(51), before.forecast(51));
        resumed.advance(YEAR, &[]);
        assert_eq!(resumed.weather, Weather::Drought);
        resumed.advance(DAY, &[]);
        assert_eq!(resumed.weather, Weather::Drought);
        assert_eq!(resumed.save().replay(&[]).unwrap(), resumed);
    }

    #[test]
    fn four_rules_can_share_the_same_tick() {
        let mut v3 = old_tree();
        let at = v3.frame;
        let raise = Input {
            tool: Tool::Raise,
            ..v3.record[0].1
        };
        v3.version = 3;
        v3.legacy = Some((at, 2));
        v3.abilities_at = Some((at, 3));
        v3.record.extend([(at, raise), (at, raise)]);
        let mut world = v3.replay(&[]).unwrap();
        assert!(world.later());
        assert!(world.apply(v3.record[0].1, &[]));
        world.advance(DAY, &[]);
        let file = world.save();
        assert_eq!(file.later_at, Some((at, 4)));
        assert_eq!(file.replay(&[]).unwrap(), world);

        let mut film = file.start(&[]).unwrap();
        for n in 1..=5 {
            film.play(&[], &file.record[..n], at).unwrap();
            assert_eq!(
                (film.legacy(), film.abilities(), film.later()),
                (n < 2, n >= 3, n >= 4)
            );
            let undo = world.rewind(&[], n, at).unwrap();
            assert_eq!(undo.sites, film.sites);
            assert!(undo.later());
            assert_eq!(undo.save().later_at, Some((at, n.min(4))));
            assert_eq!(undo.save().replay(&[]).unwrap(), undo);
        }
        file.play_to(&mut film, &[], world.frame).unwrap();
        assert_eq!(film, world);
    }

    #[test]
    fn a_tree_from_each_version_resumes_under_current_rules() {
        for version in 1..=SAVE_VERSION {
            let mut old = old_tree();
            old.version = version;
            let world = old.replay(&[]).unwrap();
            let at = (old.frame, old.record.len());
            let file = world.save();
            assert_eq!(file.legacy, (version < 2).then_some(at));
            assert_eq!(file.abilities_at, (version < 3).then_some(at));
            assert_eq!(file.later_at, (version < 4).then_some(at));
            assert!(world.later());
            assert_eq!(file.replay(&[]).unwrap(), world);
            let mut film = file.start(&[]).unwrap();
            file.play_to(&mut film, &[], old.frame - 1).unwrap();
            assert_eq!(film.later(), version >= 4);
            file.play_to(&mut film, &[], old.frame).unwrap();
            assert_eq!(film, world);
        }
    }

    #[test]
    fn third_handover_is_validated_even_in_older_files() {
        let mut file = old_tree();
        file.later_at = Some((file.frame, 2));
        for v in 1..4 {
            file.version = v;
            assert!(file.replay(&[]).is_none());
        }
        file.version = SAVE_VERSION;
        file.abilities_at = Some((file.frame, 2));
        for bad in [
            None,
            Some((file.frame - 1, 1)),
            Some((file.frame, 1)),
            Some((file.frame + 1, 2)),
            Some((file.frame, 3)),
        ] {
            file.later_at = bad;
            assert!(file.replay(&[]).is_none());
        }
        file.abilities_at = None;
        file.later_at = Some((file.frame, 0));
        assert!(file.replay(&[]).is_none());
    }

    #[test]
    fn a_second_handover_must_be_in_order_and_in_bounds() {
        let mut file = old_tree();
        file.version = 2;
        let plain = file.replay(&[]).unwrap().save();
        assert_eq!(plain.legacy, None);
        assert_eq!(plain.abilities_at, Some((file.frame, 2)));
        file.version = SAVE_VERSION;
        file.later_at = Some((file.frame, file.record.len()));
        file.legacy = Some((file.frame, 2));
        for later in [
            None,
            Some((file.frame - 1, 1)),
            Some((file.frame, 1)),
            Some((file.frame + 1, 2)),
            Some((file.frame, 3)),
        ] {
            file.abilities_at = later;
            assert!(file.replay(&[]).is_none());
        }
    }

    #[test]
    fn a_change_of_rules_must_fall_between_the_specified_edits() {
        let mut file = old_tree();
        file.version = SAVE_VERSION;
        file.later_at = Some((file.frame, file.record.len()));
        file.abilities_at = Some((file.frame, file.record.len()));
        for boundary in [
            (0, 1),
            (file.frame, 0),
            (file.frame + 1, 2),
            (file.frame, usize::MAX),
        ] {
            file.legacy = Some(boundary);
            assert!(file.replay(&[]).is_none());
        }
        file.version += 1;
        file.legacy = None;
        assert!(file.replay(&[]).is_none());
    }
}
