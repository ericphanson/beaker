//! The joints of the birds in the examples. They were made in the folder of the examples with
//! `cargo run --profile fast -p beaker --example joints -- joints.onnx --short *.webp > joints.json`.

use std::collections::BTreeMap;
use std::path::Path;

use beaker::collage::joints::{Joints, Mark};
use beaker::collage::Point;

/// The birds of each photo, with a position, `seen` and `sure` of each joint.
type All = BTreeMap<String, Vec<[[f32; 4]; Joints::COUNT]>>;

/// The joints of a bird in an example, in pixels of the photo.
pub fn of(path: &Path, bird: usize) -> Option<Joints> {
    let text = include_str!("../../examples/joints.json");
    let all: All = serde_json::from_str(text).expect("the file is part of beaker");
    let marks = all.get(path.file_name()?.to_str()?)?.get(bird)?;
    let marks = marks.map(|[x, y, seen, sure]| Mark {
        at: Point::new(x, y),
        seen,
        sure,
    });
    Some(Joints::from_marks(marks))
}

#[cfg(test)]
mod tests {
    use super::super::{all_birds, list};

    #[test]
    fn each_bird_of_the_examples_has_its_own_joints() {
        let mut count = 0;
        for (example, birds) in list().iter().zip(all_birds()) {
            for (k, bird) in birds.iter().enumerate() {
                let joints = super::of(example.file.as_ref(), k).unwrap();
                let area = bird.body.bbox;
                let [across, down] = [area.x2 - area.x1, area.y2 - area.y1].map(|side| 0.1 * side);
                for mark in [joints.bill, joints.neck, joints.tail_base, joints.tail] {
                    assert!((area.x1 - across..area.x2 + across).contains(&mark.at.x));
                    assert!((area.y1 - down..area.y2 + down).contains(&mark.at.y));
                }
                count += 1;
            }
        }
        assert_eq!(count, 31);
    }
}
