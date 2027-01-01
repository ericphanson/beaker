//! The joints of the birds in the examples, so that they can move without the detector. They were made in the folder of the
//! examples with `cargo run --profile fast -p beaker --example joints -- joints.onnx --short *.webp > joints.json`.

use std::collections::BTreeMap;

use beaker::collage::joints::{Joints, Mark};
use beaker::collage::Point;
use beaker::record::Record;

/// The birds of each photo, with a position, `seen` and `sure` of each joint.
type All = BTreeMap<String, Vec<[[f32; 4]; Joints::COUNT]>>;

pub fn add(records: &mut [Record]) {
    let text = include_str!("../../examples/joints.json");
    let all: All = serde_json::from_str(text).expect("the file is part of beaker");
    for record in records {
        let known = all.get(&record.photo).into_iter().flatten();
        for (bird, marks) in record.birds.iter_mut().flatten().zip(known) {
            let marks = marks.map(|[x, y, seen, sure]| Mark {
                at: Point::new(x, y),
                seen,
                sure,
            });
            bird.joints = Some(Joints::from_marks(marks));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn each_bird_of_the_examples_has_its_own_joints() {
        let records = super::super::results().records;
        let birds = records
            .iter()
            .flat_map(|record| record.birds.iter().flatten());
        let mut count = 0;
        for bird in birds {
            let (joints, area) = (bird.joints.unwrap(), bird.body.bbox);
            let [across, down] = [area.x2 - area.x1, area.y2 - area.y1].map(|side| 0.1 * side);
            for mark in [joints.bill, joints.neck, joints.tail_base, joints.tail] {
                assert!((area.x1 - across..area.x2 + across).contains(&mark.at.x));
                assert!((area.y1 - down..area.y2 + down).contains(&mark.at.y));
            }
            count += 1;
        }
        assert_eq!(count, 31);
    }
}
