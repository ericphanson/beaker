//! Compares the outputs of the same model on different devices.

use ndarray::ArrayD;

type Answer = Vec<ArrayD<f32>>;

/// Whether two answers are the same but for rounding.
pub fn agree(ours: &Answer, theirs: &Answer) -> bool {
    let shapes = |answer: &Answer| -> Vec<Vec<usize>> {
        let shapes = answer.iter().map(|output| output.shape().to_vec());
        shapes.collect()
    };
    if shapes(ours) != shapes(theirs) {
        return false;
    }
    match (&ours[..], &theirs[..]) {
        ([_, _, _, _, habitat], [_, _, _, _, their_habitat]) => {
            // A detector: each box has a row in the first four outputs. The rows may come in another order. The fifth
            // output is the habitat, with one row for the photo.
            let rows = |answer: &Answer| -> Vec<Vec<Vec<f32>>> {
                let rows = |output: &ArrayD<f32>| {
                    let rows = output.rows().into_iter().map(|row| row.to_vec());
                    rows.collect()
                };
                answer.iter().take(4).map(rows).collect()
            };
            // Not so if something is not a number
            let near = |a: &[f32], b: &[f32], most: f32| {
                a.iter().zip(b).all(|(a, b)| (a - b).abs() <= most)
            };
            let same = |a: &[Vec<Vec<f32>>], j: usize, b: &[Vec<Vec<f32>>], k: usize| {
                near(&a[0][j], &b[0][k], 0.01)
                    && near(&a[1][j], &b[1][k], 0.5)
                    // If each value of a pixel changes by at most 1 of 255, the directions of the boxes that count change by up
                    // to 0.13
                    && near(&a[2][j], &b[2][k], 0.2)
                    // For small boxes such as eyes, the pose changes by up to 0.14 if the box moves by a pixel. Errors in the
                    // shaders changed at least one row of the test image by 0.32 or more.
                    && near(&a[3][j], &b[3][k], 0.2)
            };
            // Before the sigmoid: a confidence of 0.38. By default, beaker reports nothing below that.
            let count = |row: &[f32]| row.iter().any(|&sure| sure > -0.49 || sure.is_nan());
            let (ours, theirs) = (rows(ours), rows(theirs));
            let all_in = |a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]| {
                (0..a[1].len())
                    .filter(|&j| count(&a[1][j]))
                    .all(|j| (0..b[1].len()).any(|k| same(a, j, b, k)))
            };
            let mut habitats = habitat.iter().zip(their_habitat);
            habitats.all(|(a, b)| (a - b).abs() <= 0.05)
                && theirs[1].iter().any(|row| count(row))
                && all_in(&ours, &theirs)
                && all_in(&theirs, &ours)
        }
        // A mask, or a probability for each species
        _ => ours.iter().zip(theirs).all(|(ours, theirs)| {
            let apart: f32 = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).sum();
            // Not so if something is not a number
            apart <= 0.05 * theirs.iter().map(|value| value.abs()).sum::<f32>()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr1, arr2, Array3};

    #[test]
    fn answers_agree_only_if_each_value_is_in_its_place() {
        let answer = |values: &[f32]| vec![arr1(values).into_dyn()];
        let theirs = answer(&[0.0, 0.05, 0.95]);
        assert!(agree(&answer(&[0.01, 0.04, 0.95]), &theirs));
        for wrong in [&[0.95, 0.05, 0.0][..], &[0.0, 0.05, f32::NAN], &[0.0, 0.05]] {
            assert!(!agree(&answer(wrong), &theirs), "{wrong:?}");
        }
        assert!(!agree(&vec![], &theirs));
    }

    #[test]
    fn a_detector_may_list_its_boxes_in_another_order() {
        // Two boxes, and one that is none
        let answer = |order: [usize; 3], [moved, turned, pose, habitat]: [f32; 4]| -> Answer {
            let boxes = [[0.2 + moved, 0.3], [0.7, 0.6], [0.9, 0.9]];
            let sure = [[3.0, -4.0], [-5.0, 1.0], [-6.0, -6.0]];
            let ways = [[1.0, 0.0], [turned, 1.0], [0.0, 1.0]];
            let poses = [[0.9, 0.1], [0.2 + pose, 0.8 - pose], [0.5, 0.5]];
            let sorted = |rows: [[f32; 2]; 3]| {
                Array3::from_shape_fn((1, 3, 2), |(_, k, c)| rows[order[k]][c]).into_dyn()
            };
            let habitat = arr2(&[[0.7 - habitat, 0.3 + habitat]]).into_dyn();
            Vec::from([boxes, sure, ways, poses].map(sorted))
                .into_iter()
                .chain([habitat])
                .collect()
        };
        let same = [0.0; 4];
        let theirs = answer([0, 1, 2], same);
        assert!(agree(
            &answer([1, 0, 2], [0.001, 0.01, 0.01, 0.01]),
            &theirs
        ));
        assert!(agree(&answer([1, 0, 2], [0.0, 0.0, 0.15, 0.0]), &theirs));
        for wrong in [
            [0.05, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.25, 0.0],
            [0.0, 0.0, 0.0, 0.2],
            [0.0, 0.0, 0.0, f32::NAN],
        ] {
            assert!(!agree(&answer([1, 0, 2], wrong), &theirs), "{wrong:?}");
        }
        assert!(!agree(&answer([0, 0, 2], same), &theirs));
        assert!(!agree(&theirs, &answer([0, 0, 2], same)), "one too many");
        let mut broken = theirs.clone();
        broken[1][[0, 2, 0]] = f32::NAN;
        assert!(!agree(&broken, &theirs));
        let nothing = answer([2, 2, 2], same);
        assert!(!agree(&nothing, &nothing), "that would prove nothing");
    }
}
