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
        ([_, _, _, scene @ ..], [_, _, _, their_scene @ ..]) => {
            // A detector: each box has a row in the first three outputs, and in the fourth if the model predicts poses.
            // The rows may come in another order. The fifth output is the habitat, with one row for the photo.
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
                    && near(&a[2][j], &b[2][k], 0.1)
                    // For small boxes such as eyes, the pose changes by up to 0.14 if the box moves by a pixel. Errors in the
                    // shaders changed at least one row of the test image by 0.32 or more.
                    && (a.len() < 4 || near(&a[3][j], &b[3][k], 0.2))
            };
            // Before the sigmoid: a confidence of 0.23. Beaker reports nothing below 0.25.
            let count = |row: &[f32]| row.iter().any(|&sure| sure > -1.2 || sure.is_nan());
            let (ours, theirs) = (rows(ours), rows(theirs));
            let all_in = |a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]| {
                (0..a[1].len())
                    .filter(|&j| count(&a[1][j]))
                    .all(|j| (0..b[1].len()).any(|k| same(a, j, b, k)))
            };
            let same_habitat = match (scene, their_scene) {
                ([_, a], [_, b]) => a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 0.05),
                _ => true,
            };
            same_habitat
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
    use ndarray::{arr1, Array2, Array3};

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
        let rows = |order: [usize; 3], moved: f32, turned: f32| -> Answer {
            let boxes = [[0.2 + moved, 0.3], [0.7, 0.6], [0.9, 0.9]];
            let sure = [[3.0, -4.0], [-5.0, 1.0], [-6.0, -6.0]];
            let ways = [[1.0, 0.0], [turned, 1.0], [0.0, 1.0]];
            let sorted = |rows: [[f32; 2]; 3]| {
                Array3::from_shape_fn((1, 3, 2), |(_, k, c)| rows[order[k]][c]).into_dyn()
            };
            vec![sorted(boxes), sorted(sure), sorted(ways)]
        };
        let theirs = rows([0, 1, 2], 0.0, 0.0);
        assert!(agree(&rows([1, 0, 2], 0.001, 0.01), &theirs));
        assert!(!agree(&rows([1, 0, 2], 0.05, 0.0), &theirs));
        assert!(!agree(&rows([0, 1, 2], 0.0, 0.5), &theirs));
        assert!(!agree(&rows([0, 0, 2], 0.0, 0.0), &theirs));
        assert!(!agree(&theirs, &rows([0, 0, 2], 0.0, 0.0)), "one too many");
        let mut broken = rows([0, 1, 2], 0.0, 0.0);
        broken[1][[0, 2, 0]] = f32::NAN;
        assert!(!agree(&broken, &theirs));
        // With a pose for each box, and a habitat
        let scene = |order: [usize; 3], pose: f32, habitat: f32| -> Answer {
            let poses = [[0.9, 0.1], [pose, 1.0 - pose], [0.5, 0.5]];
            let poses = Array3::from_shape_fn((1, 3, 2), |(_, k, c)| poses[order[k]][c]);
            let habitat = Array2::from_shape_fn((1, 2), |(_, c)| [habitat, 1.0 - habitat][c]);
            let mut answer = rows(order, 0.0, 0.0);
            answer.extend([poses.into_dyn(), habitat.into_dyn()]);
            answer
        };
        let known = scene([0, 1, 2], 0.2, 0.7);
        assert!(agree(&scene([1, 0, 2], 0.21, 0.69), &known));
        assert!(agree(&scene([1, 0, 2], 0.35, 0.7), &known));
        assert!(!agree(&scene([1, 0, 2], 0.45, 0.7), &known));
        assert!(!agree(&scene([1, 0, 2], 0.2, 0.5), &known));
        assert!(!agree(&scene([1, 0, 2], 0.2, f32::NAN), &known));
        let nothing = rows([2, 2, 2], 0.0, 0.0);
        assert!(!agree(&nothing, &nothing), "that would prove nothing");
    }
}
