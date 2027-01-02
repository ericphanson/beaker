//! Print a puzzle, or compare the check numbers with WebAssembly.
#![allow(clippy::disallowed_types, reason = "measuring the speed needs a clock")]

mod sample;
use sample::game;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let number = |s: &str| {
        s.parse::<u64>().unwrap_or_else(|_| {
            eprintln!("Expected a nonnegative integer, got {s}");
            std::process::exit(1)
        })
    };
    match args.as_slice() {
        [cmd, first, count] if cmd == "measure" => {
            let (start, count) = (number(first), number(count));
            let (mut few, mut same, mut needed) = (0, 0, 0);
            let mut max = std::time::Duration::ZERO;
            for seed in start..start + count {
                let (mut p, _, _) = game(seed, 5);
                let places = [None; 5];
                let solutions = p.solutions(&places, 4).len();
                few += u64::from((1..=3).contains(&solutions));
                needed += u64::from((0..p.wishes.len()).all(|i| {
                    let mut fewer = p.clone();
                    fewer.wishes.remove(i);
                    fewer.solutions(&places, solutions + 1).len() > solutions
                }));
                p.wishes.retain(|w| w.other().is_none());
                same += u64::from(p.solutions(&places, solutions + 1).len() == solutions);
                let begin = std::time::Instant::now();
                let check = sample::check(seed);
                max = max.max(begin.elapsed());
                println!("{seed} {check:016x}");
            }
            eprintln!("{few}/{count} with 1 to 3 solutions, {same} unchanged without neighbors, {needed} need every wish. Ten birds took at most {max:?}.");
        }
        [s] => {
            let seed = number(s);
            let n = [3, 5, 10][(seed % 3) as usize];
            let (p, plant, names) = game(seed, n);
            println!(
                "{} · {n} birds · {:?} · seed {seed}",
                plant.name(),
                p.difficulty()
            );
            println!("Neighbors sit on consecutive perches, from left to right.");
            for (i, s) in p.places.iter().enumerate() {
                println!(
                    "{:2}  across {:4.0}  height {:4.0}  room {:3.0}",
                    i + 1,
                    s.at.x,
                    900. - s.at.y,
                    s.room
                );
            }
            for (i, w) in p.wishes.iter().enumerate() {
                let other = w.other().map_or("", |b| names[b]);
                println!(
                    "{:2}. {}: {}",
                    i + 1,
                    names[w.bird],
                    w.reason(other).text.unwrap()
                );
            }
            println!("\nHints");
            let mut places = vec![None; n];
            while let Some(h) = p.hint(&places) {
                let proof = h
                    .wishes
                    .iter()
                    .map(|i| (i + 1).to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let why = if proof.is_empty() {
                    "last perch".into()
                } else {
                    format!("from {proof}")
                };
                println!("{} on {} ({why})", names[h.bird], h.place + 1);
                places[h.bird] = Some(h.place);
            }
            let mut order = vec![""; n];
            for (i, pos) in p.solutions(&vec![None; n], 1)[0].iter().enumerate() {
                order[*pos] = names[i];
            }
            println!("\nLeft to right\n{}", order.join(" · "));
        }
        _ => eprintln!("Usage: pecking SEED | measure START COUNT"),
    }
}
