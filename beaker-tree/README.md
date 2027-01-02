# The Great Tree

The player grows a tree and shapes its shore. A branch can shelter a nest, block a flight or cast shade over a pool. Birds visit, find food and raise families according to their traits.

`World::new(seed, cast)` starts with a trunk and a few branches. Pass the same ordered slice of bird traits to every call. The host chooses how much time to advance. `advance` runs the next event every two seconds of simulated time, even when the host skips frames.

Use `check` to quote the cost of an edit before `apply` spends sap. Save the result of `save` together with the cast. Use `Record::replay` to load it, or `rewind` to undo an edit. Two edits can share a frame, so the record tracks both the frame and the edit count when the rules change.

`scene` describes what a player can see and touch. `picture` returns positions, layers and motion cues for the host to render. The simulation requires no pictures, files, clock, window or browser.

Run `cargo test -p beaker-tree` for the rules and replay tests. They use fictional birds. Run `cargo test --profile fast -p beaker-tree trial::gifts -- --ignored --nocapture` to compare identical games with and without each ability.

A storm, a drought or time away cannot end a game. Cutting the last living branch starts a six-day decline. Grow a branch from the trunk to recover. At the end, the clock and edits stop. The host can still offer undo, a saved record or a new tree. A version 5 record remembers how many edits predate this rule. Loading an older game leaves its history intact.

Happiness is a score out of 100 for each visitor you have met. Start at 50 and add the signed values for food, access, nesting and quiet. At 65 the bird is happy. The field book sorts by lowest score first. Its advice uses the same routes as the bird's map. Scores describe the current habitat and add no hidden penalty to a save.
