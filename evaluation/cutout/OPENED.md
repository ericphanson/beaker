# Sealed parts opened

After the freeze (commit 3efa9bf) and before the opening, one thing changed in `score.py`: the test of colours
leaves out a photo whose bird is thinner than the soft edge drawn on it, so that nothing reaches half opacity.
Beaker saves nothing there. That is 1 photo of sealed-1, and none of dev.

| Part | Date | Commit | Question | Result |
|---|---|---|---|---|
