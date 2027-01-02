# Documentation

**You want to use beaker.** Start with the [README](../README.md) for the command line, or the [README of the GUI](../beaker-gui/README.md). `beaker help COMMAND` lists all options of a command. [`guide/`](guide/) has the details:

| Page | Contents |
|---|---|
| [reference.md](guide/reference.md) | File formats, names of output files, photo editors, settings of collages, exit status, devices, and your own models |
| [json.md](guide/json.md) | Every field of the JSON output, plans for animations, recipes with `jq`, and how to use beaker from Python |
| [website.md](guide/website.md) | How to put an animation on your website |

**You want to know how well it works.** [`models/`](../models/README.md) describes what the models can do and how we trained them. [`evaluation/`](../evaluation/README.md) has our tests of the rules around them, and all measurements of speed.

**You want to change the code.** [AGENTS.md](../AGENTS.md) explains the setup, the workflow and what matters to us. [`development/`](development/) describes how the code works now:

| Page | Contents |
|---|---|
| [architecture.md](development/architecture.md) | The packages and modules, the design principles, and how models run natively. Read this one first |
| [collage.md](development/collage.md) | How collages are arranged, drawn and printed, and how to add a layout or a background |
| [animation.md](development/animation.md) | How a cutout of a bird gets joints and moves |
| [scenes.md](development/scenes.md) | How several birds move through a landscape |
| [world.md](development/world.md) | The simulation of birds that react, how to test its rules, and how to play a failed game again |
| [gui.md](development/gui.md) | The GUI: how data flows, how to add a view, widgets, design, and the web worker |
| [web.md](development/web.md) | The website: how it is built, loads, runs the models, and is published |
| [writing.md](development/writing.md) | The style of everything that people read. Read it before you write documentation, messages or comments |
| [retrospectives/](development/retrospectives/README.md) | What we learned about working on beaker, and why some of our rules exist |
