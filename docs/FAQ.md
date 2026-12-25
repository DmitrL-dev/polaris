# FAQ

### Is this only deterministic replay?

The birth forecast is a deterministic calculation, and that is the point. A replay log would feed past actions back in. Here the actions are computed, and the past is used only for comparison afterwards. The [inputs](REPRODUCIBILITY.md#a-life-from-birth) are listed in full.

### Is it surprising that removing a table entry changes a table-based decision?

Not by itself. The value lies in the controls: the same saved state, a sham edit, a byte comparison and an identical outside world. It establishes what one real decision depended on. A later survey of all records found such dependence on about half of all ticks, and a simple table rule predicts 90% of the outcomes. See the [memory map](../research/MEMORY_MAP_RESULT.md).

### Does 2,505 bytes contain the whole life?

No. The world specification, the external schedule and the seed metadata are needed too. The program itself also matters: the policy is in the code.

### Did you fit the model to the known history?

The history was known while the forward model was being written, so this is a retrospective check. Two earlier versions diverged at ticks 433 and 2,858 because external protocol steps were missing. The [forecast report](../FORECAST.md#checks-against-the-archive) describes both.

### Does the agent learn?

It updates a map, food records and a probability of poison using rules written by hand. There is no gradient training in the route choice. A separate organ does learn from experience. It sat [ten exams on real weather](../research/weather/README.md) and is not connected to the recorded agent.

### Does the agent live well?

This one did, until the end. The recording stops 116 ticks before the agent dies when the run is continued, and most agents born into new worlds die early. See the [studies](../research/README.md).

### Does it use a language model?

Neither public experiment does, and neither do the exams on real weather. The crate contains optional modules that can talk to external models. They are outside both experiments.

### Is Polaris conscious or alive?

The project makes no such claim, and nothing here tests it. *Life*, *birth* and *body* are working names. Some module names in the code are more poetic than the science; read them as labels.

### Why is part of the evidence private?

The archive, body and observations are withheld by the owner. We therefore separate [public checks from private ones](REPRODUCIBILITY.md#claims). Treat the private results as reported by the project until they can be examined independently.

### Does the same result on two architectures mean the system is deterministic?

Only under fixed external inputs. Ordinary runs read clocks and process IDs and depend on hash map order, so their bodies differ. See [where determinism ends](ARCHITECTURE.md#where-determinism-ends).

### Can I run it on macOS or Windows?

The launchers are documented and tested for Linux x86-64. The graph calculation has been reproduced on macOS ARM64 by the project. Of the [exams on real weather](../research/weather/README.md#repeat-an-exam), 1 to 7 gave the same rows on both systems. Windows has not been tested.

### Is it open source?

The source is available under [MITNC-1.0](../LICENSE), which excludes certain parties and carries that exclusion into derivative work. That is why we say *source-available*. The license text is authoritative.
