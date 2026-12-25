# Research notes

## The question

Two agents can share the same code and still end up as different individuals, because each has its own history. Polaris asks what that history consists of, in a system small enough to check completely.

1. **Origin.** Given the birth state and all external inputs, is the trajectory fixed?
2. **Reliance.** Which stored item was a particular decision resting on?
3. **Boundary.** Which part of the state belongs to the agent's history, and which part records the machine it ran on?

## The approach

Many agent evaluations average over runs. Polaris takes one trajectory and makes it inspectable at every step. That suits questions about mechanism and gives up any claim about frequency. The [later studies](../research/README.md) add many births to ask about frequency.

Three choices follow.

- **Recompute, then compare.** The forward calculation finishes before its output meets the archive.
- **Intervene inside a decision.** Memory is changed after perception and before choice, with a sham edit and a byte comparison as controls.
- **Report the failures.** The mismatch between body replays led to the timing result. It is documented in the [body audit](../BODY_AUDIT.md) and was not filtered out.

Deterministic replay, ablation and sham controls are established methods. What this repository offers is their combination on one continuous trajectory, with public inputs for the central calculation. We have not surveyed the literature and make no claim of priority.

## What the evidence supports

| Topic | Supported | Not supported |
|---|---|---|
| Trajectory from birth | The recorded decisions follow from the birth graph and the stated inputs | Prediction in an unseen world. Most agents born into new worlds die early |
| Role of memory | One record was necessary for one decision. In 256 new worlds, agents without a map, harvest dates or memory of poison died far more often | That a policy designed without memory would do as badly |
| Continuity | Graph and body can be advanced together through all 3,092 ticks | A restart of the complete running system |
| Body and environment | Host timing changes an internal drive | That the body changed any decision |
| Real weather | An organ that learns knows more than the calendar when it looks twice a day, and decides how much to think when thinking costs food. See the [ten exams](../research/weather/README.md) | A forecast as good as that of a weather service or of ordinary regression. Anything about the recorded agent, which does not use this organ |
| Architectures | x86-64 and ARM64 agree when external inputs are fixed | Agreement of ordinary, uncontrolled runs |

## Open questions

These are questions, not a schedule. The project has made no commitment to dates.

**How common are necessary memories?** *Answered for this trajectory.* We removed every record at every tick, 18,277 cases in all. The action changed in 11.4% of them, on about half of all ticks. See the [memory map](../research/MEMORY_MAP_RESULT.md).

**Do changed trajectories meet again?** *Partly answered.* Of 1,609 branches continued for 200 ticks, 126 occupied the same nodes for 20 ticks in a row. The median cost was one harvest.

**Would a policy without memory survive as well?** Our comparison removes memory from a policy that expects it. A fair test needs a policy designed to work without it.

**Can planning over future beliefs avoid more poison?** Simple rules with thresholds [did not](../research/POISON_RESULT.md). A plan that values what an inspection will teach was not tried.

**Can the body matter to the choice?** Today the drive ranking is not passed to the route decision. A version that passes it could be compared with the present one under controlled clocks. Without a change in action, the body would remain a passenger.

**What stays the same in another world?** One birth graph run under many environment seeds would separate what comes from the beginning from what comes from circumstance. We have run [new graphs](../research/HUNGRY_WORLD_RESULT.md) and [new environments from tick 2,837](../research/INQUIRY_FIX_RESULT.md), but not this birth graph from tick zero.

**How sensitive is the long run to time?** The CPU comparison covers six ticks. A full trajectory with varied timing has not been measured.

**Will it repeat elsewhere?** Both public experiments and the [exams on real weather](../research/weather/README.md#repeat-an-exam) still need an independent operator on separate hardware. This is the most useful open item and needs no new code.

## Vocabulary

| Term | Meaning here |
|---|---|
| Tick | One step of the model. The body's step is called a cycle |
| Birth graph | The agent and world state at tick zero, including inherited knowledge |
| Life, trajectory | The sequence of 3,092 recorded steps |
| Memory | Stored records that later decisions can read |
| Belief | A probability distribution over which food is poisonous |
| Body | The large native state that runs beside the graph |
| ATP | A number that stands for energy. The agent dies when it runs out |
| Archive | The private historical record used for comparison |

None of these words claims a biological or mental property.
