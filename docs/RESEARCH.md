# Research notes

## The question

Two agents can share the same code and still end up as different individuals, because each has its own history. Polaris asks what that history consists of, in a system small enough to check completely.

1. **Origin.** Given the birth state and all external inputs, is the trajectory fixed?
2. **Reliance.** Which stored item was a particular decision resting on?
3. **Boundary.** Which part of the state belongs to the agent's history, and which part records the machine it ran on?

## The approach

Many agent evaluations average over runs. Polaris takes one trajectory and makes it inspectable at every step. That suits questions about mechanism and gives up any claim about frequency.

Three choices follow.

- **Recompute, then compare.** The forward calculation finishes before its output meets the archive.
- **Intervene inside a decision.** Memory is changed after perception and before choice, with a sham edit and a byte comparison as controls.
- **Report the failures.** The mismatch between body replays led to the timing result. It is documented in the [body audit](../BODY_AUDIT.md) and was not filtered out.

Deterministic replay, ablation and sham controls are established methods. What this repository offers is their combination on one continuous trajectory, with public inputs for the central calculation. We have not surveyed the literature and make no claim of priority.

## What the evidence supports

| Topic | Supported | Not supported |
|---|---|---|
| Trajectory from birth | The recorded decisions follow from the birth graph and the stated inputs | Prediction in an unseen world |
| Role of memory | One record was necessary for one decision | That memory in general improves survival |
| Continuity | Graph and body can be advanced together through all 3,092 ticks | A restart of the complete running system |
| Body and environment | Host timing changes an internal drive | That the body changed any decision |
| Architectures | x86-64 and ARM64 agree when external inputs are fixed | Agreement of ordinary, uncontrolled runs |

## Open questions

These are questions, not a schedule. The project has made no commitment to dates.

**How common are necessary memories?** Node 9 is a single case chosen by the researchers. A survey would remove each record at each tick and count changed decisions. The count should include every case, with the selection rule fixed in advance.

**Do changed trajectories meet again?** The altered branch stopped after one tick. Continuing it under the same environment stream would show whether the difference fades, persists or grows. This would also be the first evidence about whether the lost memory was useful.

**Can the body matter to the choice?** Today the drive ranking is not passed to the route decision. A version that passes it could be compared with the present one under controlled clocks. Without a change in action, the body would remain a passenger.

**What stays the same in another world?** One birth graph run under many environment seeds would separate what comes from the beginning from what comes from circumstance.

**How sensitive is the long run to time?** The CPU comparison covers six ticks. A full trajectory with varied timing has not been measured.

**Will it repeat elsewhere?** Both public experiments still need an independent operator on separate hardware. This is the most useful open item and needs no new code.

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
