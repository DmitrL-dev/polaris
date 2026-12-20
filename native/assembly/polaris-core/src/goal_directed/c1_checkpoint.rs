//! Declared Hippocampus values on the retained original slot. Source candidate.
//! No lifecycle execution, RNG draw, serde/default repair or continuation permit.
//! The explicit depth refusal bounds recursive walkers; native stack/RSS still
//! require qualification. No goal is truncated to fit this representation.
use super::{Episode, Goal, GoalStatus, Hippocampus, Hypothesis, HypothesisAction,
    HypothesisStatus, Outcome};
use std::mem::size_of;

const LIMIT: usize = 200_000_000;
const MAX_GOAL_DEPTH: usize = 64;
const MAGIC: &[u8; 8] = b"C1HIP001";
type Result<T> = std::result::Result<T, C1HippocampusFault>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1HippocampusFault {
    Platform, Cycle, Owner, GoalDepth, Overflow, Grant, Allocation, Capacity, Image, Values,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct C1HippocampusNeeds {
    pub(crate) heap_request: usize,
    pub(crate) image_bytes: usize,
}

pub(crate) struct C1HippocampusCheckpoint {
    owner: *const Hippocampus,
    saved: Hippocampus,
    heap_request: usize,
}
pub(crate) struct C1StagedHippocampus<'a> {
    baseline: &'a C1HippocampusCheckpoint,
    values: Hippocampus,
}
pub(crate) struct C1BoundHippocampusRestore<'a> {
    baseline: &'a C1HippocampusCheckpoint,
    target: &'a mut Hippocampus,
    values: Hippocampus,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).filter(|&n| n <= LIMIT).ok_or(C1HippocampusFault::Overflow)
}
fn allocation<T>(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<T>()).filter(|&n| n <= LIMIT).ok_or(C1HippocampusFault::Overflow)
}
fn platform() -> Result<()> {
    if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
        return Err(C1HippocampusFault::Platform);
    }
    Ok(())
}
fn depth(value: usize) -> Result<()> {
    if value == 0 || value > MAX_GOAL_DEPTH { return Err(C1HippocampusFault::GoalDepth); }
    Ok(())
}

enum Mode<'a> { Count, Write(&'a mut [u8]), Compare(&'a [u8]) }
struct Wire<'a> { mode: Mode<'a>, position: usize }
impl Wire<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let end = add(self.position, bytes.len())?;
        match &mut self.mode {
            Mode::Count => {},
            Mode::Write(out) => out.get_mut(self.position..end)
                .ok_or(C1HippocampusFault::Image)?.copy_from_slice(bytes),
            Mode::Compare(input) => {
                if input.get(self.position..end) != Some(bytes) { return Err(C1HippocampusFault::Image); }
            },
        }
        self.position = end;
        Ok(())
    }
    fn word(&mut self, value: usize) -> Result<()> {
        self.put(&u64::try_from(value).map_err(|_| C1HippocampusFault::Overflow)?.to_le_bytes())
    }
    fn number(&mut self, value: f32) -> Result<()> { self.put(&value.to_bits().to_le_bytes()) }
    fn shape(&mut self, length: usize, capacity: usize) -> Result<()> {
        self.word(length)?; self.word(capacity)
    }
    fn string(&mut self, value: &String) -> Result<()> {
        self.shape(value.len(), value.capacity())?; self.put(value.as_bytes())
    }
    fn optional_word(&mut self, value: &Option<usize>) -> Result<()> {
        match value {
            None => self.put(&[0]),
            Some(value) => { self.put(&[1])?; self.word(*value) },
        }
    }
    fn numbers(&mut self, values: &Vec<f32>) -> Result<()> {
        self.shape(values.len(), values.capacity())?;
        for value in values { self.number(*value)?; }
        Ok(())
    }
    fn finish(self) -> Result<usize> {
        let length = match self.mode {
            Mode::Count => self.position, Mode::Write(out) => out.len(), Mode::Compare(input) => input.len(),
        };
        if self.position != length { return Err(C1HippocampusFault::Image); }
        Ok(length)
    }
}

fn encode_episode(value: &Episode, out: &mut Wire<'_>) -> Result<()> {
    let Episode { cycle, context, action, outcome, lesson } = value;
    out.word(*cycle)?; out.string(context)?; out.string(action)?;
    out.put(&[match outcome { Outcome::Success => 0, Outcome::Failure => 1,
        Outcome::Partial => 2, Outcome::Neutral => 3 }])?;
    out.string(lesson)
}
fn encode_goals(values: &Vec<Goal>, level: usize, out: &mut Wire<'_>) -> Result<()> {
    out.shape(values.len(), values.capacity())?;
    for value in values {
        depth(level)?;
        let Goal { description, priority, subgoals, status, created_cycle, achieved_cycle } = value;
        out.string(description)?; out.number(*priority)?;
        encode_goals(subgoals, level + 1, out)?;
        out.put(&[match status { GoalStatus::Active => 0, GoalStatus::Achieved => 1,
            GoalStatus::Abandoned => 2, GoalStatus::Blocked => 3 }])?;
        out.word(*created_cycle)?; out.optional_word(achieved_cycle)?;
    }
    Ok(())
}
fn encode_action(value: &HypothesisAction, out: &mut Wire<'_>) -> Result<()> {
    match value {
        HypothesisAction::BoostLearningRate(x) => { out.put(&[0])?; out.number(*x) },
        HypothesisAction::ReduceLearningRate(x) => { out.put(&[1])?; out.number(*x) },
        HypothesisAction::ResetGateBias => out.put(&[2]),
        HypothesisAction::AdjustMyelinThreshold(x) => { out.put(&[3])?; out.number(*x) },
        HypothesisAction::PruneDirection(x) => { out.put(&[4])?; out.word(*x) },
        HypothesisAction::IncreaseExploration => out.put(&[5]),
        HypothesisAction::FocusKnowledge(x) => { out.put(&[6])?; out.string(x) },
    }
}
fn encode_hypothesis(value: &Hypothesis, out: &mut Wire<'_>) -> Result<()> {
    let Hypothesis { statement, modification, baseline_score, baseline_myelin,
        test_duration, cycles_elapsed, accumulated_score, created_cycle, status } = value;
    out.string(statement)?; encode_action(modification, out)?;
    out.number(*baseline_score)?; out.number(*baseline_myelin)?;
    out.word(*test_duration)?; out.word(*cycles_elapsed)?;
    out.number(*accumulated_score)?; out.word(*created_cycle)?;
    out.put(&[match status { HypothesisStatus::Testing => 0, HypothesisStatus::Confirmed => 1,
        HypothesisStatus::Rejected => 2, HypothesisStatus::Inconclusive => 3 }])
}
fn encode(source: &Hippocampus, mode: Mode<'_>) -> Result<usize> {
    platform()?;
    let Hippocampus { episodes, max_episodes, goals, max_goals, active_hypothesis,
        hypothesis_history, max_hypothesis_history, pain_streak, pain_threshold,
        recent_scores, max_recent_scores, recent_myelins, max_recent_myelins,
        myelin_stagnation_count, hypothesis_cooldown, last_hypothesis_cycle,
        cognitive_openness, consecutive_inconclusive, last_cof_update_cycle,
        total_hypotheses_tested, total_confirmed, total_rejected } = source;
    let mut out = Wire { mode, position: 0 };
    out.put(MAGIC)?; out.word(64)?; out.word(22)?; out.word(MAX_GOAL_DEPTH)?;
    out.shape(episodes.len(), episodes.capacity())?;
    for value in episodes { encode_episode(value, &mut out)?; }
    out.word(*max_episodes)?;
    encode_goals(goals, 1, &mut out)?; out.word(*max_goals)?;
    match active_hypothesis {
        None => out.put(&[0])?,
        Some(value) => { out.put(&[1])?; encode_hypothesis(value, &mut out)?; },
    }
    out.shape(hypothesis_history.len(), hypothesis_history.capacity())?;
    for value in hypothesis_history { encode_hypothesis(value, &mut out)?; }
    out.word(*max_hypothesis_history)?;
    out.word(*pain_streak)?; out.word(*pain_threshold)?;
    out.numbers(recent_scores)?; out.word(*max_recent_scores)?;
    out.numbers(recent_myelins)?; out.word(*max_recent_myelins)?;
    out.word(*myelin_stagnation_count)?; out.word(*hypothesis_cooldown)?;
    out.word(*last_hypothesis_cycle)?; out.number(*cognitive_openness)?;
    out.word(*consecutive_inconclusive)?; out.word(*last_cof_update_cycle)?;
    out.word(*total_hypotheses_tested)?; out.word(*total_confirmed)?; out.word(*total_rejected)?;
    out.finish()
}

fn action_heap(value: &HypothesisAction) -> usize {
    match value { HypothesisAction::FocusKnowledge(text) => text.capacity(), _ => 0 }
}
fn hypothesis_heap(value: &Hypothesis) -> Result<usize> {
    add(value.statement.capacity(), action_heap(&value.modification))
}
fn goals_heap(values: &Vec<Goal>, level: usize) -> Result<usize> {
    let mut n = allocation::<Goal>(values.capacity())?;
    for value in values {
        depth(level)?;
        n = add(n, value.description.capacity())?;
        n = add(n, goals_heap(&value.subgoals, level + 1)?)?;
    }
    Ok(n)
}
fn heap(source: &Hippocampus) -> Result<usize> {
    let mut n = allocation::<Episode>(source.episodes.capacity())?;
    for value in &source.episodes {
        n = add(n, value.context.capacity())?; n = add(n, value.action.capacity())?;
        n = add(n, value.lesson.capacity())?;
    }
    n = add(n, goals_heap(&source.goals, 1)?)?;
    if let Some(value) = &source.active_hypothesis { n = add(n, hypothesis_heap(value)?)?; }
    n = add(n, allocation::<Hypothesis>(source.hypothesis_history.capacity())?)?;
    for value in &source.hypothesis_history { n = add(n, hypothesis_heap(value)?)?; }
    n = add(n, allocation::<f32>(source.recent_scores.capacity())?)?;
    add(n, allocation::<f32>(source.recent_myelins.capacity())?)
}
pub(crate) fn checkpoint_needs(source: &Hippocampus) -> Result<C1HippocampusNeeds> {
    let image_bytes = encode(source, Mode::Count)?;
    Ok(C1HippocampusNeeds { heap_request: heap(source)?, image_bytes })
}

fn exact_vec<T>(capacity: usize) -> Result<Vec<T>> {
    let mut value = Vec::new();
    value.try_reserve_exact(capacity).map_err(|_| C1HippocampusFault::Allocation)?;
    if value.capacity() != capacity { return Err(C1HippocampusFault::Capacity); }
    Ok(value)
}
fn exact_string(source: &String) -> Result<String> {
    let mut value = String::new();
    value.try_reserve_exact(source.capacity()).map_err(|_| C1HippocampusFault::Allocation)?;
    if value.capacity() != source.capacity() { return Err(C1HippocampusFault::Capacity); }
    value.push_str(source);
    Ok(value)
}
fn copy_outcome(value: &Outcome) -> Outcome {
    match value { Outcome::Success => Outcome::Success, Outcome::Failure => Outcome::Failure,
        Outcome::Partial => Outcome::Partial, Outcome::Neutral => Outcome::Neutral }
}
fn copy_goal_status(value: &GoalStatus) -> GoalStatus {
    match value { GoalStatus::Active => GoalStatus::Active, GoalStatus::Achieved => GoalStatus::Achieved,
        GoalStatus::Abandoned => GoalStatus::Abandoned, GoalStatus::Blocked => GoalStatus::Blocked }
}
fn copy_hypothesis_status(value: &HypothesisStatus) -> HypothesisStatus {
    match value { HypothesisStatus::Testing => HypothesisStatus::Testing,
        HypothesisStatus::Confirmed => HypothesisStatus::Confirmed,
        HypothesisStatus::Rejected => HypothesisStatus::Rejected,
        HypothesisStatus::Inconclusive => HypothesisStatus::Inconclusive }
}
fn copy_action(value: &HypothesisAction) -> Result<HypothesisAction> {
    Ok(match value {
        HypothesisAction::BoostLearningRate(x) => HypothesisAction::BoostLearningRate(*x),
        HypothesisAction::ReduceLearningRate(x) => HypothesisAction::ReduceLearningRate(*x),
        HypothesisAction::ResetGateBias => HypothesisAction::ResetGateBias,
        HypothesisAction::AdjustMyelinThreshold(x) => HypothesisAction::AdjustMyelinThreshold(*x),
        HypothesisAction::PruneDirection(x) => HypothesisAction::PruneDirection(*x),
        HypothesisAction::IncreaseExploration => HypothesisAction::IncreaseExploration,
        HypothesisAction::FocusKnowledge(x) => HypothesisAction::FocusKnowledge(exact_string(x)?),
    })
}
fn copy_hypothesis(value: &Hypothesis) -> Result<Hypothesis> {
    let Hypothesis { statement, modification, baseline_score, baseline_myelin,
        test_duration, cycles_elapsed, accumulated_score, created_cycle, status } = value;
    Ok(Hypothesis { statement: exact_string(statement)?, modification: copy_action(modification)?,
        baseline_score: *baseline_score, baseline_myelin: *baseline_myelin,
        test_duration: *test_duration, cycles_elapsed: *cycles_elapsed,
        accumulated_score: *accumulated_score, created_cycle: *created_cycle,
        status: copy_hypothesis_status(status) })
}
fn copy_goals(source: &Vec<Goal>, level: usize) -> Result<Vec<Goal>> {
    let mut values = exact_vec(source.capacity())?;
    for value in source {
        depth(level)?;
        let Goal { description, priority, subgoals, status, created_cycle, achieved_cycle } = value;
        values.push(Goal { description: exact_string(description)?, priority: *priority,
            subgoals: copy_goals(subgoals, level + 1)?, status: copy_goal_status(status),
            created_cycle: *created_cycle, achieved_cycle: *achieved_cycle });
    }
    Ok(values)
}
fn copy_numbers(source: &Vec<f32>) -> Result<Vec<f32>> {
    let mut values = exact_vec(source.capacity())?;
    values.extend_from_slice(source);
    Ok(values)
}
fn copy_organ(source: &Hippocampus, grant: usize) -> Result<Hippocampus> {
    // Complete bounded preflight precedes the first private allocation.
    let needs = checkpoint_needs(source)?;
    if grant > LIMIT || needs.heap_request > grant { return Err(C1HippocampusFault::Grant); }
    let Hippocampus { episodes, max_episodes, goals, max_goals, active_hypothesis,
        hypothesis_history, max_hypothesis_history, pain_streak, pain_threshold,
        recent_scores, max_recent_scores, recent_myelins, max_recent_myelins,
        myelin_stagnation_count, hypothesis_cooldown, last_hypothesis_cycle,
        cognitive_openness, consecutive_inconclusive, last_cof_update_cycle,
        total_hypotheses_tested, total_confirmed, total_rejected } = source;
    let mut copied_episodes = exact_vec(episodes.capacity())?;
    for value in episodes {
        let Episode { cycle, context, action, outcome, lesson } = value;
        copied_episodes.push(Episode { cycle: *cycle, context: exact_string(context)?,
            action: exact_string(action)?, outcome: copy_outcome(outcome), lesson: exact_string(lesson)? });
    }
    let mut copied_history = exact_vec(hypothesis_history.capacity())?;
    for value in hypothesis_history { copied_history.push(copy_hypothesis(value)?); }
    let copied_active = active_hypothesis.as_ref().map(copy_hypothesis).transpose()?;
    let copy = Hippocampus { episodes: copied_episodes, max_episodes: *max_episodes,
        goals: copy_goals(goals, 1)?, max_goals: *max_goals, active_hypothesis: copied_active,
        hypothesis_history: copied_history, max_hypothesis_history: *max_hypothesis_history,
        pain_streak: *pain_streak, pain_threshold: *pain_threshold,
        recent_scores: copy_numbers(recent_scores)?, max_recent_scores: *max_recent_scores,
        recent_myelins: copy_numbers(recent_myelins)?, max_recent_myelins: *max_recent_myelins,
        myelin_stagnation_count: *myelin_stagnation_count, hypothesis_cooldown: *hypothesis_cooldown,
        last_hypothesis_cycle: *last_hypothesis_cycle, cognitive_openness: *cognitive_openness,
        consecutive_inconclusive: *consecutive_inconclusive, last_cof_update_cycle: *last_cof_update_cycle,
        total_hypotheses_tested: *total_hypotheses_tested,
        total_confirmed: *total_confirmed, total_rejected: *total_rejected };
    if heap(&copy)? != needs.heap_request || !same_organ(source, &copy)? {
        return Err(C1HippocampusFault::Values);
    }
    Ok(copy)
}

fn same_string(a: &String, b: &String) -> bool { a.as_bytes() == b.as_bytes() && a.capacity() == b.capacity() }
fn same_numbers(a: &Vec<f32>, b: &Vec<f32>) -> bool {
    a.len() == b.len() && a.capacity() == b.capacity()
        && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}
fn same_episode(a: &Episode, b: &Episode) -> bool {
    let Episode { cycle, context, action, outcome, lesson } = a;
    *cycle == b.cycle && same_string(context, &b.context) && same_string(action, &b.action)
        && *outcome == b.outcome && same_string(lesson, &b.lesson)
}
fn same_goals(a: &Vec<Goal>, b: &Vec<Goal>, level: usize) -> Result<bool> {
    if a.len() != b.len() || a.capacity() != b.capacity() { return Ok(false); }
    for (a, b) in a.iter().zip(b) {
        depth(level)?;
        let Goal { description, priority, subgoals, status, created_cycle, achieved_cycle } = a;
        if !same_string(description, &b.description) || priority.to_bits() != b.priority.to_bits()
            || !same_goals(subgoals, &b.subgoals, level + 1)? || *status != b.status
            || *created_cycle != b.created_cycle || *achieved_cycle != b.achieved_cycle
        { return Ok(false); }
    }
    Ok(true)
}
fn same_action(a: &HypothesisAction, b: &HypothesisAction) -> bool {
    match (a, b) {
        (HypothesisAction::BoostLearningRate(a), HypothesisAction::BoostLearningRate(b))
        | (HypothesisAction::ReduceLearningRate(a), HypothesisAction::ReduceLearningRate(b))
        | (HypothesisAction::AdjustMyelinThreshold(a), HypothesisAction::AdjustMyelinThreshold(b)) => a.to_bits() == b.to_bits(),
        (HypothesisAction::ResetGateBias, HypothesisAction::ResetGateBias)
        | (HypothesisAction::IncreaseExploration, HypothesisAction::IncreaseExploration) => true,
        (HypothesisAction::PruneDirection(a), HypothesisAction::PruneDirection(b)) => a == b,
        (HypothesisAction::FocusKnowledge(a), HypothesisAction::FocusKnowledge(b)) => same_string(a, b),
        _ => false,
    }
}
fn same_hypothesis(a: &Hypothesis, b: &Hypothesis) -> bool {
    let Hypothesis { statement, modification, baseline_score, baseline_myelin,
        test_duration, cycles_elapsed, accumulated_score, created_cycle, status } = a;
    same_string(statement, &b.statement) && same_action(modification, &b.modification)
        && baseline_score.to_bits() == b.baseline_score.to_bits()
        && baseline_myelin.to_bits() == b.baseline_myelin.to_bits()
        && *test_duration == b.test_duration && *cycles_elapsed == b.cycles_elapsed
        && accumulated_score.to_bits() == b.accumulated_score.to_bits()
        && *created_cycle == b.created_cycle && *status == b.status
}
fn same_optional_hypothesis(a: &Option<Hypothesis>, b: &Option<Hypothesis>) -> bool {
    match (a, b) { (None, None) => true, (Some(a), Some(b)) => same_hypothesis(a, b), _ => false }
}
fn same_organ(a: &Hippocampus, b: &Hippocampus) -> Result<bool> {
    let Hippocampus { episodes, max_episodes, goals, max_goals, active_hypothesis,
        hypothesis_history, max_hypothesis_history, pain_streak, pain_threshold,
        recent_scores, max_recent_scores, recent_myelins, max_recent_myelins,
        myelin_stagnation_count, hypothesis_cooldown, last_hypothesis_cycle,
        cognitive_openness, consecutive_inconclusive, last_cof_update_cycle,
        total_hypotheses_tested, total_confirmed, total_rejected } = a;
    Ok(episodes.len() == b.episodes.len() && episodes.capacity() == b.episodes.capacity()
        && episodes.iter().zip(&b.episodes).all(|(a, b)| same_episode(a, b))
        && *max_episodes == b.max_episodes && same_goals(goals, &b.goals, 1)?
        && *max_goals == b.max_goals && same_optional_hypothesis(active_hypothesis, &b.active_hypothesis)
        && hypothesis_history.len() == b.hypothesis_history.len()
        && hypothesis_history.capacity() == b.hypothesis_history.capacity()
        && hypothesis_history.iter().zip(&b.hypothesis_history).all(|(a, b)| same_hypothesis(a, b))
        && *max_hypothesis_history == b.max_hypothesis_history
        && *pain_streak == b.pain_streak && *pain_threshold == b.pain_threshold
        && same_numbers(recent_scores, &b.recent_scores) && *max_recent_scores == b.max_recent_scores
        && same_numbers(recent_myelins, &b.recent_myelins) && *max_recent_myelins == b.max_recent_myelins
        && *myelin_stagnation_count == b.myelin_stagnation_count
        && *hypothesis_cooldown == b.hypothesis_cooldown && *last_hypothesis_cycle == b.last_hypothesis_cycle
        && cognitive_openness.to_bits() == b.cognitive_openness.to_bits()
        && *consecutive_inconclusive == b.consecutive_inconclusive
        && *last_cof_update_cycle == b.last_cof_update_cycle
        && *total_hypotheses_tested == b.total_hypotheses_tested
        && *total_confirmed == b.total_confirmed && *total_rejected == b.total_rejected)
}

impl C1HippocampusCheckpoint {
    pub(crate) fn capture_at_c93(live: &Hippocampus, cycle: usize, grant: usize) -> Result<Self> {
        if cycle != 93 { return Err(C1HippocampusFault::Cycle); }
        let saved = copy_organ(live, grant)?;
        let heap_request = heap(&saved)?;
        Ok(Self { owner: live, saved, heap_request })
    }
    pub(crate) fn heap_request(&self) -> usize { self.heap_request }
    pub(crate) fn image_bytes(&self) -> Result<usize> { encode(&self.saved, Mode::Count) }
    pub(crate) fn canonical_bytes<'out>(&self, out: &'out mut [u8]) -> Result<&'out [u8]> {
        encode(&self.saved, Mode::Write(out))?;
        Ok(out)
    }
    fn check_owner(&self, live: &Hippocampus) -> Result<()> {
        platform()?;
        if !std::ptr::eq(self.owner, live) { return Err(C1HippocampusFault::Owner); }
        Ok(())
    }
    pub(crate) fn current_image_bytes(&self, live: &Hippocampus) -> Result<usize> {
        self.check_owner(live)?;
        encode(live, Mode::Count)
    }
    pub(crate) fn current_image<'out>(&self, live: &Hippocampus, out: &'out mut [u8]) -> Result<&'out [u8]> {
        self.check_owner(live)?;
        encode(live, Mode::Write(out))?;
        Ok(out)
    }
    pub(crate) fn current_frame_bytes(&self, live: &Hippocampus) -> Result<usize> {
        add(32, add(self.current_image_bytes(live)?, self.image_bytes()?)?)
    }
    pub(crate) fn current_frame<'out>(&self, live: &Hippocampus, out: &'out mut [u8],
        identities: &'out mut [usize]) -> Result<(&'out [u8], &'out [usize])>
    {
        self.check_owner(live)?;
        let current = self.current_image_bytes(live)?;
        let saved = self.image_bytes()?;
        if out.len() != add(32, add(current, saved)?)? || identities.len() != 1 {
            return Err(C1HippocampusFault::Image);
        }
        let (header, values) = out.split_at_mut(32);
        let mut header = Wire { mode: Mode::Write(header), position: 0 };
        header.put(b"C1HPFR01")?;
        header.word(self.heap_request)?; header.word(current)?; header.word(saved)?;
        header.finish()?;
        let (now, before) = values.split_at_mut(current);
        encode(live, Mode::Write(now))?; encode(&self.saved, Mode::Write(before))?;
        identities[0] = self.owner as usize;
        Ok((out, identities))
    }
    pub(crate) fn verify_c93(&self, live: &Hippocampus, cycle: usize) -> Result<()> {
        if cycle != 93 { return Err(C1HippocampusFault::Cycle); }
        self.matches(live)
    }
    fn matches(&self, live: &Hippocampus) -> Result<()> {
        self.check_owner(live)?;
        checkpoint_needs(live)?;
        if !same_organ(&self.saved, live)? { return Err(C1HippocampusFault::Values); }
        Ok(())
    }
    pub(crate) fn prepare_restore(&self, section: &[u8], grant: usize) -> Result<C1StagedHippocampus<'_>> {
        // No attacker-controlled lengths or missing values are decoded.
        encode(&self.saved, Mode::Compare(section))?;
        let values = copy_organ(&self.saved, grant)?;
        Ok(C1StagedHippocampus { baseline: self, values })
    }
}
impl<'a> C1StagedHippocampus<'a> {
    pub(crate) fn retained_heap_bound(&self) -> usize { self.baseline.heap_request }
    pub(crate) fn bind_to(self, target: &'a mut Hippocampus, cycle: usize) -> Result<C1BoundHippocampusRestore<'a>> {
        if cycle != 95 { return Err(C1HippocampusFault::Cycle); }
        self.baseline.check_owner(target)?;
        // Current values may differ, but an unsupported old goal tree must not
        // be dropped as part of a partial commit. Refuse before the first write.
        checkpoint_needs(target)?;
        Ok(C1BoundHippocampusRestore { baseline: self.baseline, target, values: self.values })
    }
}
impl C1BoundHippocampusRestore<'_> {
    /// Under the common commit guard. No new owner, native writer or allocation.
    /// An error after writes must leave that guard terminal; no local rollback.
    pub(crate) fn commit(self) -> Result<()> {
        self.baseline.check_owner(self.target)?;
        checkpoint_needs(self.target)?;
        checkpoint_needs(&self.values)?;
        let Hippocampus { episodes, max_episodes, goals, max_goals, active_hypothesis,
            hypothesis_history, max_hypothesis_history, pain_streak, pain_threshold,
            recent_scores, max_recent_scores, recent_myelins, max_recent_myelins,
            myelin_stagnation_count, hypothesis_cooldown, last_hypothesis_cycle,
            cognitive_openness, consecutive_inconclusive, last_cof_update_cycle,
            total_hypotheses_tested, total_confirmed, total_rejected } = self.values;
        self.target.episodes = episodes;
        self.target.max_episodes = max_episodes;
        self.target.goals = goals;
        self.target.max_goals = max_goals;
        self.target.active_hypothesis = active_hypothesis;
        self.target.hypothesis_history = hypothesis_history;
        self.target.max_hypothesis_history = max_hypothesis_history;
        self.target.pain_streak = pain_streak;
        self.target.pain_threshold = pain_threshold;
        self.target.recent_scores = recent_scores;
        self.target.max_recent_scores = max_recent_scores;
        self.target.recent_myelins = recent_myelins;
        self.target.max_recent_myelins = max_recent_myelins;
        self.target.myelin_stagnation_count = myelin_stagnation_count;
        self.target.hypothesis_cooldown = hypothesis_cooldown;
        self.target.last_hypothesis_cycle = last_hypothesis_cycle;
        self.target.cognitive_openness = cognitive_openness;
        self.target.consecutive_inconclusive = consecutive_inconclusive;
        self.target.last_cof_update_cycle = last_cof_update_cycle;
        self.target.total_hypotheses_tested = total_hypotheses_tested;
        self.target.total_confirmed = total_confirmed;
        self.target.total_rejected = total_rejected;
        self.baseline.matches(self.target)
    }
}

#[cfg(test)]
mod tests;
