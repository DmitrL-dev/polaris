//! Prospective component fixtures. NOT_RUN; no Organism is constructed here.
//! The value oracle uses the native derived Clone and direct field assertions;
//! capacities are sampled separately before Clone. Neither oracle calls the
//! checkpoint encoder, copier or comparator.
use super::*;

fn text(value: &str) -> String {
    let mut result = String::with_capacity(value.len() + 13);
    result.push_str(value);
    result
}
fn spare<T>(values: Vec<T>) -> Vec<T> {
    let mut result = Vec::with_capacity(values.len() + 5);
    result.extend(values);
    result
}
fn goal(description: &str, status: GoalStatus, children: Vec<Goal>) -> Goal {
    Goal { description: text(description), priority: -0.0, subgoals: spare(children),
        status, created_cycle: 17, achieved_cycle: Some(29) }
}
fn hypothesis(modification: HypothesisAction, status: HypothesisStatus) -> Hypothesis {
    Hypothesis { statement: text("retain a tested idea"), modification,
        baseline_score: -0.0, baseline_myelin: 0.125, test_duration: 1000,
        cycles_elapsed: 3, accumulated_score: 0.25, created_cycle: 61, status }
}
fn fixture() -> Box<Hippocampus> {
    let episodes = [Outcome::Success, Outcome::Failure, Outcome::Partial, Outcome::Neutral]
        .into_iter().enumerate().map(|(i, outcome)| Episode {
            cycle: 20 + i, context: text("контекст"), action: text("probe"),
            outcome, lesson: text("remember result") }).collect();
    let goals = vec![goal("root", GoalStatus::Active, vec![
        goal("child", GoalStatus::Achieved, vec![]),
        goal("blocked", GoalStatus::Blocked, vec![])]),
        goal("old", GoalStatus::Abandoned, vec![])];
    let actions = vec![HypothesisAction::BoostLearningRate(f32::from_bits(0x7fc1_2345)),
        HypothesisAction::ReduceLearningRate(-0.0), HypothesisAction::ResetGateBias,
        HypothesisAction::AdjustMyelinThreshold(0.375), HypothesisAction::PruneDirection(7),
        HypothesisAction::IncreaseExploration, HypothesisAction::FocusKnowledge(text("episodic"))];
    let history = actions.into_iter().enumerate().map(|(i, action)| {
        let status = match i % 4 { 0 => HypothesisStatus::Testing,
            1 => HypothesisStatus::Confirmed, 2 => HypothesisStatus::Rejected,
            _ => HypothesisStatus::Inconclusive };
        hypothesis(action, status)
    }).collect();
    Box::new(Hippocampus { episodes: spare(episodes), max_episodes: 4,
        goals: spare(goals), max_goals: 8,
        active_hypothesis: Some(hypothesis(HypothesisAction::FocusKnowledge(text("current")),
            HypothesisStatus::Testing)),
        hypothesis_history: spare(history), max_hypothesis_history: 7,
        pain_streak: 11, pain_threshold: 12,
        recent_scores: spare(vec![-0.0, f32::from_bits(0x7fc5_4321), 0.25, 0.5]),
        max_recent_scores: 4, recent_myelins: spare(vec![0.125, -0.0]),
        max_recent_myelins: 2, myelin_stagnation_count: 31,
        hypothesis_cooldown: 400, last_hypothesis_cycle: 59, cognitive_openness: 1.25,
        consecutive_inconclusive: 5, last_cof_update_cycle: 71,
        total_hypotheses_tested: 43, total_confirmed: 19, total_rejected: 13 })
}

fn capacities(value: &Hippocampus) -> Vec<usize> {
    fn goals(values: &Vec<Goal>, result: &mut Vec<usize>) {
        result.push(values.capacity());
        for value in values {
            result.push(value.description.capacity());
            goals(&value.subgoals, result);
        }
    }
    fn hyp(value: &Hypothesis, result: &mut Vec<usize>) {
        result.push(value.statement.capacity());
        if let HypothesisAction::FocusKnowledge(s) = &value.modification {
            result.push(s.capacity());
        }
    }
    let mut result = vec![value.episodes.capacity()];
    for e in &value.episodes { result.extend([e.context.capacity(), e.action.capacity(), e.lesson.capacity()]); }
    goals(&value.goals, &mut result);
    if let Some(h) = &value.active_hypothesis { hyp(h, &mut result); }
    result.push(value.hypothesis_history.capacity());
    for h in &value.hypothesis_history { hyp(h, &mut result); }
    result.extend([value.recent_scores.capacity(), value.recent_myelins.capacity()]);
    result
}
fn assert_action(a: &HypothesisAction, b: &HypothesisAction) {
    assert_eq!(std::mem::discriminant(a), std::mem::discriminant(b));
    match (a, b) {
        (HypothesisAction::BoostLearningRate(a), HypothesisAction::BoostLearningRate(b))
        | (HypothesisAction::ReduceLearningRate(a), HypothesisAction::ReduceLearningRate(b))
        | (HypothesisAction::AdjustMyelinThreshold(a), HypothesisAction::AdjustMyelinThreshold(b)) => assert_eq!(a.to_bits(), b.to_bits()),
        (HypothesisAction::PruneDirection(a), HypothesisAction::PruneDirection(b)) => assert_eq!(a, b),
        (HypothesisAction::FocusKnowledge(a), HypothesisAction::FocusKnowledge(b)) => assert_eq!(a, b),
        (HypothesisAction::ResetGateBias, HypothesisAction::ResetGateBias)
        | (HypothesisAction::IncreaseExploration, HypothesisAction::IncreaseExploration) => {},
        _ => panic!("different action payloads"),
    }
}
fn assert_hypothesis(a: &Hypothesis, b: &Hypothesis) {
    assert_eq!((&a.statement, a.test_duration, a.cycles_elapsed, a.created_cycle, &a.status),
        (&b.statement, b.test_duration, b.cycles_elapsed, b.created_cycle, &b.status));
    assert_eq!([a.baseline_score.to_bits(), a.baseline_myelin.to_bits(), a.accumulated_score.to_bits()],
        [b.baseline_score.to_bits(), b.baseline_myelin.to_bits(), b.accumulated_score.to_bits()]);
    assert_action(&a.modification, &b.modification);
}
fn assert_goals(a: &[Goal], b: &[Goal]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!((&a.description, a.priority.to_bits(), &a.status, a.created_cycle, a.achieved_cycle),
            (&b.description, b.priority.to_bits(), &b.status, b.created_cycle, b.achieved_cycle));
        assert_goals(&a.subgoals, &b.subgoals);
    }
}
fn assert_values(a: &Hippocampus, b: &Hippocampus) {
    assert_eq!(a.episodes.len(), b.episodes.len());
    for (a, b) in a.episodes.iter().zip(&b.episodes) {
        assert_eq!((a.cycle, &a.context, &a.action, &a.outcome, &a.lesson),
            (b.cycle, &b.context, &b.action, &b.outcome, &b.lesson));
    }
    assert_goals(&a.goals, &b.goals);
    match (&a.active_hypothesis, &b.active_hypothesis) {
        (None, None) => {}, (Some(a), Some(b)) => assert_hypothesis(a, b),
        _ => panic!("different active hypothesis presence"),
    }
    assert_eq!(a.hypothesis_history.len(), b.hypothesis_history.len());
    for (a, b) in a.hypothesis_history.iter().zip(&b.hypothesis_history) { assert_hypothesis(a, b); }
    assert_eq!(a.recent_scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.recent_scores.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(a.recent_myelins.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.recent_myelins.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(a.cognitive_openness.to_bits(), b.cognitive_openness.to_bits());
    macro_rules! fields { ($($name:ident),+ $(,)?) => { $(assert_eq!(a.$name, b.$name, stringify!($name));)+ }; }
    fields!(max_episodes, max_goals, max_hypothesis_history, pain_streak, pain_threshold,
        max_recent_scores, max_recent_myelins, myelin_stagnation_count, hypothesis_cooldown,
        last_hypothesis_cycle, consecutive_inconclusive, last_cof_update_cycle,
        total_hypotheses_tested, total_confirmed, total_rejected);
}
fn image(cp: &C1HippocampusCheckpoint) -> Vec<u8> {
    let mut result = vec![0; cp.image_bytes().unwrap()];
    cp.canonical_bytes(&mut result).unwrap();
    result
}

#[test]
fn native_none_ticks_and_history_eviction_restore_all_values_and_capacities() {
    let mut live = fixture();
    let owner = &*live as *const Hippocampus;
    let expected = (*live).clone();
    let expected_capacities = capacities(&live);
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let before = image(&cp);
    live.record_pain(94, -0.5, 0.125, Some("synthetic"));
    assert_eq!(live.pain_streak, 12);
    live.record_eureka(95, 0.75, 0.125);
    live.record_observation(95, 0.125);
    assert_eq!(live.episodes.len(), 4);
    assert_eq!(live.episodes[0].cycle, 22);
    assert_eq!(live.recent_scores.len(), 4);
    assert_eq!(live.recent_scores[0].to_bits(), 0.5_f32.to_bits());
    assert!(live.tick_hypothesis(94, 0.5, 0.125).is_none());
    assert!(live.tick_hypothesis(95, -0.25, 0.125).is_none());
    assert_eq!(live.active_hypothesis.as_ref().unwrap().cycles_elapsed, 5);
    assert_eq!(live.active_hypothesis.as_ref().unwrap().accumulated_score.to_bits(), 0.5_f32.to_bits());
    live.goals[0].achieve(94);
    live.goals[1].abandon();
    live.add_to_history(hypothesis(HypothesisAction::ResetGateBias, HypothesisStatus::Confirmed));
    assert_eq!(live.hypothesis_history.len(), 7);
    assert_eq!(live.total_hypotheses_tested, 44);
    live.max_episodes += 1; live.max_goals += 1; live.max_hypothesis_history += 1;
    live.pain_threshold += 1; live.max_recent_scores += 1;
    live.recent_myelins.push(0.75); live.max_recent_myelins += 1;
    live.myelin_stagnation_count += 1; live.hypothesis_cooldown += 1;
    live.last_hypothesis_cycle += 1; live.cognitive_openness = 0.5;
    live.consecutive_inconclusive += 1; live.last_cof_update_cycle += 1;
    live.total_confirmed += 1; live.total_rejected += 1;
    assert_eq!(cp.verify_c93(&live, 93), Err(C1HippocampusFault::Values));
    cp.prepare_restore(&before, grant).unwrap().bind_to(&mut live, 95).unwrap().commit().unwrap();
    assert_eq!(&*live as *const Hippocampus, owner);
    assert_values(&live, &expected);
    assert_eq!(capacities(&live), expected_capacities);
    assert_eq!(image(&cp), before);
    cp.verify_c93(&live, 93).unwrap();
}

#[test]
fn complete_image_validation_precedes_grant_and_rejects_truncation_and_suffix() {
    let live = fixture();
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let bytes = image(&cp);
    let mut altered = bytes.clone();
    *altered.last_mut().unwrap() ^= 1;
    // Even an invalid grant must not mask rejection of the image.
    assert!(matches!(cp.prepare_restore(&altered, LIMIT + 1), Err(C1HippocampusFault::Image)));
    assert!(matches!(cp.prepare_restore(&bytes[..bytes.len() - 1], 0), Err(C1HippocampusFault::Image)));
    let mut extra = bytes.clone(); extra.push(0);
    assert!(matches!(cp.prepare_restore(&extra, grant), Err(C1HippocampusFault::Image)));
    assert!(matches!(cp.prepare_restore(&bytes, grant - 1), Err(C1HippocampusFault::Grant)));
    assert!(matches!(cp.prepare_restore(&bytes, LIMIT + 1), Err(C1HippocampusFault::Grant)));
    assert_eq!(image(&cp), bytes);
    cp.verify_c93(&live, 93).unwrap();
}

#[test]
fn foreign_owner_and_wrong_cycle_refuse_before_mutation() {
    let mut live = fixture(); let mut foreign = fixture();
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    assert!(matches!(C1HippocampusCheckpoint::capture_at_c93(&live, 94, grant), Err(C1HippocampusFault::Cycle)));
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let bytes = image(&cp); let expected = (*foreign).clone(); let caps = capacities(&foreign);
    assert!(matches!(cp.prepare_restore(&bytes, grant).unwrap().bind_to(&mut foreign, 95), Err(C1HippocampusFault::Owner)));
    assert_values(&foreign, &expected); assert_eq!(capacities(&foreign), caps);
    assert!(matches!(cp.prepare_restore(&bytes, grant).unwrap().bind_to(&mut live, 94), Err(C1HippocampusFault::Cycle)));
    assert_eq!(cp.verify_c93(&live, 95), Err(C1HippocampusFault::Cycle));
    assert_eq!(cp.current_image_bytes(&foreign), Err(C1HippocampusFault::Owner));
    cp.verify_c93(&live, 93).unwrap();
}

#[test]
fn readback_is_repeatable_and_separates_changed_live_from_immutable_baseline() {
    let mut live = fixture();
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let before = image(&cp);
    live.record_observation(94, 0.875);
    let expected = (*live).clone(); let caps = capacities(&live);
    let mut first = vec![0; cp.current_frame_bytes(&live).unwrap()];
    let mut second = vec![0; first.len()]; let mut first_id = [0]; let mut second_id = [0];
    cp.current_frame(&live, &mut first, &mut first_id).unwrap();
    cp.current_frame(&live, &mut second, &mut second_id).unwrap();
    assert_eq!(first, second); assert_eq!(first_id, second_id);
    assert_eq!(first_id, [&*live as *const Hippocampus as usize]);
    assert_eq!(&first[..8], b"C1HPFR01");
    assert_eq!(u64::from_le_bytes(first[8..16].try_into().unwrap()) as usize, grant);
    let current = u64::from_le_bytes(first[16..24].try_into().unwrap()) as usize;
    let saved = u64::from_le_bytes(first[24..32].try_into().unwrap()) as usize;
    assert_eq!(first.len(), 32 + current + saved);
    assert_eq!(&first[32 + current..], before.as_slice());
    assert_ne!(&first[32..32 + current], before.as_slice());
    assert_values(&live, &expected); assert_eq!(capacities(&live), caps);
    assert_eq!(image(&cp), before);
    assert!(matches!(cp.current_frame(&live, &mut second, &mut []), Err(C1HippocampusFault::Image)));
    let short_len = second.len() - 1;
    assert!(matches!(cp.current_frame(&live, &mut second[..short_len], &mut second_id), Err(C1HippocampusFault::Image)));
}

#[test]
fn fresh_postwrite_check_rejects_corrupted_staged_scalar() {
    let mut live = fixture();
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let before = image(&cp);
    let mut staged = cp.prepare_restore(&before, grant).unwrap();
    staged.values.pain_threshold += 1;
    assert_eq!(staged.bind_to(&mut live, 95).unwrap().commit(), Err(C1HippocampusFault::Values));
    assert_eq!(live.pain_threshold, 13);
    assert_eq!(image(&cp), before);
    // This leaf fixture does not prove the enclosing Retained guard is terminal.
}

fn chain(levels: usize) -> Vec<Goal> {
    let mut goals = vec![];
    for _ in 0..levels { goals = vec![goal("nested", GoalStatus::Active, goals)]; }
    goals
}
#[test]
fn depth_boundary_refuses_unsupported_baseline_and_current_tree_without_clipping() {
    let mut live = fixture(); live.goals = chain(64);
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let before = image(&cp);
    live.goals = chain(65);
    let expected = (*live).clone(); let caps = capacities(&live);
    assert!(matches!(checkpoint_needs(&live), Err(C1HippocampusFault::GoalDepth)));
    assert!(matches!(C1HippocampusCheckpoint::capture_at_c93(&live, 93, LIMIT), Err(C1HippocampusFault::GoalDepth)));
    assert!(matches!(cp.prepare_restore(&before, grant).unwrap().bind_to(&mut live, 95), Err(C1HippocampusFault::GoalDepth)));
    assert_values(&live, &expected); assert_eq!(capacities(&live), caps);
    assert_eq!(image(&cp), before);
}

#[test]
fn absent_active_and_empty_reserved_containers_preserve_shape() {
    let mut live = fixture();
    live.active_hypothesis = None;
    live.episodes.clear(); live.goals.clear(); live.hypothesis_history.clear();
    live.recent_scores.clear(); live.recent_myelins.clear();
    let expected = (*live).clone(); let caps = capacities(&live);
    let grant = checkpoint_needs(&live).unwrap().heap_request;
    let cp = C1HippocampusCheckpoint::capture_at_c93(&live, 93, grant).unwrap();
    let bytes = image(&cp);
    live.active_hypothesis = Some(hypothesis(HypothesisAction::FocusKnowledge(text("")), HypothesisStatus::Testing));
    live.record_pain(94, -0.25, 0.125, None);
    cp.prepare_restore(&bytes, grant).unwrap().bind_to(&mut live, 95).unwrap().commit().unwrap();
    assert_values(&live, &expected); assert_eq!(capacities(&live), caps);
}
