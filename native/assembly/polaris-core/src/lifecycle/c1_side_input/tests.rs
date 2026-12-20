//! Unexecuted component fixtures. No organism constructor or native cycle.
use super::*;

fn cache(value: bool) -> OnceLock<bool> {
    let cache = OnceLock::new();
    cache.set(value).unwrap();
    cache
}

#[test]
fn empty_owned_inputs_and_false_cache_pass_without_changing_storage() {
    let mut queue = VecDeque::with_capacity(7);
    queue.push_back(String::from("spent synthetic item"));
    queue.pop_front();
    let capacity = queue.capacity();
    let heard = None;
    let feedback = None;
    let enabled = cache(false);
    assert_eq!(validate_pending_inputs(&heard, &feedback, &queue, &enabled), Ok(()));
    assert!(heard.is_none() && feedback.is_none() && queue.is_empty());
    assert_eq!(queue.capacity(), capacity);
    assert_eq!(enabled.get(), Some(&false));
    // Hidden head/storage identity is not inferred from empty as_slices().
}

#[test]
fn missing_cache_is_reported_without_initialization() {
    let enabled = OnceLock::new();
    let queue = VecDeque::new();
    assert_eq!(
        validate_pending_inputs(&None, &None, &queue, &enabled),
        Err(C1SideInputFault::UninitializedCausalCache),
    );
    assert!(enabled.get().is_none());
}

#[test]
fn enabled_cache_never_treated_as_current_env_off() {
    let enabled = cache(true);
    assert_eq!(
        validate_pending_inputs(&None, &None, &VecDeque::new(), &enabled),
        Err(C1SideInputFault::EnabledCausalProbe),
    );
    assert_eq!(enabled.get(), Some(&true));
    // The checker has no environment argument and does not mutate process env.
}

#[test]
fn some_empty_heard_is_input_and_is_not_taken() {
    let heard = Some(String::with_capacity(11));
    let original = heard.as_ref().unwrap();
    let (ptr, capacity) = (original.as_ptr(), original.capacity());
    assert_eq!(
        validate_pending_inputs(&heard, &None, &VecDeque::new(), &cache(false)),
        Err(C1SideInputFault::PendingHeardText),
    );
    let retained = heard.as_ref().unwrap();
    assert!(retained.is_empty());
    assert_eq!((retained.as_ptr(), retained.capacity()), (ptr, capacity));
}

#[test]
fn some_empty_feedback_is_input_and_is_not_taken() {
    let feedback = Some(String::with_capacity(13));
    let original = feedback.as_ref().unwrap();
    let (ptr, capacity) = (original.as_ptr(), original.capacity());
    assert_eq!(
        validate_pending_inputs(&None, &feedback, &VecDeque::new(), &cache(false)),
        Err(C1SideInputFault::PendingReafferenceText),
    );
    let retained = feedback.as_ref().unwrap();
    assert!(retained.is_empty());
    assert_eq!((retained.as_ptr(), retained.capacity()), (ptr, capacity));
}

#[test]
fn queued_empty_text_is_input_and_is_not_popped() {
    let mut queue = VecDeque::with_capacity(5);
    queue.push_back(String::with_capacity(17));
    queue.push_back(String::from("synthetic second item"));
    let capacity = queue.capacity();
    let first_ptr = queue[0].as_ptr();
    let second_ptr = queue[1].as_ptr();
    assert_eq!(
        validate_pending_inputs(&None, &None, &queue, &cache(false)),
        Err(C1SideInputFault::QueuedCausalProbe),
    );
    assert_eq!((queue.len(), queue.capacity()), (2, capacity));
    assert!(queue[0].is_empty());
    assert_eq!(queue[1], "synthetic second item");
    assert_eq!((queue[0].as_ptr(), queue[1].as_ptr()), (first_ptr, second_ptr));
}

#[test]
fn primary_requires_none_and_exact_three_source_flags() {
    let text = Array1::from(vec![1.0_f32]);
    for present in [false, true] {
        for heard in [HeardPerceptSource::None, HeardPerceptSource::ExternalHeard,
            HeardPerceptSource::InjectedCausalProbe] {
            for reafferent in [false, true] {
                for text_blended in [false, true] {
                    let sources = FieldPerceptSources { heard, reafferent, text_blended };
                    let result = validate_primary_side_input(
                        if present { Some(&text) } else { None }, sources,
                    );
                    let expected = if present {
                        Err(C1SideInputFault::PrimaryText)
                    } else if heard != HeardPerceptSource::None || reafferent || text_blended {
                        Err(C1SideInputFault::PrimarySources)
                    } else {
                        Ok(())
                    };
                    assert_eq!(result, expected);
                }
            }
        }
    }
}

#[test]
fn primary_some_empty_vector_is_still_input() {
    let empty = Array1::<f32>::zeros(0);
    assert_eq!(
        validate_primary_side_input(Some(&empty), FieldPerceptSources::default()),
        Err(C1SideInputFault::PrimaryText),
    );
}
