//! Conditional source witness for the native Autobiography story queue.
//! Nonempty head observation assumes the pinned std slice_ranges implementation:
//! the second slice starts at allocation zero, even when that slice is empty.
//! This is not a stable public API guarantee, build proof or native qualification.
use super::Autobiography;
use std::mem::size_of;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum C1StoryHeadFault {
    Platform,
    UnknownEmptyHead,
    Head,
}

impl Autobiography {
    /// Pure observation; no allocation, clock, RNG or original queue mutation.
    /// The private witness proves only empty => head zero. Native constructor,
    /// Clone and the permitted push/pop routes preserve that implication.
    /// Serde does not restore this witness; it defaults to false on decode.
    pub(crate) fn c1_story_head(&self) -> Result<usize, C1StoryHeadFault> {
        if !cfg!(all(target_arch = "aarch64", target_pointer_width = "64")) {
            return Err(C1StoryHeadFault::Platform);
        }
        let queue = &self.life_story;
        if queue.is_empty() {
            return if queue.capacity() == 0 || self.c1_empty_story_head_zero {
                Ok(0)
            } else {
                Err(C1StoryHeadFault::UnknownEmptyHead)
            };
        }
        let (first, second) = queue.as_slices();
        let offset = (first.as_ptr() as usize).checked_sub(second.as_ptr() as usize)
            .ok_or(C1StoryHeadFault::Head)?;
        let width = size_of::<String>();
        if width == 0 || offset % width != 0 || offset / width >= queue.capacity() {
            return Err(C1StoryHeadFault::Head);
        }
        Ok(offset / width)
    }
}

#[cfg(test)]
mod tests {
    //! Prepared native component fixture definitions, NOT_RUN.
    //! No Autobiography::new, Organism, Cell, clock or explicit RNG calls.
    //! Clone is an origin witness example, not an exact-capacity checkpoint.
    use super::*;
    use ndarray::Array1;
    use std::collections::VecDeque;

    fn specimen(witness: bool) -> Autobiography {
        Autobiography {
            narrative_embedding: Array1::zeros(1),
            life_story: VecDeque::with_capacity(50),
            c1_empty_story_head_zero: witness,
            peak_narrative: None,
            peak_reward: 0.0,
            max_episodes: 10,
            accumulated_events: Vec::new(),
            last_update_cycle: 0,
            update_interval: 200,
            ema_alpha: 0.1,
            d_model: 1,
        }
    }

    #[test]
    fn zero_capacity_unknown_origin_accepts_zero() {
        let mut value = specimen(false);
        value.life_story = VecDeque::new();
        assert_eq!(value.life_story.capacity(), 0);
        assert_eq!(value.c1_story_head(), Ok(0));
    }

    #[test]
    fn native_empty_origin_accepts_allocated_queue_without_mutation() {
        let value = specimen(true);
        let before = (value.life_story.len(), value.life_story.capacity(),
            value.life_story.as_slices().0.as_ptr(), value.life_story.as_slices().1.as_ptr());
        assert!(before.1 > 0);
        assert_eq!(value.c1_story_head(), Ok(0));
        assert_eq!(before, (value.life_story.len(), value.life_story.capacity(),
            value.life_story.as_slices().0.as_ptr(), value.life_story.as_slices().1.as_ptr()));
    }

    #[test]
    fn clone_preserves_empty_implication_without_claiming_capacity_identity() {
        let original = specimen(true);
        let capacity = original.life_story.capacity();
        let pointers = (original.life_story.as_slices().0.as_ptr(), original.life_story.as_slices().1.as_ptr());
        let copied = original.clone();
        assert_eq!(copied.c1_story_head(), Ok(0));
        assert!(copied.life_story.is_empty());
        assert_eq!(original.life_story.capacity(), capacity);
        assert_eq!(pointers, (original.life_story.as_slices().0.as_ptr(), original.life_story.as_slices().1.as_ptr()));
        assert_eq!(original.c1_story_head(), Ok(0));
        let mut target = specimen(false);
        target.append_inherited_story("discarded".into());
        target.life_story.pop_front();
        assert!(target.life_story.is_empty());
        assert!(target.life_story.capacity() > 0);
        assert!(!target.c1_empty_story_head_zero);
        // Autobiography derives clone only: default Clone::clone_from replaces
        // the entire value with source.clone(), not VecDeque::clone_from.
        target.clone_from(&original);
        assert!(target.c1_empty_story_head_zero);
        assert_eq!(target.c1_story_head(), Ok(0));
        assert_eq!(original.life_story.capacity(), capacity);
        assert_eq!(pointers, (original.life_story.as_slices().0.as_ptr(), original.life_story.as_slices().1.as_ptr()));
    }

    #[test]
    fn unknown_allocated_empty_origin_refuses() {
        let value = specimen(false);
        assert!(value.life_story.capacity() > 0);
        assert_eq!(value.c1_story_head(), Err(C1StoryHeadFault::UnknownEmptyHead));
    }

    #[test]
    fn forged_json_field_cannot_install_private_witness() {
        let mut json = serde_json::to_value(specimen(true)).unwrap();
        json["c1_empty_story_head_zero"] = serde_json::Value::Bool(true);
        let mut decoded: Autobiography = serde_json::from_value(json).unwrap();
        assert!(!decoded.c1_empty_story_head_zero);
        // Decode may yield capacity zero; allocate an empty queue to exercise
        // the unknown allocated-empty case without manufacturing an origin.
        decoded.life_story.reserve(50);
        assert_eq!(decoded.c1_story_head(), Err(C1StoryHeadFault::UnknownEmptyHead));
    }

    #[test]
    fn nonempty_unknown_origin_uses_observed_native_head() {
        let mut value = specimen(false);
        value.append_inherited_story("first".into());
        value.append_inherited_story("second".into());
        value.life_story.pop_front();
        assert_eq!(value.c1_story_head(), Ok(1));
        assert_eq!(value.life_story.front().map(String::as_str), Some("second"));
    }

    #[test]
    fn inherited_fifty_one_entries_are_not_trimmed() {
        let mut value = specimen(true);
        for index in 0..51 { value.append_inherited_story(format!("inherited-{index}")); }
        assert_eq!(value.life_story().len(), 51);
        assert_eq!(value.life_story().front().map(String::as_str), Some("inherited-0"));
        assert_eq!(value.life_story().back().map(String::as_str), Some("inherited-50"));
    }

    #[test]
    fn weave_preserves_fifty_one_length_and_one_pop_head_step() {
        let mut value = specimen(true);
        for index in 0..51 { value.append_inherited_story(format!("inherited-{index}")); }
        let capacity = value.life_story.capacity();
        let head = value.c1_story_head().unwrap();
        value.record_event(200, "event", 1.0, "learn");
        assert_eq!(value.life_story.len(), 51);
        assert_eq!(value.life_story.capacity(), capacity);
        assert_eq!(value.c1_story_head(), Ok((head + 1) % capacity));
        assert_eq!(value.life_story.front().map(String::as_str), Some("inherited-1"));
        assert_eq!(value.life_story.back().map(String::as_str), Some("event(r=1.0)"));
        assert!(value.accumulated_events.is_empty());
        assert_eq!(value.last_update_cycle, 200);
    }
}
