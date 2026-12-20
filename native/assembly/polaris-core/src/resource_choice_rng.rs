//! Same pinned StdRng typed replay recipe as ExperienceGoal; channel-local only.
//! No thread_rng, default seed, time seed, untracked calls or imported engine.
use super::Error;
use rand::{rngs::StdRng, RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
const ENGINE: &str = "StdRng/rand-0.8.6/rand_chacha-0.3.1/rand_core-0.6.4/next_u64";
const MAX_DRAWS: u64 = 3 * 64;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Draws { pub explore: u64, pub tie: u64, pub babble: u64 }
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Recipe { engine: String, seed: u64, count: u64 }
impl Recipe { pub(crate) fn count(&self) -> u64 { self.count } }
#[derive(Clone)]
pub(crate) struct PolicyRng { engine: StdRng, seed: u64, count: u64 }
impl PolicyRng {
    pub(crate) fn new(explicit_seed: u64) -> Self {
        Self { engine: StdRng::seed_from_u64(explicit_seed), seed: explicit_seed, count: 0 }
    }
    pub(crate) fn next_choice(&mut self) -> Result<Draws, Error> {
        if self.count > MAX_DRAWS - 3 || self.count % 3 != 0 { return Err(Error::Rng); }
        let draws = Draws { explore: self.engine.next_u64(), tie: self.engine.next_u64(),
            babble: self.engine.next_u64() };
        self.count += 3;
        Ok(draws)
    }
    pub(crate) fn matches_seed(&self, expected: u64) -> bool { self.seed == expected }
    pub(crate) fn draw_count(&self) -> u64 { self.count }
    pub(crate) fn recipe(&self) -> Recipe {
        Recipe { engine: ENGINE.into(), seed: self.seed, count: self.count }
    }
    pub(crate) fn start_recipe(recipe: &Recipe) -> Result<Self, Error> {
        if recipe.engine != ENGINE || recipe.count > MAX_DRAWS || recipe.count % 3 != 0 {
            return Err(Error::Rng);
        }
        Ok(Self::new(recipe.seed))
    }
    /// Bounded in-memory replay only; caller validates paired owner/history.
    pub(crate) fn replay(recipe: &Recipe) -> Result<Self, Error> {
        let mut rng = Self::start_recipe(recipe)?;
        for _ in 0..recipe.count / 3 { rng.next_choice()?; }
        Ok(rng)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg_attr(test, test)]
    fn exact_next_draws_survive_serialized_recipe_without_new_seed() {
        for prefix in [0, 1, 7, 8, 31, 63] {
            let mut live = PolicyRng::new(73);
            for _ in 0..prefix { live.next_choice().unwrap(); }
            let bytes = serde_json::to_vec(&live.recipe()).unwrap();
            let recipe: Recipe = serde_json::from_slice(&bytes).unwrap();
            let mut restored = PolicyRng::replay(&recipe).unwrap();
            assert_eq!(live.next_choice().unwrap(), restored.next_choice().unwrap());
        }
    }
    #[cfg_attr(test, test)]
    fn incompatible_missing_or_unbounded_recipe_never_resets() {
        let mut r = PolicyRng::new(73).recipe();
        r.engine = "unrecognized".into(); assert!(PolicyRng::replay(&r).is_err());
        r.engine = ENGINE.into(); r.count = 1; assert!(PolicyRng::replay(&r).is_err());
        r.count = MAX_DRAWS + 3; assert!(PolicyRng::replay(&r).is_err());
        assert!(serde_json::from_str::<Recipe>(r#"{"engine":"x","count":0}"#).is_err());
        let mut rng = PolicyRng::new(73);
        for _ in 0..64 { rng.next_choice().unwrap(); }
        assert_eq!(rng.next_choice(), Err(Error::Rng));
    }

}
