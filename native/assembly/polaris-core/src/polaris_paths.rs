//! Where the organism keeps its files: `polaris_home/`, relative to the working directory.
//!
//! Every former absolute location of the original Windows layout is now a path under this home, written with `/` and
//! produced at compile time by [`polaris_path!`], so it stays a `&'static str` and works in `const` items. Run
//! guardian, the organism and command_center from the same directory: guardian and the organism create the home under
//! it when they start, and the organism's state file defaults to `polaris_home/polaris_state.json`.

/// The organism's home directory, relative to the working directory.
pub const POLARIS_HOME: &str = "polaris_home";

/// A path under the organism's home as `&'static str`: `polaris_path!("state/x.log")` is
/// `"polaris_home/state/x.log"`, `polaris_path!("")` is the home itself.
#[macro_export]
macro_rules! polaris_path {
    ("") => {
        "polaris_home"
    };
    ($rel:literal) => {
        concat!("polaris_home/", $rel)
    };
}

#[cfg(test)]
mod tests {
    use super::POLARIS_HOME;

    const LOG: &str = crate::polaris_path!("state/deep_thinking.log");

    #[test]
    fn paths_live_under_the_home_and_work_in_const_items() {
        assert_eq!(crate::polaris_path!(""), POLARIS_HOME);
        assert_eq!(LOG, "polaris_home/state/deep_thinking.log");
        assert!(std::path::Path::new(LOG).starts_with(POLARIS_HOME));
        assert!(!LOG.contains('\\') && !LOG.contains(':'));
    }
}
