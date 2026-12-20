//! Isolated integration-test carrier for the exact production credit module's
//! finite-state fixtures. This avoids compiling/running the full lib test suite.
//! A distinct module instance is intentional: these are component contracts,
//! while organism_field_action_contract exercises the real library owner.
#[path = "../src/field_action_session.rs"]
mod field_action_session;

#[path = "../src/field_action_experience.rs"]
mod field_action_experience;
