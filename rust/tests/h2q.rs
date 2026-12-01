//! `cargo test` front end of `h2q::verify` (the same checks run under `hw h2q-verify`).

use hyperworld::h2q::verify::run_all;

fn only(id: &str) {
    let checks = run_all(Some(id));
    assert_eq!(checks.len(), 1);
    for c in checks {
        assert!(c.pass, "{}: {}", c.name, c.detail);
        eprintln!("{} {:.2}s {}", c.experiment, c.seconds, c.detail);
    }
}

#[test]
fn h1_parameter_count() {
    only("h1");
}

#[test]
fn h2_finite_differences() {
    only("h2");
}

#[test]
fn h3_reversible_matches_stored() {
    only("h3");
}

#[test]
fn h4_matches_original_goldens() {
    only("h4");
}

#[test]
fn h5_causality_and_receptive_field() {
    only("h5");
}

#[test]
fn h6_deterministic() {
    only("h6");
}

#[test]
fn h7_scan_mixer_gradients() {
    only("h7");
}

#[test]
fn h8_scan_state_stays_on_the_sphere() {
    only("h8");
}

#[test]
fn h9_parallel_instances_are_isolated() {
    only("h9");
}

#[test]
fn h10_householder_scan_tracks_s5() {
    only("h10");
}
