//! The number that decides whether this project is worth keeping: a recorded
//! kernel against the same maths written out by hand.
//!
//! Both run over the same million lanes, in the same process, and each is timed
//! three times so the machine's own noise is visible next to the difference.

use std::time::Instant;

use graph_dev_math_lib::prelude::*;

const LANES: usize = 1_000_000;

struct Batch {
    position: Vec<Vec4>,
    velocity: Vec<Vec4>,
    dt: f32,
    gravity: Vec4,
    mass: f32,
}

fn main() {
    let batch = Batch {
        position: (0..LANES).map(|i| Vec4::splat(i as f32)).collect(),
        velocity: (0..LANES).map(|i| Vec4::splat((i % 97) as f32)).collect(),
        dt: 0.016,
        gravity: Vec4::splat(-9.81),
        mass: 2.0,
    };

    // Recorded.
    let kernel = graph! {
        |batch: &Batch, lane: usize| -> Vec4 {
            let accel = batch.gravity / batch.mass;
            if batch.velocity[lane].gt(batch.dt) {
                batch.position[lane] + batch.velocity[lane] * batch.dt + accel * batch.dt * batch.dt
            } else {
                batch.position[lane]
            }
        }
    };

    // Hand-written. The same maths, spelled out.
    let hand_written = |batch: &Batch, lane: usize| -> Vec4 {
        let accel = batch.gravity / batch.mass;
        if batch.velocity[lane].gt(batch.dt) {
            batch.position[lane] + batch.velocity[lane] * batch.dt + accel * batch.dt * batch.dt
        } else {
            batch.position[lane]
        }
    };

    let mut recorded_times = Vec::new();
    let mut written_times = Vec::new();
    let mut recorded_parallel = Vec::new();
    let mut written_parallel = Vec::new();

    for _ in 0..3 {
        let mut out = vec![Vec4::ZERO; LANES];
        let start = Instant::now();
        run_serial_into(&mut out, &batch, kernel);
        recorded_times.push((out[7], start.elapsed()));
    }

    for _ in 0..3 {
        let mut out = vec![Vec4::ZERO; LANES];
        let start = Instant::now();
        run_serial_into(&mut out, &batch, hand_written);
        written_times.push((out[7], start.elapsed()));
    }

    for _ in 0..3 {
        let start = Instant::now();
        let out = run(&batch, LANES, kernel);
        recorded_parallel.push((out[7], start.elapsed()));
    }

    for _ in 0..3 {
        let start = Instant::now();
        let out = run(&batch, LANES, hand_written);
        written_parallel.push((out[7], start.elapsed()));
    }

    let best = |times: &[(Vec4, std::time::Duration)]| times.iter().map(|(_, t)| *t).min().unwrap();
    let same = recorded_times[0].0 == written_times[0].0;

    println!(
        "serial        recorded {:?}   hand-written {:?}",
        best(&recorded_times),
        best(&written_times)
    );
    println!(
        "               {:.2}x the hand-written loop",
        best(&recorded_times).as_secs_f64() / best(&written_times).as_secs_f64()
    );
    println!(
        "parallel      recorded {:?}   hand-written {:?}",
        best(&recorded_parallel),
        best(&written_parallel)
    );
    println!(
        "               {:.2}x the hand-written loop",
        best(&recorded_parallel).as_secs_f64() / best(&written_parallel).as_secs_f64()
    );
    println!("same answer   {same}");
}
